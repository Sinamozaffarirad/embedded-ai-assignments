import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from main import export, framework
from quantization.int4 import pack_int4
from reference import cifar_forward, quantize, requantize
from run_reference import (
    ATOL, BATCH, RTOL, calibrate, compare_saved, load_samples, make_reference, metrics, predict,
)
from train import DATASETS, ROOT


MODES = ("fp32", "w8a8", "w4a8", "mixed")


class Trace:
    def __init__(self, path, report, layers):
        self.data = torch.from_numpy(np.fromfile(path, dtype=np.uint8)).view(report["input_shape"][0], -1)
        self.counts = {}
        self.locations = {}
        self.first = {}
        self.offset = 0
        self.last = None
        pos = 0
        for name in report["order"]:
            desc = report["layers"][name]
            ni, no = math.prod(desc["input"]), math.prod(desc["output"])
            self.counts[name] = Counter()
            if "input_float32" in report["trace_per_layer"]:
                pos += 4 * ni
            self.locations[name] = (pos, ni, no)
            layers[name].check = partial(self.verify, name, pos, ni, no)
            self.last = (pos + ni, no)
            pos += ni + no
        if pos != self.data.shape[1]:
            raise ValueError("Unexpected trace size")

    def verify(self, name, pos, ni, no, layer, qx, qy, source):
        rows = self.data[self.offset:self.offset + len(qx)]
        cx = rows[:, pos:pos+ni].reshape_as(qx)
        cy = rows[:, pos+ni:pos+ni+no].reshape_as(qy)
        mask = (cx != qx).flatten(1).any(1)
        stats = self.counts[name]
        if source is None:
            torch.testing.assert_close(cx, qx, atol=0, rtol=0)
        else:
            raw = rows[:, pos-4*ni:pos].clone(memory_format=torch.contiguous_format)
            raw = raw.view(torch.float32).reshape_as(source)
            torch.testing.assert_close(quantize(raw, layer.sx, layer.zx), cx, atol=0, rtol=0)
            clean = [i for i in range(len(qx)) if self.offset+i not in self.first]
            if clean:
                torch.testing.assert_close(raw[clean], source[clean], atol=ATOL, rtol=RTOL)
                diff = (raw[clean] - source[clean]).abs().max().item()
                stats["max_input_error_before_code_change"] = max(stats["max_input_error_before_code_change"], diff)
        stats["inputs_changed"] += (cx != qx).sum().item()
        stats["outputs_changed"] += (cy != qy).sum().item()
        stats["codes"] += qy.numel()
        stats["replayed_samples"] += mask.sum().item()
        expected = qy
        if mask.any():
            for i in mask.nonzero().flatten().tolist():
                if self.offset+i in self.first:
                    continue
                j = (cx[i] != qx[i]).flatten().nonzero()[0].item()
                self.first[self.offset+i] = {
                    "layer": name, "flat_index": j, "python": int(qx[i].flatten()[j]),
                    "c": int(cx[i].flatten()[j]),
                    "python_fp32": source[i].flatten()[j].item(),
                    "c_fp32": raw[i].flatten()[j].item(),
                    "python_scaled": (source[i].flatten()[j] / layer.sx).item(),
                    "c_scaled": (raw[i].flatten()[j] / layer.sx).item(),
                }
            expected = qy.clone()
            acc = layer.accumulate(cx[mask])
            expected[mask] = requantize(acc, layer.m, layer.shift, layer.zy)
        stats["kernel_mismatches"] += int(torch.count_nonzero(cy != expected))
        torch.testing.assert_close(cy, expected, rtol=0, atol=0)

    def check_float_blocks(self, ref, layers, x):
        indices = sorted(self.first)
        if not indices:
            return
        rows = self.data[indices]

        def replay(key, layer, args, output):
            pos, ni, no = self.locations[key]
            raw = rows[:, pos-4*ni:pos].clone(memory_format=torch.contiguous_format)
            raw = raw.view(torch.float32).reshape_as(args[0])
            torch.testing.assert_close(raw, args[0], atol=ATOL, rtol=RTOL)
            self.counts[key]["max_aligned_input_error"] = (raw - args[0]).abs().max().item()
            codes = rows[:, pos+ni:pos+ni+no].reshape_as(output)
            return (codes.float() - layer.zy) * layer.sy

        with ExitStack() as stack:
            for key, layer in layers.items():
                stack.enter_context(layer.register_forward_hook(partial(replay, key)))
            ref(x[indices])

    def compare(self, name, ref, layers, x, c):
        outputs = []
        for batch in x.split(BATCH):
            outputs.append(cifar_forward(ref, batch) if name == "cifar_cnn" else ref(batch))
            self.offset += len(batch)
        result = torch.cat(outputs)
        for key, layer in layers.items():
            layer.check = None
            self.counts[key].update(scale_changes=layer.scale_differences,
                                    bias_changes=layer.bias_differences, max_abs_acc=layer.max_acc)
            if self.counts[key]["codes"] != layer.checked:
                raise ValueError(key)
        last = list(layers.values())[-1]
        pos, no = self.last
        q = self.data[:, pos:pos+no]
        if name != "cifar_cnn":
            q = q.view(len(x), x.shape[1], -1).transpose(1, 2)
            self.check_float_blocks(ref, layers, x)
        torch.testing.assert_close((q.float() - last.zy)*last.sy, c, atol=0, rtol=0)
        unchanged = [i for i in range(len(x)) if i not in self.first]
        torch.testing.assert_close(c[unchanged], result[unchanged], atol=0, rtol=0)
        return result


def weight_offsets(exe, model, layers, report):
    binary = exe.read_bytes()
    offsets = {}
    spans = []
    for name in report["order"]:
        spec = report["layers"][name]
        w = layers[name].weight if layers else model.get_submodule(name).weight
        data = pack_int4(w) if spec["weight_bits"] == 4 else w.detach().contiguous().numpy().tobytes()
        start = binary.find(data)
        if start == -1 or len(data) != spec["weight_bytes"]:
            raise ValueError(f"{name}: weight bytes not found in executable")
        offsets[name] = start
        spans.append((start, start + len(data)))
    spans.sort()
    if any(right > next_left for (_, right), (next_left, _) in zip(spans, spans[1:])):
        raise ValueError("Overlapping weight arrays")
    return offsets


def execute(folder, report, repeats, model, layers):
    from converters.packed import BUILD
    subprocess.run(BUILD, cwd=folder, check=True)
    exe = folder / ("model.exe" if os.name == "nt" else "model")
    cmd = [str(exe), "inputs.bin", "outputs.bin", str(repeats)]
    if layers:
        cmd.append("trace.bin")
    proc = subprocess.run(cmd, cwd=folder, check=True, text=True, capture_output=True)
    stats, times = {}, []
    for line in proc.stdout.splitlines():
        key, value = line.split()
        if key == "trial_ms":
            times.append(float(value))
        else:
            stats[key] = float(value) if key == "batch_ms" else int(value)
    if len(times) != repeats:
        raise ValueError("Incomplete benchmark")
    if times:
        q1, median, q3 = np.percentile(times, [25, 50, 75])
        if not math.isclose(stats["batch_ms"], median, abs_tol=1e-6):
            raise ValueError("Median mismatch")
        stats.update(trials_ms=times, q1_ms=float(q1), q3_ms=float(q3), warmup=3)
    for key, value in (("samples", report["input_shape"][0]), ("tensors", report["tensor_bytes"]),
                       ("workspace", report["workspace_bytes"]), ("target_weight_bytes", report["target_weight_bytes"])):
        if stats[key] != value:
            raise ValueError(f"{key} mismatch in {folder}")
    stats["executable_bytes"] = exe.stat().st_size
    stats["weight_offsets"] = weight_offsets(exe, model, layers, report)
    stats["repeats"] = repeats
    stats["parameters"] = stats["tensors"] + stats["descriptors"]
    output = np.fromfile(folder / "outputs.bin", dtype="<f4")
    return torch.from_numpy(output.reshape(report["output_shape"])), stats


def bias_study(name, model, layers, x, y, integer):
    if not any(layer.has_bias for layer in layers.values()):
        return None
    forward = partial(cifar_forward, model) if name == "cifar_cnn" else model
    try:
        for layer in layers.values():
            layer.control = layer.direct
        rounded = predict(forward, x)
        for layer in layers.values():
            layer.control = partial(layer.direct, original_bias=True)
        original = predict(forward, x)
    finally:
        for layer in layers.values():
            layer.control = None
    valid = y != -100
    return {
        "direct_vs_integer_logits_changed": int((rounded != integer).sum()),
        "rounded": metrics(rounded, y, integer, name),
        "original": metrics(original, y, rounded, name),
        "changed_predictions": int(((original.argmax(1) != rounded.argmax(1)) & valid).sum()),
    }


def single_layer_study(name, model, layers, data):
    base, four = make_reference(calibrate(model, data["calibration"], 4), None)
    forward = partial(cifar_forward, base) if name == "cifar_cnn" else base
    results = {}
    for key, layer in layers.items():
        if layer.bits != 8:
            continue
        base.set_submodule(key, layer)
        logits = predict(forward, data["inputs"])
        base.set_submodule(key, four[key])
        n = layer.weight.numel()
        results[key] = {
            "extra_bytes": n - (n + 1) // 2,
            "scores": metrics(logits, data["targets"], data["fp32"], name),
        }
    return results


@torch.inference_mode()
def evaluate(api, name, mode, args):
    src = args.source / name
    dest = args.output_dir.resolve() / name / mode
    data = load_samples(src)
    x, y = data["inputs"], data["targets"]
    spec = SimpleNamespace(model_file=str(args.framework_dir / "models" / (name+".py")),
                           seq_len=x.shape[1] if x.ndim == 2 else 12)
    model, example, _ = api["_load_model_and_dummy_input"](spec)
    ck = src / "fp32.pt"
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    config = ROOT / "configs" / (name+".json") if mode == "mixed" else None
    ref, layers, report = export(model, example, x, data["calibration"], dest, mode, ck,
                                 config=config, bits=8 if mode == "w8a8" else 4)
    if report["mode"] != mode:
        raise ValueError("Mixed evaluation requires both 4-bit and 8-bit weights")
    c, stats = execute(dest, report, args.repeats, model, layers)
    if layers:
        path = dest / "trace.bin"
        trace = Trace(path, report, layers)
        py = trace.compare(name, ref, layers, x, c)
        stats["layer_checks"] = trace.counts
        stats["first_changed_input"] = trace.first
        stats["checked_codes"] = sum(row["codes"] for row in trace.counts.values())
        stats["kernel_mismatches"] = sum(row["kernel_mismatches"] for row in trace.counts.values())
        path.unlink()
        stats["bias_control"] = bias_study(name, ref, layers, x, y, py)
    else:
        py = predict(model, x)
        torch.testing.assert_close(c, py, atol=ATOL, rtol=RTOL)
    save_python = mode == "mixed"
    if mode != "mixed":
        saved = data["fp32" if not layers else mode+"_integer"]
        if not torch.equal(py, saved):
            local_fp = predict(model, x) if layers else py
            torch.testing.assert_close(local_fp, data["fp32"], atol=ATOL, rtol=RTOL)
            if torch.equal(local_fp, data["fp32"]):
                raise ValueError(f"{name}: integer replay changed with identical FP32 outputs")
            stats["python_vs_saved"] = compare_saved(py, saved, y)
            print(name, mode, "vs saved", stats["python_vs_saved"])
            save_python = True
    if name == "cifar_cnn" and layers:
        torch.testing.assert_close(c, py, atol=0, rtol=0)
    close = torch.isclose(c, py, atol=ATOL, rtol=RTOL)
    c_pred, py_pred = c.argmax(1), py.argmax(1)
    changed = (c_pred != py_pred) & (y != -100)
    stats.update(atol=ATOL, rtol=RTOL, outside_tolerance=(~close).sum().item(),
                 samples_outside_tolerance=(~close).flatten(1).any(1).sum().item(),
                 prediction_changes=changed.sum().item(),
                 python=metrics(py, y, data["fp32"], name), c=metrics(c, y, data["fp32"], name),
                 c_vs_python=metrics(c, y, py, name)["logit_error"],
                 output_sha256=hashlib.sha256((dest / "outputs.bin").read_bytes()).hexdigest())
    if save_python:
        py.contiguous().numpy().tofile(dest / "python.bin")
        stats["python_sha256"] = hashlib.sha256((dest / "python.bin").read_bytes()).hexdigest()
    if mode == "mixed":
        stats["single_w8_layer"] = single_layer_study(name, model, layers, data)
    stats["prediction_details"] = [
        {"index": idx, "target": int(y[tuple(idx)]), "python": int(py_pred[tuple(idx)]),
         "c": int(c_pred[tuple(idx)])}
        for idx in changed.nonzero().tolist()
    ]
    (dest / "results.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    print(name, mode, stats["c"]["accuracy"], stats["c_vs_python"],
          stats["samples_outside_tolerance"], "samples outside tolerance", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework-dir", type=Path, default=ROOT.parents[1] / "EAIoT-Frontend")
    parser.add_argument("--source", type=Path, default=ROOT / "output")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exports")
    parser.add_argument("--models", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    if not 0 <= args.repeats <= 999:
        parser.error("--repeats must be between 0 and 999")
    torch.set_num_threads(4)
    api = framework(args.framework_dir.resolve())
    for name in args.models:
        for mode in args.modes:
            evaluate(api, name, mode, args)
