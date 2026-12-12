import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from main import export, framework
from reference import cifar_forward
from run_reference import BATCH, metrics, predict
from train import DATASETS, ROOT


MODES = ("fp32", "w8a8", "w4a8", "mixed")
ATOL = RTOL = 1e-4


class Trace:
    def __init__(self, path, report, layers):
        self.data = torch.from_numpy(np.fromfile(path, dtype=np.uint8)).view(report["input_shape"][0], -1)
        self.counts = {}
        self.first = {}
        self.offset = 0
        self.last = None
        pos = 0
        for name in report["order"]:
            desc = report["layers"][name]
            ni, no = math.prod(desc["input"]), math.prod(desc["output"])
            self.counts[name] = Counter()
            layers[name].check = partial(self.verify, name, pos, ni, no)
            self.last = (pos + ni, no)
            pos += ni + no
        if pos != self.data.shape[1]:
            raise ValueError("Unexpected trace size")

    def verify(self, name, pos, ni, no, layer, qx, qy):
        rows = self.data[self.offset:self.offset + len(qx)]
        cx = rows[:, pos:pos+ni].reshape_as(qx)
        cy = rows[:, pos+ni:pos+ni+no].reshape_as(qy)
        mask = (cx != qx).flatten(1).any(1)
        stats = self.counts[name]
        stats["inputs_changed"] += (cx != qx).sum().item()
        stats["outputs_changed"] += (cy != qy).sum().item()
        stats["codes"] += qy.numel()
        stats["replayed_samples"] += mask.sum().item()
        expected = qy
        if mask.any():
            for i in mask.nonzero().flatten().tolist():
                j = (cx[i] != qx[i]).flatten().nonzero()[0].item()
                self.first.setdefault(self.offset+i, {
                    "layer": name, "flat_index": j, "python": int(qx[i].flatten()[j]),
                    "c": int(cx[i].flatten()[j]),
                })
            callback, layer.check = layer.check, None
            try:
                expected = qy.clone()
                expected[mask] = layer.codes(cx[mask])
            finally:
                layer.check = callback
        stats["kernel_mismatches"] += int(torch.count_nonzero(cy != expected))
        torch.testing.assert_close(cy, expected, rtol=0, atol=0)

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
        torch.testing.assert_close((q.float() - last.zy)*last.sy, c, atol=0, rtol=0)
        unchanged = [i for i in range(len(x)) if i not in self.first]
        torch.testing.assert_close(c[unchanged], result[unchanged], atol=0, rtol=0)
        return result


def execute(folder, report, repeats, trace):
    from converters.packed import BUILD
    subprocess.run(BUILD, cwd=folder, check=True)
    exe = folder / ("model.exe" if os.name == "nt" else "model")
    cmd = [str(exe), "inputs.bin", "outputs.bin", str(repeats)]
    if trace:
        cmd.append("trace.bin")
    proc = subprocess.run(cmd, cwd=folder, check=True, text=True, capture_output=True)
    stats = {k: (float(v) if k == "batch_ms" else int(v))
             for k, v in (line.split() for line in proc.stdout.splitlines())}
    assert stats["samples"] == report["input_shape"][0]
    assert stats["tensors"] == report["tensor_bytes"]
    assert stats["workspace"] == report["workspace_bytes"]
    stats["executable_bytes"] = exe.stat().st_size
    stats["repeats"] = repeats
    stats["target_weight_bytes"] = report["target_weight_bytes"]
    stats["parameters"] = stats["tensors"] + stats["descriptors"]
    output = np.fromfile(folder / "outputs.bin", dtype="<f4")
    return torch.from_numpy(output.reshape(report["output_shape"])), stats


@torch.inference_mode()
def evaluate(api, name, mode, args):
    src = args.source / name
    dest = args.output_dir.resolve() / name / mode
    data = torch.load(src / "outputs.pt", weights_only=True, map_location="cpu")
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
    c, stats = execute(dest, report, args.repeats, bool(layers))
    if layers:
        path = dest / "trace.bin"
        trace = Trace(path, report, layers)
        py = trace.compare(name, ref, layers, x, c)
        stats["layer_checks"] = trace.counts
        stats["first_changed_input"] = trace.first
        stats["checked_codes"] = sum(row["codes"] for row in trace.counts.values())
        stats["kernel_mismatches"] = sum(row["kernel_mismatches"] for row in trace.counts.values())
        path.unlink()
    else:
        py = predict(model, x)
        torch.testing.assert_close(c, py, atol=ATOL, rtol=RTOL)
    if mode != "mixed":
        saved = data["fp32" if not layers else mode+"_integer"]
        torch.testing.assert_close(py, saved, atol=ATOL, rtol=RTOL)
    if name == "cifar_cnn" and layers:
        torch.testing.assert_close(c, py, atol=0, rtol=0)
    close = torch.isclose(c, py, atol=ATOL, rtol=RTOL)
    stats.update(atol=ATOL, rtol=RTOL, outside_tolerance=(~close).sum().item(),
                 samples_outside_tolerance=(~close).flatten(1).any(1).sum().item(),
                 prediction_changes=((c.argmax(1) != py.argmax(1)) & (y != -100)).sum().item(),
                 python=metrics(py, y, data["fp32"], name), c=metrics(c, y, data["fp32"], name),
                 c_vs_python=metrics(c, y, py, name)["logit_error"],
                 output_sha256=hashlib.sha256((dest / "outputs.bin").read_bytes()).hexdigest())
    if mode == "mixed":
        py.contiguous().numpy().tofile(dest / "python.bin")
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
    torch.set_num_threads(4)
    api = framework(args.framework_dir.resolve())
    for name in args.models:
        for mode in args.modes:
            evaluate(api, name, mode, args)
