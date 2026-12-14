import argparse
import hashlib
import json
import math
import re
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate import MODES
from quantization.config import read_config
from run_reference import compare_saved, load_samples, predict, sample
from train import DATASETS, ROOT, load_data, load_model, use_framework


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_samples(name, args, data):
    train, test = load_data(name, args)
    for loader, offset, index, key in [(train, 0, "train_indices", "calibration"),
                                       (test, 1, "test_indices", "inputs")]:
        indices, x, y = sample(loader.dataset, args.seed + offset)
        assert torch.equal(indices, data[index]) and torch.equal(x, data[key])
        if key == "inputs":
            assert torch.equal(y, data["targets"])


def observe(model, inputs):
    ranges, handles = {}, []

    def update(name, layer, args, output):
        x = args[0]
        lo, hi, bottom, top = ranges.get(name, (0., 0., 0., 0.))
        ranges[name] = (min(lo, x.min().item()), max(hi, x.max().item()),
                        min(bottom, output.min().item()), max(top, output.max().item()))

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            handles.append(layer.register_forward_hook(partial(update, name)))
    try:
        predict(model, inputs)
    finally:
        for handle in handles:
            handle.remove()
    return ranges


def verify_arrays(folder, model, manifest, ranges, mixed):
    header = (folder / "model_weights.h").read_text()
    arrays = {key: (dtype, text.strip().rstrip(",")) for dtype, key, text in
              re.findall(r"static const (\w+) (\w+)\[\] = \{([^}]*)\};", header)}
    assert arrays.keys() == manifest["tensors"].keys()
    state = dict(model.state_dict())
    state.update(dict(model.named_buffers()))
    for key, desc in manifest["tensors"].items():
        dtype, values = arrays[key]
        assert dtype == desc["dtype"]
        if dtype == "float":
            actual = np.fromiter((float.fromhex(v.strip()[:-1]) for v in values.split(",")), dtype=np.float32)
            expected = state[desc["name"]].numpy()
            np.testing.assert_array_equal(actual.reshape(desc["shape"]), expected)
            assert actual.nbytes == desc["bytes"]

    def read(key):
        return torch.from_numpy(np.fromstring(arrays[key][1], dtype=np.int64, sep=","))

    layers = {k: v for k, v in model.named_modules() if isinstance(v, (nn.Linear, nn.Conv2d))}
    assert layers.keys() == manifest["layers"].keys() == ranges.keys()
    assert manifest["order"] == list(ranges)
    widths = set()
    total = 0
    edge_errors = []
    for key, layer in layers.items():
        spec = manifest["layers"][key]
        bits = spec["weight_bits"]
        widths.add(bits)
        if folder.name == "mixed":
            assert bits == mixed[key]
        w = layer.weight.flatten()
        assert list(layer.weight.shape) == spec["shape"] and w.numel() == spec["num_weights"]
        n = (w.numel()*bits + 7)//8
        assert n == spec["weight_bytes"]
        total += n
        if bits == 32:
            assert arrays[spec["weight"]][0] == "float"
            if layer.bias is not None:
                assert arrays[spec["bias"]][0] == "float"
            continue
        assert spec["activation_bits"] == 8
        assert arrays[spec["weight"]][0] == ("uint8_t" if bits == 4 else "int8_t")
        for axis, (lower, upper) in zip("xy", (ranges[key][:2], ranges[key][2:])):
            scale = max((upper - lower) / 255, 1e-7)
            assert math.isclose(spec["s"+axis], scale, rel_tol=1e-5)
            zero = int(np.rint(-np.float32(lower) / np.float32(spec["s"+axis])))
            assert spec["z"+axis] == min(255, max(0, zero))
        ratio = spec["sx"] * spec["sw"] / spec["sy"]
        assert 0 < spec["M"] < 2**31 and 0 <= spec["R"] <= 62
        assert spec["M"] == round(ratio * 2**spec["R"])
        if "next" in spec:
            edge = spec["next"]
            nxt = manifest["layers"][edge["name"]]
            assert (edge["sx"], edge["zx"]) == (nxt["sx"], nxt["zx"])
            x = (torch.arange(256) - spec["zy"]).clamp_min(0).double()
            ratio = spec["sy"] / edge["sx"]
            approx = edge["M"] / 2**edge["R"]
            a = ((x * ratio).round() + edge["zx"]).clamp(0, 255)
            b = ((x * approx).round() + edge["zx"]).clamp(0, 255)
            assert torch.equal(a, b)
            edge_errors.append(abs(ratio - approx))
        limit = 2**(bits - 1)
        scale = (w.abs().max() / (limit - 1)).clamp_min(1e-7)
        assert scale.item() == spec["sw"] and spec["zw"] == 0
        expected = (w / scale).round().clamp(-limit, limit - 1).long()
        actual = read(spec["weight"])
        assert len(actual) == n
        if bits == 4:
            assert ((0 <= actual) & (actual < 256)).all()
            values = torch.stack((actual % 16, actual // 16), 1).flatten()
            assert not values[w.numel():].any()
            actual = (values[:w.numel()] + 8) % 16 - 8
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if layer.bias is None:
            assert spec["bias"] == "NULL"
        else:
            assert arrays[spec["bias"]][0] == "int32_t"
            step = spec["sx"] * spec["sw"]
            expected = (layer.bias.double() / step).round().long()
            torch.testing.assert_close(read(spec["bias"]), expected, rtol=0, atol=0)
    assert total == manifest["target_weight_bytes"]
    assert widths == {"fp32": {32}, "w8a8": {8}, "w4a8": {4}, "mixed": {4, 8}}[folder.name]
    if edge_errors:
        print(len(edge_errors) * 256, "inter-layer codes, max ratio error", max(edge_errors))


def verify_metrics(logits, labels, baseline, stats):
    valid = labels != -100
    targets = labels[valid]
    scores = logits.movedim(1, -1)[valid].double()
    loss = (scores.logsumexp(1) - scores.gather(1, targets[:, None]).flatten()).mean().item()
    pred = scores.argmax(1)
    correct = pred == targets
    assert stats["correct"] == correct.sum().item() and stats["count"] == len(targets)
    assert stats["accuracy"] == stats["correct"] / len(targets)
    assert stats["agreement"] == (pred == baseline.argmax(1)[valid]).sum().item() / len(targets)
    assert math.isclose(loss, stats["loss"], abs_tol=1e-10)
    if stats["perplexity"] is not None:
        assert math.isclose(math.exp(loss), stats["perplexity"], rel_tol=1e-10)
    error = (logits.double() - baseline.double()).abs()
    for key, value in [("mae", error.mean()), ("max", error.max())]:
        assert math.isclose(value.item(), stats["logit_error"][key], rel_tol=2e-7, abs_tol=1e-9)
    return correct


@torch.inference_mode()
def verify(name, args):
    src = args.source / name
    checkpoint = src / "fp32.pt"
    data = load_samples(src)
    metrics = json.loads((src / "metrics.json").read_text())
    assert metrics["checkpoint_sha256"] == data["checkpoint_sha256"] == digest(checkpoint)
    assert data["model"] == name
    assert metrics["test_samples"] == len(data["inputs"]) == len(data["targets"])
    assert metrics["calibration_samples"] == len(data["calibration"])
    for key, samples in [("train_indices", "calibration"), ("test_indices", "inputs")]:
        indices = data[key]
        assert indices.numel() == indices.unique().numel() == len(data[samples])
        assert indices.untyped_storage().nbytes() == indices.nbytes
    args.seed = metrics["calibration_seed"]
    assert data["calibration_seed"] == args.seed
    assert metrics["test_seed"] == data["test_seed"] == args.seed + 1
    args.seq_len = 12 if name == "cifar_cnn" else data["inputs"].shape[1]
    if args.check_data:
        verify_samples(name, args, data)
    model = load_model(name, args).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    ranges = observe(model, data["calibration"])
    mixed = read_config(model, ROOT / "configs" / (name+".json"))
    fp = data["fp32"].to(args.device)
    labels = data["targets"].to(args.device)
    result = predict(model.to(args.device), data["inputs"].to(args.device))
    torch.testing.assert_close(result, fp, rtol=1e-4, atol=1e-4)
    changes = ((result.argmax(1) != fp.argmax(1)) & (labels != -100)).sum().item()
    print(name, args.device, "FP32 max error", (result - fp).abs().max().item(),
          "prediction changes", changes)
    model.cpu()
    verify_metrics(fp, labels, fp, metrics["fp32"])
    correct = {}
    for mode in MODES:
        folder = args.exports / name / mode
        manifest = json.loads((folder / "manifest.json").read_text())
        stats = json.loads((folder / "results.json").read_text())
        assert manifest["mode"] == mode and manifest["checkpoint_sha256"] == digest(checkpoint)
        assert manifest["input_shape"] == list(data["inputs"].shape)
        assert manifest["output_shape"] == list(fp.shape)
        assert manifest["calibration_samples"] == (0 if mode == "fp32" else len(data["calibration"]))
        assert sum(t["bytes"] for t in manifest["tensors"].values()) == stats["tensors"]
        if stats["repeats"]:
            assert len(stats["trials_ms"]) == stats["repeats"] and min(stats["trials_ms"]) > 0
            np.testing.assert_allclose(np.percentile(stats["trials_ms"], [25, 50, 75]),
                                       [stats["q1_ms"], stats["batch_ms"], stats["q3_ms"]], atol=1e-6)
        assert manifest["target_weight_bytes"] == stats["target_weight_bytes"]
        if "weight_offsets" in stats:
            ranges_in_file = sorted((stats["weight_offsets"][key], spec["weight_bytes"])
                                    for key, spec in manifest["layers"].items())
            end = 0
            for offset, size in ranges_in_file:
                assert end <= offset and offset + size <= stats["executable_bytes"]
                end = offset + size
        assert manifest["tensor_bytes"] == stats["tensors"]
        assert stats["tensors"] + stats["descriptors"] == stats["parameters"]
        assert manifest["workspace_bytes"] == stats["workspace"]
        if mode != "fp32":
            assert stats["kernel_mismatches"] == 0
            assert stats["checked_codes"] == sum(v["codes"] for v in stats["layer_checks"].values())
            for key, layer in manifest["layers"].items():
                checked = stats["layer_checks"][key]
                assert checked["codes"] == len(labels) * math.prod(layer["output"])
                assert checked["kernel_mismatches"] == 0
                assert checked["max_abs_acc"] <= layer["int32_bound"] <= 2**31-1
        if mode == "mixed":
            study = stats["single_w8_layer"]
            assert study.keys() == {key for key, bits in mixed.items() if bits == 8}
            for key, trial in study.items():
                assert trial["extra_bytes"] == manifest["layers"][key]["num_weights"] // 2
                scores = trial["scores"]
                assert scores["count"] == (labels != -100).sum().item()
                assert scores["accuracy"] == scores["correct"] / scores["count"]
        assert (folder / "inputs.bin").read_bytes() == data["inputs"].numpy().tobytes()
        assert digest(folder / "outputs.bin") == stats["output_sha256"]
        verify_arrays(folder, model, manifest, ranges, mixed)

        def read(filename):
            values = np.fromfile(folder / filename, dtype="<f4")
            return torch.from_numpy(values).reshape_as(fp).to(args.device)

        ref = fp
        if mode in ("w8a8", "w4a8"):
            ref = data[mode + "_integer"].to(args.device)
            qdq = data[mode + "_qdq"].to(args.device)
            verify_metrics(qdq, labels, fp, metrics[mode]["qdq"])
            verify_metrics(ref, labels, fp, metrics[mode]["integer"])
        if mode == "mixed" or "python_vs_saved" in stats:
            assert digest(folder / "python.bin") == stats["python_sha256"]
            local = read("python.bin")
            if mode != "mixed":
                assert compare_saved(local.cpu(), ref.cpu(), labels.cpu()) == stats["python_vs_saved"]
            ref = local
        c = read("outputs.bin")
        verify_metrics(ref, labels, fp, stats["python"])
        correct[mode] = verify_metrics(c, labels, fp, stats["c"])
        error = (c.double() - ref.double()).abs()
        assert math.isclose(error.mean().item(), stats["c_vs_python"]["mae"], abs_tol=1e-12)
        assert error.max().item() == stats["c_vs_python"]["max"]
        changed = (c.argmax(1) != ref.argmax(1)) & (labels != -100)
        assert [row["index"] for row in stats["prediction_details"]] == changed.nonzero().tolist()
        for row in stats["prediction_details"]:
            index = tuple(row["index"])
            assert row["target"] == labels[index].item()
            assert row["python"] == ref.argmax(1)[index].item() and row["c"] == c.argmax(1)[index].item()
        outside = ~torch.isclose(c, ref, atol=stats["atol"], rtol=stats["rtol"])
        assert changed.sum().item() == stats["prediction_changes"]
        assert outside.sum().item() == stats["outside_tolerance"]
        assert outside.flatten(1).any(1).sum().item() == stats["samples_outside_tolerance"]
        print(mode, stats["c"]["correct"], "/", stats["c"]["count"], "changed", changed.nonzero().tolist())
    lost = correct["fp32"] & ~correct["w4a8"]
    gained = ~correct["fp32"] & correct["w4a8"]
    print("FP32 to W4A8 lost", lost.sum().item(), "gained", gained.sum().item(),
          "recovered by mixed", (lost & correct["mixed"]).sum().item())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework-dir", type=Path, default=ROOT.parents[1] / "EAIoT-Frontend")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--source", type=Path, default=ROOT / "output")
    parser.add_argument("--exports", type=Path, default=ROOT / "exports")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    use_framework(args.framework_dir)
    for name in DATASETS:
        verify(name, args)
