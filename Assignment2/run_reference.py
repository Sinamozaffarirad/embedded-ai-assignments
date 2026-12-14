import hashlib
import json
import math
from copy import deepcopy
from functools import partial
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Subset

from check_codes import build_checker, compare
from reference import IntegerLayer, cifar_forward
from train import arguments, load_data, load_model


BATCH = 32
SAMPLES = 512
ATOL = RTOL = 1e-4


def load_samples(folder):
    path = folder / "outputs.pt"
    record = json.loads((folder / "metrics.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["outputs_sha256"]:
        raise ValueError(f"{folder}: the saved reference file has changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256((folder / "fp32.pt").read_bytes()).hexdigest()
    if saved["model"] != folder.name or saved["checkpoint_sha256"] != digest or record["checkpoint_sha256"] != digest:
        raise ValueError(f"{folder}: checkpoint and saved outputs do not match")
    return saved


def compare_saved(actual, saved, target):
    if actual.shape != saved.shape or actual.dtype != saved.dtype or not torch.isfinite(actual).all():
        raise ValueError("Invalid replay output")
    valid = target != -100
    changed = (actual.argmax(1) != saved.argmax(1)) & valid
    return {
        "different_logits": (actual != saved).sum().item(),
        "max_error": (actual - saved).abs().max().item(),
        "outside_tolerance": (~torch.isclose(actual, saved, atol=ATOL, rtol=RTOL)).sum().item(),
        "changed_predictions": changed.sum().item(),
    }


def sample(dataset, seed):
    torch.manual_seed(seed)
    indices = torch.randperm(len(dataset))[:SAMPLES].clone()
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=BATCH)
    x, y = zip(*loader)
    return indices, torch.cat(x), torch.cat(y)


def observe_output(module, inputs, output):
    module.output_observer(output)


def calibrate(model, inputs, bits):
    from quantization.calib_quantizer import (
        MinMaxObserver, QuantConv2d, QuantLinear, replace_layers_with_quantized,
    )
    sim = deepcopy(model)
    if isinstance(bits, dict):
        for name, width in bits.items():
            src = sim.get_submodule(name)
            wrapper = QuantLinear if isinstance(src, torch.nn.Linear) else QuantConv2d
            sim.set_submodule(name, wrapper(src, weight_bits=width, activation_bits=8))
    else:
        replace_layers_with_quantized(sim, weight_bits=bits, activation_bits=8)
    sim.eval()
    hooks = []
    for layer in sim.modules():
        if isinstance(layer, (QuantConv2d, QuantLinear)):
            layer.observer(torch.zeros(1))
            layer.output_observer = MinMaxObserver()
            layer.output_observer(torch.zeros(1))
            hooks.append(layer.register_forward_hook(observe_output))
    for batch in inputs.split(BATCH):
        sim(batch)
    for hook in hooks:
        hook.remove()
    for layer in sim.modules():
        if isinstance(layer, (QuantConv2d, QuantLinear)):
            layer.calibration_mode = False
    sim(inputs[:1])
    return sim


def make_reference(sim, check):
    from quantization.calib_quantizer import QuantConv2d, QuantLinear, calc_scale_zero_point
    model = deepcopy(sim)
    layers = {}
    for name, layer in sim.named_modules():
        if not isinstance(layer, (QuantConv2d, QuantLinear)):
            continue
        obs = layer.output_observer
        sy, zy = calc_scale_zero_point(obs.min_val, obs.max_val, 0, 255)
        ref = IntegerLayer(layer, (sy.item(), int(zy.item())), check)
        model.set_submodule(name, ref)
        layers[name] = ref
    return model, layers


def error_stats(error):
    error = error.double().abs()
    return {"mae": error.mean().item(), "max": error.max().item()}


def layer_metrics(sim, layers):
    records = {}
    weights, biases = [], []
    for name, ref in layers.items():
        src = sim.get_submodule(name)
        dw = ref.weight.double() * ref.sw - src.weight.double()
        weights.append(dw.flatten())
        record = {
            "shape": list(ref.weight.shape), "weight_bits": src.weight_bits,
            "activation_bits": src.activation_bits, "weight_bytes": ref.weight.nbytes,
            "bias_bytes": ref.bias.nbytes if ref.has_bias else 0,
            "scale_differences": ref.scale_differences,
            "input_range": [src.observer.min_val.item(), src.observer.max_val.item()],
            "output_range": [src.output_observer.min_val.item(), src.output_observer.max_val.item()],
            "sx": ref.sx, "zx": ref.zx, "sw": ref.sw, "zw": 0, "sy": ref.sy, "zy": ref.zy,
            "M": ref.m, "R": ref.shift, "weight_error": error_stats(dw),
            "int32_bound": ref.bound, "max_abs_acc": ref.max_acc,
            "codes_checked": ref.checked, "bias_error": None,
        }
        if src.bias is not None:
            db = ref.bias.double() * (ref.sx * ref.sw) - src.bias.double()
            record["bias_error"] = error_stats(db)
            biases.append(db)
        records[name] = record
    return {
        "layers": records, "weight_error": error_stats(torch.cat(weights)),
        "bias_error": error_stats(torch.cat(biases)) if biases else None,
        "max_abs_acc": max(layer.max_acc for layer in layers.values()),
        "int32_bound": max(layer.bound for layer in layers.values()),
        "codes_checked": sum(layer.checked for layer in layers.values()),
        "scale_differences": sum(layer.scale_differences for layer in layers.values()),
        "weight_storage": "unpacked int8 reference",
        "weight_bytes": sum(layer.weight.nbytes for layer in layers.values()),
        "bias_bytes": sum(layer.bias.nbytes for layer in layers.values() if layer.has_bias),
        "bias_buffer_bytes": sum(layer.bias.nbytes for layer in layers.values()),
    }


def predict(model, x):
    return torch.cat([model(batch) for batch in x.split(BATCH)])


def benchmark(forward, x):
    batch = x[:BATCH]
    for _ in range(3):
        forward(batch)
    times = []
    for _ in range(15):
        start = perf_counter()
        forward(batch)
        times.append(1000 * (perf_counter() - start))
    return median(times)


def metrics(logits, target, baseline, name):
    if logits.shape != baseline.shape or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    valid = target != -100
    if not valid.any():
        raise ValueError("No valid targets")
    predicted = logits.argmax(1)
    correct = (predicted == target) & valid
    agreement = (predicted == baseline.argmax(1)) & valid
    loss = cross_entropy(logits.double(), target, ignore_index=-100).item()
    return {
        "correct": correct.sum().item(), "count": valid.sum().item(),
        "accuracy": correct.sum().item() / valid.sum().item(),
        "agreement": agreement.sum().item() / valid.sum().item(),
        "loss": loss, "perplexity": math.exp(loss) if name == "tinyllama" else None,
        "logit_error": error_stats(logits.double() - baseline.double()),
    }


@torch.inference_mode()
def run(name, args, check):
    model = load_model(name, args)
    out = args.output_dir / name
    checkpoint = out / "fp32.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    if args.replay:
        saved = load_samples(out)
        train_idx, calibration = saved["train_indices"], saved["calibration"]
        test_idx, x, target = saved["test_indices"], saved["inputs"], saved["targets"]
    else:
        train, test = load_data(name, args)
        train_idx, calibration, _ = sample(train.dataset, args.seed)
        test_idx, x, target = sample(test.dataset, args.seed + 1)
    fp = predict(model, x)
    if name == "cifar_cnn":
        assert x.shape[1:] == (3, 32, 32) and fp.shape[1:] == (10,)
    else:
        assert x.dtype == torch.long and x.shape[1:] == (args.seq_len,)
        assert fp.shape[1:] == (256, args.seq_len)
    tensors = {
        "model": name, "checkpoint_sha256": digest,
        "calibration_seed": args.seed, "test_seed": args.seed + 1,
        "train_indices": train_idx, "calibration": calibration, "test_indices": test_idx,
        "inputs": x, "targets": target, "fp32": fp,
    }
    results = {
        "checkpoint_sha256": digest,
        "calibration_seed": args.seed, "test_seed": args.seed + 1,
        "calibration_samples": len(calibration), "batch_size": BATCH,
        "test_samples": len(x), "logits_shape": list(fp.shape),
        "fp32": metrics(fp, target, fp, name),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "parameter_bytes": sum(p.nbytes for p in model.parameters()),
        "weight_bytes": sum(m.weight.nbytes for m in model.modules()
                            if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))),
    }
    if args.benchmark:
        results["fp32"]["batch_ms"] = benchmark(model, x)
    for bits in (8, 4):
        key = f"w{bits}a8"
        sim = calibrate(model, calibration, bits)
        qdq = predict(sim, x)
        ref, layers = make_reference(sim, check)
        forward = partial(cifar_forward, ref) if name == "cifar_cnn" else ref
        integer = predict(forward, x)
        tensors[key + "_qdq"] = qdq
        tensors[key + "_integer"] = integer
        results[key] = {
            "qdq": metrics(qdq, target, fp, name), "integer": metrics(integer, target, fp, name),
            "remaining_fp32_bytes": sum(p.nbytes for p in ref.parameters()),
            "integer_vs_qdq": error_stats(integer.double() - qdq.double()), **layer_metrics(sim, layers),
        }
        if args.benchmark:
            for layer in layers.values():
                layer.check = None
            results[key]["integer"]["batch_ms"] = benchmark(forward, x)
        print(name, key, results[key]["integer"], flush=True)
    if args.replay:
        torch.testing.assert_close(fp, saved["fp32"], rtol=RTOL, atol=ATOL)
        exact = args.exact or torch.equal(fp, saved["fp32"])
        for key in ("fp32", "w8a8_qdq", "w8a8_integer", "w4a8_qdq", "w4a8_integer"):
            if exact:
                torch.testing.assert_close(tensors[key], saved[key], rtol=0, atol=0)
            else:
                print(name, key, "vs saved", compare_saved(tensors[key], saved[key], target))
        if exact:
            print(name, "all saved outputs match exactly")
        return
    torch.save(tensors, out / "outputs.pt")
    results["outputs_sha256"] = hashlib.sha256((out / "outputs.pt").read_bytes()).hexdigest()
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    args = arguments(reference=True)
    torch.set_num_threads(4)
    check = partial(compare, build_checker())
    for name in args.models:
        run(name, args, check)
