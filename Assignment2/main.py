import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

import torch

from train import ROOT, use_framework


def framework(path):
    use_framework(path)
    import converters
    converters.__path__.append(str(ROOT / "converters"))
    return runpy.run_path(str(path / "main.py"))


def check_inputs(x, example):
    if not isinstance(x, torch.Tensor) or x.dtype != example.dtype:
        raise ValueError(f"Expected {example.dtype} inputs")
    if x.ndim != example.ndim or len(x) == 0 or x.shape[1:] != example.shape[1:]:
        raise ValueError(f"Expected samples of shape {tuple(example.shape[1:])}")
    if x.dtype == torch.long and (x.min() < 0 or x.max() >= 256):
        raise ValueError("Expected byte token IDs")
    if x.is_floating_point() and not torch.isfinite(x).all():
        raise ValueError("Non-finite inputs")


@torch.inference_mode()
def export(model, example, inputs, calibration, folder, mode, checkpoint, batches=16,
           config=None, bits=4, report_path=None):
    from converters.packed import Export
    from quantization.config import precision_mode, read_config
    from run_reference import BATCH, calibrate, make_reference
    model.eval()
    check_inputs(inputs, example)
    if mode == "fp32":
        ref, layers = model, {}
    else:
        check_inputs(calibration, example)
        if batches < 1 or batches * BATCH > len(calibration):
            raise ValueError("Insufficient calibration samples for the requested batches")
        widths = read_config(model, config, bits)
        mode = precision_mode(widths)
        sim = calibrate(model, calibration[:batches * BATCH], widths)
        ref, layers = make_reference(sim, None)
    report = {
        "model": type(model).__name__, "mode": mode,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "calibration_samples": batches * BATCH if layers else 0, "batch_size": BATCH,
    }
    Export(model, layers, folder).save(inputs, report)
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    return ref, layers, report


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--framework-dir", type=Path, default=ROOT.parents[1] / "EAIoT-Frontend")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export-packed-c", action="store_true")
    group.add_argument("--export-fp32-c", action="store_true")
    parser.add_argument("--quant-config", type=Path)
    parser.add_argument("--packed-weight-bits", type=int, choices=[4, 8], default=4)
    parser.add_argument("--num-calibration-batches", type=int, default=16)
    parser.add_argument("--packed-report", type=Path)
    parser.add_argument("--samples", type=Path)
    opts, rest = parser.parse_known_args()
    if "-h" in rest or "--help" in rest:
        parser.print_help()
    if not (opts.export_packed_c or opts.export_fp32_c):
        sys.argv[1:] = rest
        sys.path.insert(0, str(opts.framework_dir.resolve()))
        return runpy.run_path(str(opts.framework_dir / "main.py"), run_name="__main__")
    api = framework(opts.framework_dir.resolve())
    sys.argv[1:] = rest
    args = api["parse_args"]()
    if not args.model_file or not args.weights_path or args.train:
        parser.error("Use --model-file, --weights-path and --train false for checkpoint export")
    if opts.export_fp32_c and opts.quant_config:
        parser.error("A quantization config requires --export-packed-c")
    torch.set_num_threads(4)
    model, example, name = api["_load_model_and_dummy_input"](args)
    checkpoint = Path(args.weights_path)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    samples = opts.samples or checkpoint.parent / "outputs.pt"
    data = torch.load(samples, map_location="cpu", weights_only=True)
    if "model" in data and data["model"] != name:
        parser.error(f"Samples for {data['model']} cannot be used with {name}")
    out = Path(args.output_dir)
    export(model, example, data["inputs"], data.get("calibration"), out,
           "fp32" if opts.export_fp32_c else "packed", checkpoint, opts.num_calibration_batches,
           opts.quant_config, opts.packed_weight_bits, opts.packed_report)
    print(name, out / "manifest.json")


if __name__ == "__main__":
    main()
