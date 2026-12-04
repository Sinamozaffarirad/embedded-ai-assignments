"""Apply static quantization to the selected CIFAR-10 model and run the C export."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from dataset import calibration_samples, load_datasets
from run import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onnx2c_fix import untie_accumulator_params


def evaluate_onnx(path, images, labels):
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    sample_logits = session.run(None, {name: images[:1]})[0][0]
    correct = int(sample_logits.argmax() == labels[0])
    for index in range(1, len(labels)):
        logits = session.run(None, {name: images[index:index + 1]})[0][0]
        correct += int(logits.argmax() == labels[index])
    return {
        "bytes": path.stat().st_size,
        "test_correct": correct,
        "test_accuracy": correct / len(labels),
        "sample_logits": sample_logits.tolist(),
        "sample_prediction": int(sample_logits.argmax()),
        "operators": dict(Counter(node.op_type for node in graph.graph.node)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx2c", type=Path)
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    executable_suffix = ".exe" if sys.platform == "win32" else ""
    default_converter = framework / "onnx2c/build" / f"onnx2c{executable_suffix}"
    sys.path.insert(0, str(framework))
    from converters.onnx_to_c import convert_to_c
    from quantization.quantizer import quantize_model

    torch.set_num_threads(4)
    output = args.output_dir.resolve()
    pruning = json.loads((output / "pruning.json").read_text(encoding="utf-8"))
    eligible = [mode for mode in ("after", "during")
                if pruning[mode]["selected"]["validation_accuracy"] >= pruning["minimum_validation_accuracy"]]
    if not eligible:
        raise ValueError("No pruned model meets the validation accuracy threshold.")
    mode = max(eligible, key=lambda mode: pruning[mode]["selected"]["sparsity"])
    fp32 = output / f"pruned_{mode}.onnx"
    quantized = output / f"pruned_{mode}_static.onnx"
    train, test = load_datasets(args.data_dir)
    calibration = calibration_samples(train)
    quantize_model(str(fp32), str(quantized), calibration_loader=DataLoader(calibration))

    images, labels = (tensor.contiguous().numpy() for tensor in test.tensors)
    sample = output / "cifar10_input.bin"
    images[:1].tofile(sample)
    source = quantized.with_suffix(".c")
    converter_input = output / f"pruned_{mode}_static_onnx2c.onnx"
    untie_accumulator_params(quantized, converter_input)
    convert_to_c(str(converter_input), str(source), onnx2c_executable=str(args.onnx2c or default_converter),
                 quant=False)
    executable = output / f"cifar10{executable_suffix}"
    main_c = Path(__file__).with_name("main.c").resolve()
    subprocess.run([args.cc, "-std=c11", "-O2", str(main_c), str(source), "-o", str(executable), "-lm"],
                   check=True)
    c_output = subprocess.check_output([str(executable), str(sample)], text=True)
    (output / "c_output.txt").write_text(c_output, encoding="utf-8")
    lines = c_output.splitlines()
    c_logits = np.array([float(line.split()[1]) for line in lines[:10]])
    if not np.isfinite(c_logits).all():
        raise RuntimeError("C produced a non-finite score.")
    fp32_result = evaluate_onnx(fp32, images, labels)
    static_result = evaluate_onnx(quantized, images, labels)
    record(output / "deployment.json", {
        "pruning_mode": mode,
        "calibration_examples": len(calibration),
        "test_examples": len(test),
        "sample_index": 0,
        "sample_label": int(labels[0]),
        fp32.name: fp32_result,
        quantized.name: static_result,
        "c_source": source.name,
        "c_prediction": int(lines[-1].split()[1]),
        "c_sample_logits": c_logits.tolist(),
        "c_max_logit_difference": float(np.max(np.abs(c_logits - static_result["sample_logits"]))),
    })


if __name__ == "__main__":
    main()
