"""Apply dynamic INT8 quantization and run the Transformer export in C."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort

from dataset import CLASSES, load_datasets
from run import record


def evaluate_onnx(path, tokens, labels):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    logits = np.concatenate([session.run(None, {name: row[None]})[0] for row in tokens])
    prediction = logits.argmax(axis=1)
    return {
        "bytes": path.stat().st_size,
        "test_correct": int(np.count_nonzero(prediction == labels)),
        "test_accuracy": float((prediction == labels).mean()),
        "sample_logits": logits[0].tolist(),
        "sample_prediction": int(prediction[0]),
        "operators": dict(Counter(node.op_type for node in model.graph.node)),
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
    from quantization.quantizer import quantize_model

    output = args.output_dir.resolve()
    fp32 = output / "pruned.onnx"
    quantized = output / "pruned_dynamic.onnx"
    quantize_model(str(fp32), str(quantized))
    _, _, test, _ = load_datasets(args.data_dir)
    tokens, labels = (tensor.numpy() for tensor in test.tensors)
    fp32_result = evaluate_onnx(fp32, tokens, labels)
    quantized_result = evaluate_onnx(quantized, tokens, labels)
    results = {"test_examples": len(test), fp32.name: fp32_result, quantized.name: quantized_result}
    record(output / "deployment.json", results)
    print(f"FP32 accuracy: {fp32_result['test_accuracy']:.2%}; dynamic: {quantized_result['test_accuracy']:.2%}")

    sample = output / "trec_input.bin"
    tokens[:1].tofile(sample)
    source = quantized.with_suffix(".c")
    converter = (args.onnx2c or default_converter).resolve()
    converter_log = output / "onnx2c.log"
    command = [str(converter), "-l", "1", "--optimizations=fold_casts", str(quantized)]
    with source.open("wb") as c_file, converter_log.open("wb") as log:
        result = subprocess.run(command, stdout=c_file, stderr=log)
    if result.returncode != 0:
        raise RuntimeError(f"onnx2c exited with code {result.returncode}; see {converter_log}")

    executable = output / f"trec_transformer{executable_suffix}"
    main_c = Path(__file__).with_name("main.c")
    subprocess.run([args.cc, "-std=c11", "-O2", str(main_c), str(source), "-o", str(executable), "-lm"],
                   check=True)
    c_output = subprocess.check_output([str(executable), str(sample)], text=True)
    (output / "c_output.txt").write_text(c_output, encoding="utf-8")
    lines = c_output.splitlines()
    logits = np.array([float(line.split()[1]) for line in lines[:len(CLASSES)]])
    if not np.isfinite(logits).all():
        raise RuntimeError("C produced a non-finite score.")
    label = int(labels[0])
    prediction = int(lines[-1].split()[1])
    results["c"] = {
        "source": source.name,
        "sample_index": 0,
        "sample_label": label,
        "sample_class": CLASSES[label],
        "prediction": prediction,
        "prediction_class": CLASSES[prediction],
        "sample_logits": logits.tolist(),
        "max_logit_difference": float(np.max(np.abs(logits - quantized_result["sample_logits"]))),
    }
    record(output / "deployment.json", results)
    print(f"C test sample: {CLASSES[prediction]}, expected {CLASSES[label]}")


if __name__ == "__main__":
    main()
