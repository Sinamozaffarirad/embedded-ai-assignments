"""Run every generated C model on its full test set and compare it with ONNX Runtime."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def run_c(main_c, source, inputs, work, cc):
    executable = work / f"{source.stem}.exe"
    subprocess.run([cc, "-std=c11", "-O2", str(main_c), str(source), "-o", str(executable), "-lm"],
                   check=True)
    samples = work / f"{source.stem}_inputs.bin"
    np.ascontiguousarray(inputs).tofile(samples)
    return subprocess.check_output([str(executable), str(samples)], text=True).splitlines()


def predictions(lines):
    return np.array([int(line.split()[1]) for line in lines if line.startswith("prediction ")])


def count_onnx_correct(model, inputs, labels):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return sum(int(session.run(None, {input_name: image[None]})[0].argmax()) == int(label)
               for image, label in zip(inputs, labels, strict=True))

def classification(name, main_c, source, inputs, labels, onnx_correct, work, cc):
    predicted = predictions(run_c(main_c, source, inputs, work, cc))
    if predicted.shape != labels.shape:
        raise ValueError(f"{name}: expected {labels.size} predictions, received {predicted.size}.")
    correct = int(np.count_nonzero(predicted == labels))
    print(f"{name}: C {correct}/{len(labels)}, ONNX Runtime {onnx_correct}/{len(labels)}", flush=True)
    return {"c_source": str(source.relative_to(ROOT)), "test_examples": len(labels),
            "c_correct": correct, "c_accuracy": correct / len(labels),
            "onnx_correct": onnx_correct, "onnx_accuracy": onnx_correct / len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "c_evaluation.json")
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    sys.path.insert(0, str(framework))
    out = ROOT / "output"
    results = {}

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)

        from datasets.mnist import get_dataloaders
        _, test_loader = get_dataloaders(root=str(args.data_dir), test_batch_size=10000, download=False)
        images, labels = (torch.cat(parts).numpy() for parts in zip(*test_loader))
        mnist = out / "eaiot_mnist_cnn"
        for variant, source, model in (
            ("fp32", "fp32/mnist_cnn_pruned.c", "pruned/mnist_cnn_pruned.onnx"),
            ("static", "static/mnist_cnn_pruned_quant.c", "static/mnist_cnn_pruned_quant.onnx"),
        ):
            onnx_correct = count_onnx_correct(mnist / model, images, labels)
            results[f"mnist_cnn_{variant}"] = classification(
                f"MNIST CNN {variant}", ROOT / "mnist_cnn/main.c", mnist / source,
                images, labels, onnx_correct, work, args.cc)

        cifar = load_module("cifar_dataset", ROOT / "cifar10_cnn/dataset.py")
        _, test = cifar.load_datasets(args.data_dir, download=False)
        deployment = json.loads((out / "eaiot_cifar10/deployment.json").read_text(encoding="utf-8"))
        results["cifar10_static"] = classification(
            "CIFAR-10 static", ROOT / "cifar10_cnn/main.c", out / "eaiot_cifar10" / deployment["c_source"],
            test.tensors[0].numpy(), test.tensors[1].numpy(),
            deployment[Path(deployment["c_source"]).with_suffix(".onnx").name]["test_correct"], work, args.cc)

        trec = load_module("trec_dataset", ROOT / "small_transformer/dataset.py")
        _, _, test, _ = trec.load_datasets(args.data_dir, download=False)
        deployment = json.loads((out / "eaiot_small_transformer/deployment.json").read_text(encoding="utf-8"))
        results["transformer_dynamic"] = classification(
            "Transformer dynamic", ROOT / "small_transformer/main.c",
            out / "eaiot_small_transformer/pruned_dynamic.c", test.tensors[0].numpy(),
            test.tensors[1].numpy(), deployment["pruned_dynamic.onnx"]["test_correct"], work, args.cc)

        # Same series and split as sine_lstm/run.py.
        from datasets.sine import SineWaveDataset
        torch.manual_seed(42)
        series = SineWaveDataset(seq_len=12, total_length=24000, noise_std=0.05)
        test = Subset(series, range(int(24000 * 0.8), len(series)))
        windows = np.stack([test[i][0].numpy() for i in range(len(test))]).astype(np.float32)
        targets = np.array([test[i][1].item() for i in range(len(test))])
        saved = np.fromfile(out / "eaiot_sine_lstm/sine_input.bin", dtype=np.float32)
        if not np.array_equal(windows[0].ravel(), saved):
            raise RuntimeError("The rebuilt Sine test split differs from sine_input.bin.")
        lines = run_c(ROOT / "sine_lstm/main.c", out / "eaiot_sine_lstm/sine_lstm_static.c", windows, work, args.cc)
        values = np.array([float(line) for line in lines])
        if values.shape != targets.shape or not np.isfinite(values).all():
            raise ValueError("Expected one finite C prediction for every Sine test window.")
        c_mse = float(np.mean((values - targets) ** 2))
        sine = json.loads((out / "eaiot_sine_lstm/metrics.json").read_text(encoding="utf-8"))["onnx"]
        results["sine_lstm_static"] = {
            "c_source": "output/eaiot_sine_lstm/sine_lstm_static.c", "test_examples": len(targets),
            "c_mse": c_mse, "onnx_static_mse": sine["sine_lstm_static.onnx"]["mse"],
            "onnx_fp32_mse": sine["sine_lstm.onnx"]["mse"],
        }
        print(f"Sine static: C MSE {c_mse:.6f}, ONNX Runtime {sine['sine_lstm_static.onnx']['mse']:.6f}")

    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
