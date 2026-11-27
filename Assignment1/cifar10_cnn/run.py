"""Evaluate and export the pretrained CIFAR-10 baseline with EAIoT."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from dataset import load_datasets
from model import get_dummy_input, get_model


CHECKPOINT_URL = (
    "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/"
    "cifar10_resnet20-4118986f.pt"
)


def record(path, results):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def baseline(output, train, test):
    from converters.export_onnx import export_to_onnx
    from trainers.evaluation import evaluate_classification

    state = torch.hub.load_state_dict_from_url(
        CHECKPOINT_URL, model_dir=str(output), map_location="cpu",
        check_hash=True, weights_only=True,
    )
    model = get_model()
    model.load_state_dict(state)
    train_accuracy = evaluate_classification(model, DataLoader(train, batch_size=256), "cuda")
    test_accuracy = evaluate_classification(model, DataLoader(test, batch_size=256), "cuda")
    if test_accuracy < 0.90:
        raise RuntimeError(f"Baseline test accuracy {test_accuracy:.2%} is below 90%.")
    model.cpu()
    torch.save(model.state_dict(), output / "baseline.pt")
    onnx_path = output / "baseline.onnx"
    export_to_onnx(model, get_dummy_input(), str(onnx_path))
    record(output / "baseline.json", {
        "checkpoint_url": CHECKPOINT_URL,
        "device": torch.cuda.get_device_name(),
        "local_epochs": 0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_examples": len(train),
        "test_examples": len(test),
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "onnx_bytes": onnx_path.stat().st_size,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline",))
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework_dir.resolve()))
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, test = load_datasets(args.data_dir)
    baseline(args.output_dir, train, test)


if __name__ == "__main__":
    main()
