import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import torch


ASSIGNMENT_DIR = Path(__file__).resolve().parents[1]
BASELINE = ASSIGNMENT_DIR / "output" / "eaiot_mlp_baseline" / "mnist_mlp.pt"


def summarize_weights(checkpoint: Path) -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = [
        tensor for name, tensor in state.items()
        if name.endswith(".weight") and tensor.ndim == 2
    ]
    if not weights:
        raise ValueError(f"No linear weights in {checkpoint}")

    total = sum(tensor.numel() for tensor in weights)
    zeros = total - sum(torch.count_nonzero(tensor).item() for tensor in weights)
    return {"total_weights": total, "zero_weights": zeros, "sparsity_percent": 100 * zeros / total}


def run_experiment(framework: Path, command: list[str], output_dir: Path) -> dict:
    print(subprocess.list2cmdline(command), flush=True)
    result = subprocess.run(
        command, cwd=framework, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    accuracy = re.search(r"^Test accuracy: ([\d.]+)%", result.stdout, re.MULTILINE)
    if accuracy is None:
        raise ValueError("EAIoT did not report test accuracy")

    checkpoint = output_dir / "mnist_mlp_pruned.pt"
    onnx_model = output_dir / "mnist_mlp_pruned.onnx"
    return {
        "command_argv": command,
        "test_accuracy_percent": float(accuracy[1]),
        **summarize_weights(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "onnx_bytes": onnx_model.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 1's two 20% EAIoT pruning experiments.")
    parser.add_argument("--framework-dir", type=Path, required=True, help="EAIoT-Frontend checkout")
    parser.add_argument(
        "--output-dir", type=Path, default=ASSIGNMENT_DIR / "output" / "eaiot_mlp_pruning_20",
        help="New directory for the two runs and their metrics",
    )
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    output = args.output_dir.resolve()
    if not (framework / "main.py").is_file():
        parser.error("--framework-dir must contain EAIoT's main.py")
    if not BASELINE.is_file():
        parser.error(f"Baseline checkpoint missing at {BASELINE}")
    if output.exists():
        parser.error("--output-dir already exists. Choose a new directory for this run.")

    common = [
        sys.executable, "-u", "main.py",
        "--model-file", "models/mnist_mlp.py",
        "--dataset-file", "datasets/mnist.py",
        "--data-path", str(ASSIGNMENT_DIR / "data"),
        "--classification", "true", "--device", "cuda",
        "--prune-amount", "0.2", "--prune-method", "l1_unstructured",
        "--prune-layers", "linear", "--prune-scope", "local",
        "--prune-bias", "false", "--prune-finalize", "true", "--quantize", "none",
    ]
    output.mkdir(parents=True)
    after_dir = output / "after"
    during_dir = output / "during"
    after = run_experiment(framework, common + [
        "--train", "false", "--weights-path", str(BASELINE),
        "--prune", "after", "--output-dir", str(after_dir),
    ], after_dir)
    during = run_experiment(framework, common + [
        "--train", "true", "--epochs", "5", "--prune", "during",
        "--prune-start-epoch", "2", "--prune-frequency", "2", "--output-dir", str(during_dir),
    ], during_dir)
    metrics = {"after_training": after, "during_training": during}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
