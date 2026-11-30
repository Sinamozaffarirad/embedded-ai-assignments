import argparse
from array import array
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils.data import DataLoader, RandomSampler


ASSIGNMENT_DIR = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
EPOCHS = 5
PRUNE_EPOCHS = (2, 4)
PRUNE_AMOUNT = 0.2


class AuditedSampler(RandomSampler):
    def __init__(self, dataset, seed: int) -> None:
        super().__init__(dataset, generator=torch.Generator().manual_seed(seed))
        self.epoch_order_hashes = []

    def __iter__(self):
        indices = array("I", super().__iter__())
        self.epoch_order_hashes.append(hashlib.sha256(indices).hexdigest())
        return iter(indices)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare matched EAIoT MNIST MLP runs at 20% pruning.")
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ASSIGNMENT_DIR / "output" / "eaiot_mlp_pruning_20" / "paired_metrics.json",
    )
    args = parser.parse_args()
    framework = args.framework_dir.resolve()
    output = args.output.resolve()
    if not (framework / "main.py").is_file():
        parser.error("--framework-dir must contain EAIoT's main.py")
    if output.exists():
        parser.error("--output already exists. Choose a new file for this run.")
    if not torch.cuda.is_available():
        parser.error("Run this study with the EAIoT CUDA environment.")

    sys.path.insert(0, str(framework))
    from datasets.mnist import get_dataloaders
    from models.mnist_mlp import get_model
    from pruning import PruningConfig, apply_pruning, finalize_pruning, pruning_sparsity
    from trainers.evaluation import evaluate_classification
    from trainers.train import train_model

    torch.use_deterministic_algorithms(True)
    train, test = get_dataloaders(root=ASSIGNMENT_DIR / "data")
    after_config = PruningConfig(mode="after", amount=PRUNE_AMOUNT, layers="linear")
    step_amount = 1 - (1 - PRUNE_AMOUNT) ** (1 / len(PRUNE_EPOCHS))
    during_config = replace(after_config, mode="during", amount=step_amount)

    def measure(model) -> dict:
        accuracy = evaluate_classification(model, test, device="cuda")
        zeros, weights, sparsity = pruning_sparsity(model, after_config)
        return {
            "correct": round(accuracy * len(test.dataset)),
            "accuracy_percent": round(100 * accuracy, 2),
            "zero_weights": zeros,
            "total_weights": weights,
            "sparsity_percent": 100 * sparsity,
        }

    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial_model = get_model()
        models = {mode: deepcopy(initial_model).cuda() for mode in ("baseline", "during")}
        samplers = {mode: AuditedSampler(train.dataset, seed) for mode in models}
        before_first_mask = {}
        for mode, model in models.items():
            torch.manual_seed(seed)
            batches = DataLoader(train.dataset, batch_size=train.batch_size, sampler=samplers[mode])

            def finish_epoch(current_model, epoch):
                if epoch == PRUNE_EPOCHS[0]:
                    before_first_mask[mode] = [tensor.detach().cpu().clone() for tensor in current_model.parameters()]
                if mode == "during" and epoch in PRUNE_EPOCHS:
                    apply_pruning(current_model, during_config)

            print(f"Seed {seed}, {mode}", flush=True)
            train_model(model, batches, torch.nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=0.001),
                        epochs=EPOCHS, device="cuda", log_interval=0, epoch_end_callback=finish_epoch)

        order_hashes = samplers["baseline"].epoch_order_hashes
        if len(order_hashes) != EPOCHS or order_hashes != samplers["during"].epoch_order_hashes:
            raise RuntimeError(f"Minibatch order differed for seed {seed}")
        if not all(torch.equal(a, b) for a, b in zip(before_first_mask["baseline"], before_first_mask["during"], strict=True)):
            raise RuntimeError(f"Weights differed before the first mask for seed {seed}")

        after_model = deepcopy(models["baseline"])
        apply_pruning(after_model, after_config)
        finalize_pruning(after_model, after_config)
        finalize_pruning(models["during"], during_config)
        record = {
            "seed": seed,
            "batch_order_sha256_by_epoch": order_hashes,
            "weights_identical_before_first_mask": True,
            "baseline": measure(models["baseline"]),
            "after_training": measure(after_model),
            "during_training": measure(models["during"]),
        }
        results.append(record)
        print(json.dumps(record), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epochs": EPOCHS, "prune_amount": PRUNE_AMOUNT, "prune_after_epochs": PRUNE_EPOCHS,
        "train_examples": len(train.dataset), "test_examples": len(test.dataset),
        "batch_size": train.batch_size, "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "seed_results": results,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
