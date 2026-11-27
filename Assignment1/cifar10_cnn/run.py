"""Run the CIFAR-10 baseline and pruning experiments with EAIoT."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader, Subset

from dataset import load_datasets
from model import get_dummy_input, get_model


CHECKPOINT_URL = (
    "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/"
    "cifar10_resnet20-4118986f.pt"
)
SEED = 42
PRUNING_RATES = (0.20, 0.40)
FINETUNE_EPOCHS = 2
LEARNING_RATE = 0.0001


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


def prune_models(output, train, test):
    from converters.export_onnx import export_to_onnx
    from pruning.pruner import PruningConfig, apply_pruning, finalize_pruning, pruning_sparsity
    from trainers.evaluation import evaluate_classification
    from trainers.train import train_model

    state = torch.load(output / "baseline.pt", map_location="cpu", weights_only=True)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED)).tolist()
    validation = DataLoader(Subset(train, order[:5000]), batch_size=256)
    tuning_set = Subset(train, order[5000:])
    train_eval = DataLoader(train, batch_size=256)
    test_eval = DataLoader(test, batch_size=256)

    def load_baseline():
        model = get_model()
        model.load_state_dict(state)
        return model.to("cuda")

    reference = load_baseline()
    reference_validation = evaluate_classification(reference, validation, "cuda")
    reference_test = json.loads((output / "baseline.json").read_text(encoding="utf-8"))["test_accuracy"]
    results = {
        "seed": SEED,
        "finetune_examples": len(tuning_set),
        "validation_examples": len(validation.dataset),
        "baseline_validation_accuracy": reference_validation,
        "minimum_validation_accuracy": reference_validation - 0.01,
        "baseline_test_accuracy": reference_test,
        "minimum_test_accuracy": reference_test - 0.01,
        "finetune_epochs": FINETUNE_EPOCHS,
        "finetune_learning_rate": LEARNING_RATE,
        "finetune_batch_size": 128,
    }
    for mode in ("after", "during"):
        trials = []
        selected_model = None
        selected_row = None
        for rate in (*PRUNING_RATES, 0.10):
            if rate == 0.10 and selected_model is not None:
                break
            model = load_baseline()
            config = PruningConfig(mode=mode, amount=rate, start_epoch=1, frequency=2)
            if mode == "during":
                tuning_loader = DataLoader(tuning_set, batch_size=128, shuffle=True,
                                           generator=torch.Generator().manual_seed(SEED))
                optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

                def mask_after_first_epoch(current, epoch):
                    if epoch == config.start_epoch:
                        apply_pruning(current, config)

                train_model(model, tuning_loader, torch.nn.CrossEntropyLoss(), optimizer,
                            epochs=FINETUNE_EPOCHS, device="cuda", epoch_end_callback=mask_after_first_epoch)
            else:
                apply_pruning(model, config)
            finalize_pruning(model, config)
            accuracy = evaluate_classification(model, validation, "cuda")
            zeros, weights, sparsity = pruning_sparsity(model, config)
            row = {"amount": rate, "validation_accuracy": accuracy, "zeros": zeros,
                   "weights": weights, "sparsity": sparsity}
            trials.append(row)
            print(mode, row, flush=True)
            if accuracy + 1e-9 >= results["minimum_validation_accuracy"]:
                if selected_row is None or rate > selected_row["amount"]:
                    selected_model, selected_row = model, row

        if selected_model is None:
            raise RuntimeError(f"No tested rate meets the validation limit for {mode} pruning.")

        stem = f"pruned_{mode}"
        train_accuracy = evaluate_classification(selected_model, train_eval, "cuda")
        test_accuracy = evaluate_classification(selected_model, test_eval, "cuda")
        selected_model.cpu()
        torch.save(selected_model.state_dict(), output / f"{stem}.pt")
        onnx_path = output / f"{stem}.onnx"
        export_to_onnx(selected_model, get_dummy_input(), str(onnx_path))
        results[mode] = {
            "trials": trials,
            "selected": selected_row,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "test_change_pp": (test_accuracy - reference_test) * 100,
            "passes_test_limit": test_accuracy + 1e-9 >= results["minimum_test_accuracy"],
            "onnx_bytes": onnx_path.stat().st_size,
        }
    record(output / "pruning.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "prune"))
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework_dir.resolve()))
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, test = load_datasets(args.data_dir)
    if args.stage == "baseline":
        baseline(args.output_dir, train, test)
    else:
        prune_models(args.output_dir, train, test)


if __name__ == "__main__":
    main()
