"""Train, fine-tune and prune the question Transformer with EAIoT."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import CLASSES, SEED, SEQ_LEN, load_datasets
from model import BLOCKS, FFN_WIDTH, HEADS, WIDTH, get_dummy_input, get_model


DEVICE = "cuda"
BATCH_SIZE = 64
TRAIN_EPOCHS, FINETUNE_EPOCHS = 25, 5
TRAIN_LR, FINETUNE_LR = 0.002, 0.0003


def record(path, results):
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def baseline(output, train, validation, test, vocab):
    from converters.export_onnx import export_to_onnx
    from trainers.evaluation import evaluate_classification
    from trainers.train import train_model

    model = get_model().to(DEVICE)
    training = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
    train_eval, validation_eval, test_eval = (
        DataLoader(split, batch_size=128) for split in (train, validation, test)
    )
    history = []
    for phase, epochs, rate in (("train", TRAIN_EPOCHS, TRAIN_LR),
                                ("finetune", FINETUNE_EPOCHS, FINETUNE_LR)):
        best_state, best_row = None, None

        def measure(current, epoch):
            nonlocal best_state, best_row
            accuracy = evaluate_classification(current, validation_eval, DEVICE)
            row = {"phase": phase, "epoch": epoch, "validation_accuracy": accuracy}
            history.append(row)
            print(row, flush=True)
            if best_row is None or accuracy > best_row["validation_accuracy"]:
                best_state = {name: value.detach().cpu().clone() for name, value in current.state_dict().items()}
                best_row = row

        train_model(model, training, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=rate),
                    epochs=epochs, device=DEVICE, log_interval=0, epoch_end_callback=measure)
        model.load_state_dict(best_state)

    train_accuracy = evaluate_classification(model, train_eval, DEVICE)
    test_accuracy = evaluate_classification(model, test_eval, DEVICE)
    model.cpu()
    torch.save(model.state_dict(), output / "baseline.pt")
    export_to_onnx(model, get_dummy_input(), str(output / "baseline.onnx"))
    record(output / "vocab.json", vocab)
    results = {
        "device": torch.cuda.get_device_name(),
        "seed": SEED,
        "classes": CLASSES,
        "vocab_size": len(vocab),
        "sequence_length": SEQ_LEN,
        "encoder_blocks": BLOCKS,
        "hidden_size": WIDTH,
        "attention_heads": HEADS,
        "ffn_size": FFN_WIDTH,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "test_examples": len(test),
        "train_epochs": TRAIN_EPOCHS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_lr": TRAIN_LR,
        "finetune_lr": FINETUNE_LR,
        "selected": best_row,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "history": history,
    }
    record(output / "baseline.json", results)
    print(f"Train accuracy: {train_accuracy:.2%}; test accuracy: {test_accuracy:.2%}; selected: {best_row}")


def prune_model(output, train, validation, test):
    from converters.export_onnx import export_to_onnx
    from pruning.pruner import PruningConfig, apply_pruning, finalize_pruning, pruning_sparsity
    from trainers.evaluation import evaluate_classification

    reference = json.loads((output / "baseline.json").read_text(encoding="utf-8"))
    minimum_validation_accuracy = reference["selected"]["validation_accuracy"] - 0.01
    checkpoint = torch.load(output / "baseline.pt", map_location="cpu", weights_only=True)
    validation_loader = DataLoader(validation, batch_size=128)
    trials = []
    models = []
    for rate in (0.20, 0.40):
        model = get_model()
        model.load_state_dict(checkpoint)
        model.to(DEVICE)
        linear_names = [name for name, layer in model.named_modules() if isinstance(layer, nn.Linear)]
        targets = [name for name in linear_names if name.endswith((".ffn_in", ".ffn_out"))]
        config = PruningConfig(mode="after", amount=rate, layers="linear",
                               exclude=tuple(name for name in linear_names if name not in targets))
        apply_pruning(model, config)
        finalize_pruning(model, config)
        zeros, weights, sparsity = pruning_sparsity(model, config)
        accuracy = evaluate_classification(model, validation_loader, DEVICE)
        row = {"amount": rate, "validation_accuracy": accuracy, "zeros": zeros,
               "weights": weights, "sparsity": sparsity}
        trials.append(row)
        models.append(model)
        print(row, flush=True)

    passed = [i for i, row in enumerate(trials) if row["validation_accuracy"] >= minimum_validation_accuracy]
    if passed:
        selected = max(passed, key=lambda i: trials[i]["amount"])
    else:
        selected = max(range(len(trials)), key=lambda i: trials[i]["validation_accuracy"])
    model = models[selected]
    train_accuracy = evaluate_classification(model, DataLoader(train, batch_size=128), DEVICE)
    test_accuracy = evaluate_classification(model, DataLoader(test, batch_size=128), DEVICE)
    model.cpu()
    torch.save(model.state_dict(), output / "pruned.pt")
    export_to_onnx(model, get_dummy_input(), str(output / "pruned.onnx"))
    record(output / "pruning.json", {
        "targets": targets,
        "trials": trials,
        "minimum_validation_accuracy": minimum_validation_accuracy,
        "meets_validation_limit": bool(passed),
        "selected": trials[selected],
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "test_change_pp": (test_accuracy - reference["test_accuracy"]) * 100,
    })
    print(f"Selected {trials[selected]['amount']:.0%}; test accuracy: {test_accuracy:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "prune"))
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework_dir.resolve()))
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, validation, test, vocab = load_datasets(args.data_dir)
    if args.stage == "baseline":
        baseline(args.output_dir, train, validation, test, vocab)
    else:
        prune_model(args.output_dir, train, validation, test)


if __name__ == "__main__":
    main()
