import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import onnx
import onnxruntime as ort
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
PRUNE_EPOCHS = (2, 4)


def main():
    parser = argparse.ArgumentParser(description="Select MNIST pruning rates and compare ONNX quantization.")
    parser.add_argument("--framework-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-after-percent", type=int, metavar="PERCENT",
                        help="Evaluate one post-training pruning rate and skip the sweep and export.")
    args = parser.parse_args()
    if args.check_after_percent is not None and not 0 < args.check_after_percent < 100:
        parser.error("--check-after-percent must be between 1 and 99.")
    output = args.output_dir.resolve()
    sys.path.insert(0, str(args.framework_dir.resolve()))
    from converters.export_onnx import export_to_onnx
    from datasets.mnist import get_dataloaders
    from models.mnist_mlp import get_model
    from pruning import PruningConfig, apply_pruning, finalize_pruning, pruning_sparsity
    from quantization.quantizer import quantize_model
    from trainers.evaluation import evaluate_classification
    from trainers.train import train_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_loader, test_loader = get_dataloaders(root=ROOT / "data")
    train, test = train_loader.dataset, test_loader.dataset

    def tensors(dataset):
        pixel_values = Image.frombytes("L", (256, 1), bytes(range(256)))
        lookup = dataset.transform(pixel_values).flatten().to(device)
        images = lookup[dataset.data.to(device=device, dtype=torch.long)].unsqueeze(1)
        torch.testing.assert_close(images[0].cpu(), dataset[0][0], rtol=0, atol=0)
        return images, dataset.targets.to(device)

    train_images, train_labels = tensors(train)
    test_images, test_labels = tensors(test)
    split = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))
    validation_ids = split[:5000].to(device)
    fit_ids = split[5000:].to(device)
    validation = list(zip(train_images[validation_ids].split(1000), train_labels[validation_ids].split(1000)))
    testing = list(zip(test_images.split(1000), test_labels.split(1000)))
    shuffle = torch.Generator().manual_seed(SEED)
    epoch_orders = [fit_ids[torch.randperm(len(fit_ids), generator=shuffle).to(device)] for _ in range(5)]

    class TrainingBatches:
        def __init__(self):
            self.orders = iter(epoch_orders)

        def __iter__(self):
            for batch in next(self.orders).split(train_loader.batch_size):
                yield train_images[batch], train_labels[batch]

    torch.manual_seed(SEED)
    initial = get_model().to(device)
    config = PruningConfig(mode="after", amount=0.2, layers="linear")

    def fit(amount=None):
        model = deepcopy(initial)
        step = None if amount is None else replace(
            config, mode="during", amount=1 - (1 - amount) ** (1 / len(PRUNE_EPOCHS))
        )

        def on_epoch(current, epoch):
            if step is not None and epoch in PRUNE_EPOCHS:
                apply_pruning(current, step)

        train_model(model, TrainingBatches(), torch.nn.CrossEntropyLoss(),
                    torch.optim.Adam(model.parameters(), lr=0.001), epochs=5, device=device,
                    log_interval=0, epoch_end_callback=on_epoch)
        if step is not None:
            finalize_pruning(model, step)
        return model

    def prune_after(model, amount):
        pruned = deepcopy(model)
        settings = replace(config, amount=amount)
        apply_pruning(pruned, settings)
        finalize_pruning(pruned, settings)
        return pruned

    output.mkdir(parents=True, exist_ok=False)
    baseline = fit()
    baseline_correct = round(evaluate_classification(baseline, validation, device=device) * len(validation_ids))
    minimum_correct = baseline_correct - len(validation_ids) // 200
    if args.check_after_percent is not None:
        rate = args.check_after_percent
        model = prune_after(baseline, rate / 100)
        baseline_test_correct = round(evaluate_classification(baseline, testing, device=device) * len(test))
        test_correct = round(evaluate_classification(model, testing, device=device) * len(test))
        validation_correct = round(evaluate_classification(model, validation, device=device) * len(validation_ids))
        minimum_test_correct = baseline_test_correct - len(test) // 200
        metrics = {
            "seed": SEED, "device": device, "train_size": len(fit_ids), "pruning_percent": rate,
            "validation_size": len(validation_ids), "baseline_validation_correct": baseline_correct,
            "validation_correct": validation_correct, "test_size": len(test),
            "baseline_test_correct": baseline_test_correct, "test_correct": test_correct,
            "minimum_test_correct": minimum_test_correct, "passed_test": test_correct >= minimum_test_correct,
        }
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return
    results = {}
    selected = {}
    for mode in ("after", "during"):
        trials = {}
        best_rate = -1
        best_model = None

        def trial(rate):
            nonlocal best_rate, best_model
            amount = rate / 100
            print(f"{mode}: pruning {rate}%", flush=True)
            if mode == "after":
                model = prune_after(baseline, amount)
            else:
                model = fit(amount)
            correct = round(evaluate_classification(model, validation, device=device) * len(validation_ids))
            zeros, total, _ = pruning_sparsity(model, config)
            passed = correct >= minimum_correct
            trials[rate] = {"validation_correct": correct, "passed": passed, "zero_weights": zeros, "weights": total}
            print(trials[rate], flush=True)
            if passed and rate > best_rate:
                best_rate, best_model = rate, model

        trial(20)
        if not trials[20]["passed"]:
            trial(10)
        for rate in (*range(30, 100, 10), 99):
            trial(rate)
        if best_rate < 0:
            trial(0)
        if best_rate < 99:
            ceiling = min(rate for rate in trials if rate > best_rate)
            for rate in range(best_rate + 2, ceiling, 2):
                trial(rate)
            if best_rate + 1 not in trials:
                trial(best_rate + 1)
        results[mode] = {"trials": dict(sorted(trials.items())), "selected_percent": best_rate}
        selected[mode] = best_model

    source_mode = max(selected, key=lambda mode: (
        results[mode]["selected_percent"],
        results[mode]["trials"][results[mode]["selected_percent"]]["validation_correct"],
    ))
    for mode, model in selected.items():
        results[mode]["test_correct"] = round(evaluate_classification(model, testing, device=device) * len(test))
        torch.save(model.cpu().state_dict(), output / f"{mode}_selected.pt")
    fp32 = output / "pruned_fp32.onnx"
    export_to_onnx(selected[source_mode], torch.zeros(1, 1, 28, 28), str(fp32))
    calibration_ids = [int(split[5000:][train.targets[split[5000:]] == label][index])
                       for label in range(10) for index in range(20)]
    calibration = train_images[calibration_ids].cpu().split(1)
    dynamic, static = output / "pruned_dynamic.onnx", output / "pruned_static.onnx"
    quantize_model(str(fp32), str(dynamic))
    quantize_model(str(fp32), str(static), calibration_loader=calibration)

    onnx_results = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    images, labels = test_images.cpu().numpy(), test_labels.cpu().tolist()
    for path in (fp32, dynamic, static):
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        correct = sum(int(session.run(None, {input_name: image[None]})[0].argmax()) == label
                      for image, label in zip(images, labels, strict=True))
        onnx_results[path.name] = {
            "test_correct": correct, "bytes": path.stat().st_size,
            "operators": dict(Counter(node.op_type for node in graph.graph.node)),
            "weights": {tensor.name: onnx.TensorProto.DataType.Name(tensor.data_type)
                        for tensor in graph.graph.initializer if len(tensor.dims) == 2},
        }

    metrics = {
        "seed": SEED, "device": device, "train_size": len(fit_ids), "validation_size": len(validation_ids),
        "test_size": len(test), "baseline_validation_correct": baseline_correct,
        "minimum_validation_correct": minimum_correct,
        "baseline_test_correct": round(evaluate_classification(baseline, testing, device=device) * len(test)),
        "pruning": results, "onnx_source_method": source_mode, "calibration_indices": calibration_ids,
        "onnx": onnx_results,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
