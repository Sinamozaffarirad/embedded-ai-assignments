import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
ASSIGNMENT_DIR = Path(__file__).resolve().parent


class MNISTMLP(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )


def load_mnist() -> tuple[DataLoader, DataLoader]:
    data_dir = ASSIGNMENT_DIR / "data"
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(data_dir, train=False, transform=transform)
    shuffle_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_set, batch_size=128, shuffle=True, generator=shuffle_generator
    )
    test_loader = DataLoader(test_set, batch_size=128)
    return train_loader, test_loader


def train(model: nn.Module, batches: DataLoader, epochs: int) -> None:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for images, labels in batches:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)

        mean_loss = total_loss / len(batches.dataset)
        print(f"Epoch {epoch}/{epochs} | training loss: {mean_loss:.4f}", flush=True)


@torch.inference_mode()
def count_correct(model: nn.Module, batches: DataLoader) -> int:
    model.eval()
    correct = 0
    for images, labels in batches:
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
    return correct


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the unpruned MNIST MLP.")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    train_loader, test_loader = load_mnist()
    model = MNISTMLP()
    train(model, train_loader, args.epochs)

    correct = count_correct(model, test_loader)
    test_examples = len(test_loader.dataset)
    accuracy = 100 * correct / test_examples

    output_dir = ASSIGNMENT_DIR / "output" / "mnist_mlp_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_dir / "checkpoint.pt"
    metrics_file = output_dir / "metrics.json"
    torch.save(model.state_dict(), checkpoint_file)

    metrics = {
        "command_argv": sys.orig_argv,
        "task": "classification",
        "epochs": args.epochs,
        "seed": SEED,
        "pruning_amount": 0.0,
        "test_correct": correct,
        "test_examples": test_examples,
        "test_accuracy_percent": accuracy,
        "output_files": [checkpoint_file.name, metrics_file.name],
    }
    metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Test accuracy: {accuracy:.2f}% ({correct}/{test_examples})")
    print(f"Output files: {checkpoint_file} and {metrics_file}")


if __name__ == "__main__":
    main()
