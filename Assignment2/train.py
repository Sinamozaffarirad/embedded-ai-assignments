import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "cifar_cnn": "cifar10",
    "tinyllama": "tinyshakespeare_tinyllama",
    "bert": "tinyshakespeare_bert",
}


def use_framework(path):
    import quantization
    path = path.resolve()
    sys.path.insert(0, str(path))
    quantization.__path__.append(str(path / "quantization"))


def arguments(reference=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework-dir", type=Path, default=ROOT.parents[1] / "EAIoT-Frontend")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--models", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=12)
    if reference:
        parser.add_argument("--replay", action="store_true")
        parser.add_argument("--exact", action="store_true")
        parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if reference and args.exact and not args.replay:
        parser.error("--exact requires --replay")
    use_framework(args.framework_dir)
    return args


def load_model(name, args):
    torch.manual_seed(args.seed)
    options = {} if name == "cifar_cnn" else {"seq_len": args.seq_len}
    return import_module("models." + name).get_model(**options)


def load_data(name, args):
    options = {} if name == "cifar_cnn" else {"seq_len": args.seq_len}
    dataset = import_module("datasets." + DATASETS[name])
    return dataset.get_dataloaders(
        root=str(args.data_dir), train_batch_size=128 if name == "cifar_cnn" else 512,
        test_batch_size=256, **options,
    )


def batch_loss(logits, target):
    scores = logits.movedim(1, -1).reshape(-1, logits.shape[1])
    return cross_entropy(scores, target.reshape(-1), ignore_index=-100)


def train_model(name, args, device):
    model = load_model(name, args)
    train, _ = load_data(name, args)
    model.to(device).train()
    epochs = 10 if name == "cifar_cnn" else 1
    if name == "cifar_cnn":
        images, labels = zip(*train)
        cache = TensorDataset(torch.cat(images), torch.cat(labels))
        del images, labels
        train = DataLoader(cache, batch_size=train.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    for epoch in range(epochs):
        total = torch.zeros((), dtype=torch.float64, device=device)
        count = torch.zeros((), dtype=torch.long, device=device)
        for x, target in train:
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model(x.to(device)), target)
            loss.backward()
            optimizer.step()
            valid = (target != -100).sum()
            total += loss.detach().double() * valid
            count += valid
        if not count.item() or not torch.isfinite(total):
            raise ValueError(f"Invalid training loss for {name} at epoch {epoch + 1}")
        history.append((total / count).item())
        print(name, epoch + 1, history[-1], flush=True)

    out = args.output_dir / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), out / "fp32.pt")
    record = {
        "seed": args.seed, "epochs": epochs, "batch_size": train.batch_size,
        "samples": len(train.dataset), "optimizer": "Adam", "lr": 0.001,
        "seq_len": None if name == "cifar_cnn" else args.seq_len,
        "training_loss": history, "device": str(device), "torch": torch.__version__,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    (out / "training.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args = arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    for name in args.models:
        train_model(name, args, device)
