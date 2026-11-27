"""CIFAR-10 loaders for the EAIoT-Frontend hooks."""

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import CIFAR10


def load_datasets(root, download=True):
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    splits = []
    for train in (True, False):
        dataset = CIFAR10(root, train=train, download=download)
        images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
        images = images.float().div_(255).sub_(mean).div_(std)
        splits.append(TensorDataset(images, torch.tensor(dataset.targets)))
    return tuple(splits)


def get_dataloaders(root="./data", download=True, train_batch_size=128,
                    test_batch_size=256, num_workers=0, shuffle=True):
    train, test = load_datasets(root, download)
    return (
        DataLoader(train, batch_size=train_batch_size, shuffle=shuffle, num_workers=num_workers),
        DataLoader(test, batch_size=test_batch_size, num_workers=num_workers),
    )


def calibration_samples(train, num_samples=200):
    labels = train.tensors[1]
    per_class, remainder = divmod(num_samples, 10)
    indices = []
    for label in range(10):
        count = per_class + (label < remainder)
        indices.extend(torch.where(labels == label)[0][:count].tolist())
    return Subset(train, indices)


def get_calibration_loader(root="./data", batch_size=1, num_samples=200, num_workers=0):
    train, _ = load_datasets(root)
    return DataLoader(calibration_samples(train, num_samples), batch_size=batch_size,
                      num_workers=num_workers)
