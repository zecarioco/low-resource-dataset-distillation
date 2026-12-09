"""Carregamento e pré-processamento padronizado do dataset CIFAR-10."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# Estatísticas exatas do conjunto de treinamento do CIFAR-10 (sem vazamento do teste)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass
class CIFAR10Bundle:
    images_train: torch.Tensor          # [50000, 3, 32, 32] normalizado
    labels_train: torch.Tensor          # [50000] long
    indices_by_class: dict[int, list[int]]
    images_test: torch.Tensor           # [10000, 3, 32, 32] normalizado
    labels_test: torch.Tensor           # [10000] long
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    num_classes: int = 10


def load_cifar10(data_dir: str | Path = "data") -> CIFAR10Bundle:
    """Carrega CIFAR-10 em memória com normalização RGB padrão (sem data augmentation)."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])

    train_ds = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform)
    test_ds = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform)

    images_train = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    labels_train = torch.tensor(train_ds.targets, dtype=torch.long)

    images_test = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
    labels_test = torch.tensor(test_ds.targets, dtype=torch.long)

    indices_by_class: dict[int, list[int]] = {c: [] for c in range(10)}
    for idx, label in enumerate(train_ds.targets):
        indices_by_class[int(label)].append(idx)

    return CIFAR10Bundle(
        images_train=images_train,
        labels_train=labels_train,
        indices_by_class=indices_by_class,
        images_test=images_test,
        labels_test=labels_test,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
        num_classes=10,
    )


def make_tensor_loader(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int = 256,
    shuffle: bool = True,
) -> DataLoader:
    ds = TensorDataset(images, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=False)
