"""Arquiteturas CNN padronizadas para síntese e avaliação cross-architecture no CIFAR-10.

Segue rigorosamente Zhao, Mopuri & Bilen (ICLR 2021):
- ConvNet-3: [Conv3x3(128) -> InstanceNorm -> ReLU -> AvgPool2x2] x 3 + Linear (Kaiming init)
- ResNet-18 (CIFAR 32x32): conv 3x3 stride 1 inicial + InstanceNorm (ou BatchNorm)
- VGG-11 (CIFAR 32x32): blocos conv + InstanceNorm + AvgPool + Linear
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_norm(num_channels: int, norm: str = "instance") -> nn.Module:
    if norm == "instance":
        return nn.GroupNorm(num_channels, num_channels, affine=True)  # Equivalente a InstanceNorm2d(affine=True) estável em batch=1
    if norm == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Normalização não suportada: {norm}")


class ConvNet3(nn.Module):
    """ConvNet de 3 blocos (largura 128) padrão de Zhao et al. (2021)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        width: int = 128,
        depth: int = 3,
        norm: str = "instance",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for _ in range(depth):
            layers.append(nn.Conv2d(c_in, width, kernel_size=3, padding=1))
            layers.append(_make_norm(width, norm))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            c_in = width
        self.features = nn.Sequential(*layers)
        feat_dim = width * (32 // (2 ** depth)) ** 2
        self.classifier = nn.Linear(feat_dim, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        return out.view(out.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, norm: str = "instance") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _make_norm(planes, norm)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _make_norm(planes, norm)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                _make_norm(planes * self.expansion, norm),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet18CIFAR(nn.Module):
    """ResNet-18 adaptada para CIFAR-10 (32x32) com InstanceNorm para conjuntos condensados."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, norm: str = "instance") -> None:
        super().__init__()
        self.in_planes = 64
        self.norm = norm
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = _make_norm(64, norm)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AvgPool2d(4)
        self.classifier = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride=s, norm=self.norm))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return out.view(out.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))


class VGG11CIFAR(nn.Module):
    """VGG-11 adaptada para CIFAR-10 (32x32) com InstanceNorm e AvgPool."""

    _CFG: list[int | str] = [64, "P", 128, "P", 256, 256, "P", 512, 512, "P", 512, 512, "P"]

    def __init__(self, in_channels: int = 3, num_classes: int = 10, norm: str = "instance") -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for item in self._CFG:
            if item == "P":
                layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            else:
                c_out = int(item)
                layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, padding=1))
                layers.append(_make_norm(c_out, norm))
                layers.append(nn.ReLU(inplace=True))
                c_in = c_out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        return out.view(out.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))


def get_network(arch: str, num_classes: int = 10, norm: str = "instance") -> nn.Module:
    key = arch.lower().strip()
    if key == "convnet3":
        return ConvNet3(num_classes=num_classes, norm=norm)
    if key == "resnet18":
        return ResNet18CIFAR(num_classes=num_classes, norm=norm)
    if key == "vgg11":
        return VGG11CIFAR(num_classes=num_classes, norm=norm)
    raise ValueError(f"Arquitetura desconhecida: {arch}. Use 'convnet3', 'resnet18' ou 'vgg11'.")
