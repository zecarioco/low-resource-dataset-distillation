"""Utilitários de reprodutibilidade, telemetria de GPU/VRAM, tempo e logs."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.utils import make_grid, save_image


def seed_everything(seed: int) -> None:
    """Fixa sementes para reprodutibilidade determinística."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TelemetryResult:
    wall_time_sec: float
    peak_vram_allocated_mb: float
    peak_vram_reserved_mb: float


class VRAMTimer:
    """Context manager para medir tempo de relógio e pico de VRAM com sincronização CUDA."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.result: TelemetryResult | None = None
        self._t0: float = 0.0

    def __enter__(self) -> "VRAMTimer":
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            res_mb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
        else:
            alloc_mb = 0.0
            res_mb = 0.0
        elapsed = time.perf_counter() - self._t0
        self.result = TelemetryResult(
            wall_time_sec=round(elapsed, 4),
            peak_vram_allocated_mb=round(alloc_mb, 2),
            peak_vram_reserved_mb=round(res_mb, 2),
        )


def append_csv_row(csv_path: str | Path, row: dict[str, Any]) -> None:
    """Adiciona uma linha a um CSV, criando cabeçalho se o arquivo ainda não existir."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(json_path: str | Path, data: dict[str, Any]) -> None:
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_disk_size_mb(path: str | Path) -> float:
    """Retorna o tamanho em MB de um arquivo ou diretório."""
    p = Path(path)
    if not p.exists():
        return 0.0
    if p.is_file():
        return round(p.stat().st_size / (1024 ** 2), 4)
    total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(total / (1024 ** 2), 4)


def save_distilled_grid(
    images: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    out_path: str | Path,
    nrow: int = 10,
) -> None:
    """Desnormaliza e salva uma grade visual das imagens sintéticas."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = images.detach().cpu().clone()
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    imgs = (imgs * std_t + mean_t).clamp(0.0, 1.0)
    grid = make_grid(imgs, nrow=nrow, padding=2, pad_value=1.0)
    save_image(grid, str(path))


def get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
