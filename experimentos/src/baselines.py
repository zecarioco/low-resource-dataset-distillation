"""Geração dos baselines clássicos: Seleção Aleatória (Random) e Coreset Herding."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data import CIFAR10Bundle, load_cifar10, make_tensor_loader
from src.models import get_network
from src.utils import VRAMTimer, append_csv_row, get_device, get_disk_size_mb, seed_everything


def select_random(bundle: CIFAR10Bundle, ipc: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seleção aleatória estratificada de `ipc` imagens reais por classe."""
    rng = np.random.default_rng(seed)
    imgs_list: list[torch.Tensor] = []
    labs_list: list[torch.Tensor] = []
    for c in range(bundle.num_classes):
        idx = rng.choice(bundle.indices_by_class[c], size=ipc, replace=False)
        imgs_list.append(bundle.images_train[idx])
        labs_list.append(torch.full((ipc,), c, dtype=torch.long))
    return torch.cat(imgs_list, dim=0), torch.cat(labs_list, dim=0)


def _train_feature_extractor(
    bundle: CIFAR10Bundle,
    device: torch.device,
    seed: int,
    epochs: int = 30,
) -> nn.Module:
    """Treina uma ConvNet-3 no CIFAR-10 real para extração de embeddings do Herding."""
    seed_everything(seed)
    net = get_network("convnet3", num_classes=bundle.num_classes, norm="instance").to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    loader = make_tensor_loader(bundle.images_train, bundle.labels_train, batch_size=256, shuffle=True)
    net.train()
    for ep in range(epochs):
        if ep == epochs // 2:
            for pg in opt.param_groups:
                pg["lr"] *= 0.1
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(xb), yb)
            loss.backward()
            opt.step()
    net.eval()
    return net


def select_herding(
    bundle: CIFAR10Bundle,
    ipc: int,
    seed: int,
    device: torch.device,
    extractor_epochs: int = 30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seleciona `ipc` amostras por classe via Herding iterativo no espaço de embeddings."""
    net = _train_feature_extractor(bundle, device=device, seed=seed, epochs=extractor_epochs)

    imgs_list: list[torch.Tensor] = []
    labs_list: list[torch.Tensor] = []

    with torch.no_grad():
        for c in range(bundle.num_classes):
            cls_idx = bundle.indices_by_class[c]
            cls_imgs = bundle.images_train[cls_idx]
            feats_chunks: list[torch.Tensor] = []
            for start in range(0, len(cls_imgs), 256):
                xb = cls_imgs[start : start + 256].to(device)
                f = net.embed(xb)
                f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
                feats_chunks.append(f.cpu())
            feats = torch.cat(feats_chunks, dim=0)  # [N_c, D]
            mean_feat = feats.mean(dim=0, keepdim=True)

            selected: list[int] = []
            selected_mask = torch.zeros(len(cls_idx), dtype=torch.bool)
            running_sum = torch.zeros_like(mean_feat)

            for k in range(1, ipc + 1):
                # Minimiza distância L2 entre a média acumulada candidata e o centroide real da classe
                candidate_means = (running_sum + feats) / float(k)
                dists = torch.norm(candidate_means - mean_feat, dim=1)
                dists[selected_mask] = float("inf")
                best = int(torch.argmin(dists).item())
                selected.append(cls_idx[best])
                selected_mask[best] = True
                running_sum = running_sum + feats[best : best + 1]

            imgs_list.append(bundle.images_train[selected])
            labs_list.append(torch.full((ipc,), c, dtype=torch.long))

    return torch.cat(imgs_list, dim=0), torch.cat(labs_list, dim=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gera baselines Random e Herding para CIFAR-10.")
    p.add_argument("--method", choices=["random", "herding"], required=True)
    p.add_argument("--ipcs", nargs="+", type=int, default=[1, 10, 50, 100])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--extractor-epochs", type=int, default=30)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    bundle = load_cifar10(args.data_dir)
    out_dir = Path(args.results_dir) / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(args.results_dir) / "synthesis_log.csv"

    for seed in args.seeds:
        for ipc in args.ipcs:
            with VRAMTimer(device) as timer:
                if args.method == "random":
                    imgs, labs = select_random(bundle, ipc=ipc, seed=seed)
                else:
                    imgs, labs = select_herding(
                        bundle,
                        ipc=ipc,
                        seed=seed,
                        device=device,
                        extractor_epochs=args.extractor_epochs,
                    )
            save_path = out_dir / f"{args.method}_ipc{ipc}_seed{seed}.pt"
            torch.save({"images": imgs.cpu(), "labels": labs.cpu(), "method": args.method, "ipc": ipc, "seed": seed}, save_path)
            assert timer.result is not None
            disk_mb = get_disk_size_mb(save_path)
            append_csv_row(
                log_csv,
                {
                    "method": args.method,
                    "ipc": ipc,
                    "seed": seed,
                    "K": 0,
                    "T": 0,
                    "inner_steps": 0,
                    "wall_time_sec": timer.result.wall_time_sec,
                    "peak_vram_allocated_mb": timer.result.peak_vram_allocated_mb,
                    "peak_vram_reserved_mb": timer.result.peak_vram_reserved_mb,
                    "disk_mb": disk_mb,
                },
            )
            print(
                f"[{args.method.upper():7s}] IPC={ipc:3d} | seed={seed} | "
                f"tempo={timer.result.wall_time_sec:.2f}s | VRAM={timer.result.peak_vram_allocated_mb:.1f}MB | disco={disk_mb:.3f}MB"
            )


if __name__ == "__main__":
    main()
