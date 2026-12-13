"""Avaliação padronizada (Stage T): treino do zero em dados sintéticos, coresets ou dataset completo."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

from src.control import check_stop
from src.data import CIFAR10Bundle, load_cifar10, make_tensor_loader
from src.models import get_network
from src.utils import VRAMTimer, append_csv_row, get_device, get_disk_size_mb, save_json, seed_everything


def train_and_evaluate(
    arch: str,
    images_train: torch.Tensor,
    labels_train: torch.Tensor,
    images_test: torch.Tensor,
    labels_test: torch.Tensor,
    device: torch.device,
    seed: int = 0,
    epochs: int = 300,
    lr: float = 0.01,
    batch_size: int = 256,
    norm: str = "instance",
) -> dict[str, Any]:
    """Treina uma CNN do zero e mede Acurácia Top-1, F1-Macro, Matriz de Confusão, Tempo e VRAM."""
    seed_everything(seed)
    net = get_network(arch, num_classes=10, norm=norm).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    lr_schedule = [epochs // 2 + 1]

    train_loader = make_tensor_loader(images_train, labels_train, batch_size=min(batch_size, len(images_train)), shuffle=True)
    test_loader = make_tensor_loader(images_test, labels_test, batch_size=256, shuffle=False)

    with VRAMTimer(device) as timer:
        net.train()
        for ep in range(epochs):
            if ep in lr_schedule:
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.1
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(net(xb), yb)
                loss.backward()
                optimizer.step()
            if len(images_train) >= 10000 and ((ep + 1) % 20 == 0 or ep == 0):
                print(f"    [TRAIN {arch} seed={seed}] época {ep + 1}/{epochs} | loss={loss.item():.4f}", flush=True)

    # Avaliação no conjunto real de teste (10.000 imagens)
    net.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            preds = net(xb).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    acc = float((y_pred == y_true).mean() * 100.0)
    f1_mac = float(f1_score(y_true, y_pred, average="macro") * 100.0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    per_class_acc = (cm.diagonal() / cm.sum(axis=1) * 100.0).round(2).tolist()

    assert timer.result is not None
    return {
        "test_acc": round(acc, 4),
        "test_f1_macro": round(f1_mac, 4),
        "wall_time_sec": timer.result.wall_time_sec,
        "peak_vram_allocated_mb": timer.result.peak_vram_allocated_mb,
        "peak_vram_reserved_mb": timer.result.peak_vram_reserved_mb,
        "confusion_matrix": cm.tolist(),
        "per_class_acc": per_class_acc,
    }


def evaluate_saved_dataset(
    bundle: CIFAR10Bundle,
    dataset_path: Path | None,
    method: str,
    ipc: int,
    syn_seed: int,
    archs: list[str],
    eval_seeds: int,
    epochs: int,
    lr: float,
    out_csv: Path,
    cm_dir: Path,
) -> None:
    device = get_device()
    if dataset_path is None:
        images_train = bundle.images_train
        labels_train = bundle.labels_train
        disk_mb = get_disk_size_mb(Path("data/cifar-10-batches-py"))
    else:
        ckpt = torch.load(dataset_path, map_location="cpu", weights_only=True)
        images_train = ckpt["images"]
        labels_train = ckpt["labels"]
        disk_mb = get_disk_size_mb(dataset_path)

    existing_keys: set[tuple[str, int, int, str, int]] = set()
    if out_csv.exists() and out_csv.stat().st_size > 0:
        prev_df = pd.read_csv(out_csv)
        for row in prev_df[["method", "ipc", "syn_seed", "arch", "eval_seed"]].itertuples(index=False):
            existing_keys.add((str(row.method), int(row.ipc), int(row.syn_seed), str(row.arch), int(row.eval_seed)))

    for arch in archs:
        accs: list[float] = []
        cm_sum = np.zeros((10, 10), dtype=np.int64)
        ran_any = False
        for es in range(eval_seeds):
            check_stop(f"eval {method} IPC={ipc} seed={syn_seed} {arch} es={es}")
            eval_seed = 1000 * syn_seed + es
            if (method, ipc, syn_seed, arch, eval_seed) in existing_keys:
                print(f"    [SKIP SEED] {method:8s} | IPC={ipc:4d} | syn_seed={syn_seed} | {arch:8s} | eval_seed={eval_seed}", flush=True)
                continue
            ran_any = True
            res = train_and_evaluate(
                arch=arch,
                images_train=images_train,
                labels_train=labels_train,
                images_test=bundle.images_test,
                labels_test=bundle.labels_test,
                device=device,
                seed=eval_seed,
                epochs=epochs,
                lr=lr,
                norm="instance",
            )
            accs.append(res["test_acc"])
            cm_sum += np.array(res["confusion_matrix"], dtype=np.int64)
            append_csv_row(
                out_csv,
                {
                    "method": method,
                    "ipc": ipc,
                    "syn_seed": syn_seed,
                    "arch": arch,
                    "eval_seed": eval_seed,
                    "epochs": epochs,
                    "test_acc": res["test_acc"],
                    "test_f1_macro": res["test_f1_macro"],
                    "train_time_sec": res["wall_time_sec"],
                    "peak_vram_allocated_mb": res["peak_vram_allocated_mb"],
                    "peak_vram_reserved_mb": res["peak_vram_reserved_mb"],
                    "dataset_disk_mb": disk_mb,
                },
            )
        if ran_any:
            save_json(
                cm_dir / f"cm_{method}_ipc{ipc}_s{syn_seed}_{arch}.json",
                {
                    "method": method,
                    "ipc": ipc,
                    "syn_seed": syn_seed,
                    "arch": arch,
                    "mean_acc": round(float(np.mean(accs)), 4),
                    "std_acc": round(float(np.std(accs)), 4),
                    "confusion_matrix_sum": cm_sum.tolist(),
                },
            )
            print(
                f"[EVAL] {method:8s} | IPC={ipc:4d} | syn_seed={syn_seed} | arch={arch:8s} | "
                f"Acc={np.mean(accs):.2f}% ± {np.std(accs):.2f}% (n_novas={len(accs)})",
                flush=True,
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Avaliação de conjuntos destilados, coresets ou CIFAR-10 completo.")
    p.add_argument("--method", choices=["dc", "random", "herding", "whole"], required=True)
    p.add_argument("--ipc", type=int, default=10, help="IPC (use 5000 para whole)")
    p.add_argument("--syn-seed", type=int, default=0)
    p.add_argument("--dataset-path", type=str, default=None, help="Caminho para .pt (omitido se method=whole)")
    p.add_argument("--archs", nargs="+", default=["convnet3"], choices=["convnet3", "resnet18", "vgg11"])
    p.add_argument("--eval-seeds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=300, help="300 para conjuntos pequenos; 100 recomendado para whole")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_cifar10(args.data_dir)
    res_dir = Path(args.results_dir)
    ds_path: Path | None = None
    if args.method != "whole":
        ds_path = Path(args.dataset_path) if args.dataset_path else res_dir / "datasets" / f"{args.method}_ipc{args.ipc}_seed{args.syn_seed}.pt"
        if not ds_path.exists():
            raise FileNotFoundError(f"Conjunto não encontrado: {ds_path}")
    evaluate_saved_dataset(
        bundle=bundle,
        dataset_path=ds_path,
        method=args.method,
        ipc=5000 if args.method == "whole" else args.ipc,
        syn_seed=args.syn_seed,
        archs=args.archs,
        eval_seeds=args.eval_seeds,
        epochs=args.epochs,
        lr=args.lr,
        out_csv=res_dir / "eval_results.csv",
        cm_dir=res_dir / "confusion_matrices",
    )


if __name__ == "__main__":
    main()
