"""Bloco 3: Teste de Estresse de Baixo Recurso — MTT (Cazenavette et al., CVPR 2022) vs. DC em 6 GB VRAM.

Mede empiricamente na GPU local:
1. Custo offline de gerar trajetórias especialistas (tempo/expert, MB/expert em disco e projeção para 200 experts).
2. Pico de VRAM, tempo por passo e ocorrência de CUDA Out-of-Memory (OOM) durante o desenrolamento
   de N atualizações diferenciáveis do estudante (Eq. 2 de Cazenavette et al., 2022) em IPC 1, 10, 50 e 100.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
import torch.nn as nn
from torch.func import functional_call

from src.data import CIFAR10Bundle, load_cifar10, make_tensor_loader
from src.models import get_network
from src.utils import VRAMTimer, append_csv_row, get_device, get_disk_size_mb, seed_everything


def record_expert_trajectories(
    bundle: CIFAR10Bundle,
    device: torch.device,
    num_experts: int = 3,
    expert_epochs: int = 50,
    lr: float = 0.01,
    results_dir: Path = Path("results"),
) -> Path:
    """Treina trajetórias especialistas na ConvNet-3 e mede tempo e armazenamento em disco."""
    exp_dir = results_dir / "mtt_experts"
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_csv = results_dir / "mtt_experts_log.csv"

    loader = make_tensor_loader(bundle.images_train, bundle.labels_train, batch_size=256, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    last_path = exp_dir / "expert_0.pt"
    for exp_idx in range(num_experts):
        seed_everything(500 + exp_idx)
        net = get_network("convnet3", num_classes=10, norm="instance").to(device)
        opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

        snapshots: list[list[torch.Tensor]] = []
        with VRAMTimer(device) as timer:
            snapshots.append([p.detach().cpu().clone() for p in net.parameters()])
            net.train()
            for ep in range(expert_epochs):
                if ep == expert_epochs // 2:
                    for pg in opt.param_groups:
                        pg["lr"] *= 0.1
                for xb, yb in loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    loss = criterion(net(xb), yb)
                    loss.backward()
                    opt.step()
                snapshots.append([p.detach().cpu().clone() for p in net.parameters()])

        out_path = exp_dir / f"expert_{exp_idx}.pt"
        torch.save(snapshots, out_path)
        last_path = out_path
        disk_mb = get_disk_size_mb(out_path)
        assert timer.result is not None
        proj_200_hours = (timer.result.wall_time_sec * 200.0) / 3600.0
        proj_200_gb = (disk_mb * 200.0) / 1024.0

        append_csv_row(
            log_csv,
            {
                "expert_idx": exp_idx,
                "epochs": expert_epochs,
                "wall_time_sec": timer.result.wall_time_sec,
                "peak_vram_allocated_mb": timer.result.peak_vram_allocated_mb,
                "peak_vram_reserved_mb": timer.result.peak_vram_reserved_mb,
                "disk_mb_per_expert": disk_mb,
                "projected_200_experts_hours": round(proj_200_hours, 2),
                "projected_200_experts_gb": round(proj_200_gb, 2),
            },
        )
        print(
            f"[MTT EXPERT {exp_idx}] {expert_epochs} épocas em {timer.result.wall_time_sec:.1f}s | "
            f"disco={disk_mb:.1f} MB | projeção 200 experts: {proj_200_hours:.2f} h / {proj_200_gb:.2f} GB"
        )
    return last_path


def _run_single_mtt_probe(
    device: torch.device,
    start_params: list[torch.Tensor],
    target_params: list[torch.Tensor],
    ipc: int,
    n_steps: int,
    bench_iters: int,
    syn_batch_size: int,
) -> tuple[str, float, float, float, str]:
    """Executa uma combinação isolada (ipc, N) para garantir liberação total de tensores após OOM."""
    criterion = nn.CrossEntropyLoss()
    seed_everything(42)
    net = get_network("convnet3", num_classes=10, norm="instance").to(device)
    param_names = [name for name, _ in net.named_parameters()]

    image_syn = torch.randn((10 * ipc, 3, 32, 32), device=device, requires_grad=True)
    label_syn = torch.arange(10, dtype=torch.long, device=device).repeat_interleave(ipc)
    syn_lr = torch.tensor(0.01, device=device, requires_grad=True)
    opt_syn = torch.optim.SGD([image_syn, syn_lr], lr=100.0, momentum=0.5)

    start_gpu = [p.to(device) for p in start_params]
    target_gpu = [p.to(device) for p in target_params]

    with VRAMTimer(device) as timer:
        for _ in range(bench_iters):
            student_params = [p.clone().detach().requires_grad_(True) for p in start_gpu]
            for _step in range(n_steps):
                if syn_batch_size > 0 and syn_batch_size < len(image_syn):
                    idx = torch.randperm(len(image_syn), device=device)[:syn_batch_size]
                    xb, yb = image_syn[idx], label_syn[idx]
                else:
                    xb, yb = image_syn, label_syn

                params_dict = dict(zip(param_names, student_params))
                out = functional_call(net, params_dict, (xb,))
                loss_cls = criterion(out, yb)
                grads = torch.autograd.grad(loss_cls, student_params, create_graph=True)
                student_params = [p - syn_lr * g for p, g in zip(student_params, grads)]

            num = sum(((sp - tp) ** 2).sum() for sp, tp in zip(student_params, target_gpu))
            den = sum(((ip - tp) ** 2).sum() for ip, tp in zip(start_gpu, target_gpu)) + 1e-8
            loss_mtt = num / den

            opt_syn.zero_grad(set_to_none=True)
            loss_mtt.backward()
            opt_syn.step()

    assert timer.result is not None
    return (
        "OK",
        timer.result.wall_time_sec,
        timer.result.peak_vram_allocated_mb,
        timer.result.peak_vram_reserved_mb,
        "",
    )


def run_mtt_vram_stress(
    device: torch.device,
    expert_path: Path,
    ipcs: list[int],
    syn_steps_list: list[int],
    bench_iters: int = 5,
    syn_batch_size: int = 0,
    results_dir: Path = Path("results"),
) -> None:
    """Mede pico de VRAM, tempo/iteração e ocorrência de OOM no desenrolamento de N passos do MTT."""
    snapshots: list[list[torch.Tensor]] = torch.load(expert_path, map_location="cpu", weights_only=True)
    start_params = snapshots[0]
    target_params = snapshots[min(2, len(snapshots) - 1)]

    log_csv = results_dir / "mtt_stress_log.csv"
    expert_disk_mb = get_disk_size_mb(expert_path)

    if device.type == "cuda":
        torch.cuda.init()

    for ipc in ipcs:
        for n_steps in syn_steps_list:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            try:
                status, wall_time_sec, alloc_mb, res_mb, err_msg = _run_single_mtt_probe(
                    device=device,
                    start_params=start_params,
                    target_params=target_params,
                    ipc=ipc,
                    n_steps=n_steps,
                    bench_iters=bench_iters,
                    syn_batch_size=syn_batch_size,
                )
            except torch.cuda.OutOfMemoryError as exc:
                status = "OOM"
                wall_time_sec = 0.0
                err_msg = str(exc).splitlines()[0][:180]
                if device.type == "cuda":
                    alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
                    res_mb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
                else:
                    alloc_mb, res_mb = 0.0, 0.0
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            append_csv_row(
                log_csv,
                {
                    "method": "mtt",
                    "ipc": ipc,
                    "syn_steps_N": n_steps,
                    "syn_batch_size": syn_batch_size if syn_batch_size > 0 else 10 * ipc,
                    "bench_iters": bench_iters,
                    "status": status,
                    "time_per_iter_sec": round(wall_time_sec / bench_iters, 4) if status == "OK" else -1.0,
                    "peak_vram_allocated_mb": alloc_mb,
                    "peak_vram_reserved_mb": res_mb,
                    "single_expert_disk_mb": expert_disk_mb,
                    "error": err_msg,
                },
            )
            print(
                f"[MTT STRESS] IPC={ipc:3d} | N={n_steps:2d} | batch={syn_batch_size or 10*ipc:4d} | "
                f"status={status:3s} | VRAM alloc={alloc_mb:.1f} MB (res={res_mb:.1f} MB) | "
                f"t/iter={wall_time_sec / bench_iters if status == 'OK' else -1:.3f}s"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bloco 3: Teste de Estresse MTT em 6 GB VRAM.")
    p.add_argument("--mode", choices=["experts", "distill", "all"], default="all")
    p.add_argument("--num-experts", type=int, default=3)
    p.add_argument("--expert-epochs", type=int, default=50)
    p.add_argument("--ipcs", nargs="+", type=int, default=[1, 10, 50, 100])
    p.add_argument("--syn-steps", nargs="+", type=int, default=[10, 20, 30, 50])
    p.add_argument("--syn-batch-size", type=int, default=0, help="0 = batch completo (10*IPC); >0 = mini-batch MTT")
    p.add_argument("--bench-iters", type=int, default=5)
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    res_dir = Path(args.results_dir)
    expert_path = res_dir / "mtt_experts" / "expert_0.pt"

    if args.mode in ("experts", "all"):
        bundle = load_cifar10(args.data_dir)
        expert_path = record_expert_trajectories(
            bundle=bundle,
            device=device,
            num_experts=args.num_experts,
            expert_epochs=args.expert_epochs,
            results_dir=res_dir,
        )

    if args.mode in ("distill", "all"):
        if not expert_path.exists():
            raise FileNotFoundError(f"Trajetória especialista não encontrada em {expert_path}. Rode --mode experts antes.")
        run_mtt_vram_stress(
            device=device,
            expert_path=expert_path,
            ipcs=args.ipcs,
            syn_steps_list=args.syn_steps,
            bench_iters=args.bench_iters,
            syn_batch_size=args.syn_batch_size,
            results_dir=res_dir,
        )


if __name__ == "__main__":
    main()
