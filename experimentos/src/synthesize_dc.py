"""Algoritmo 1: Dataset Condensation with Gradient Matching (Zhao, Mopuri & Bilen, ICLR 2021)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.control import StopRequested, stop_requested
from src.data import CIFAR10Bundle, load_cifar10
from src.losses import gradient_matching_loss
from src.models import get_network
from src.utils import (
    VRAMTimer,
    append_csv_row,
    get_device,
    get_disk_size_mb,
    save_distilled_grid,
    seed_everything,
)


def default_dc_loops(ipc: int) -> tuple[int, int]:
    """Retorna (T, inner_steps) conforme Apêndice A de Zhao et al. (ICLR 2021)."""
    if ipc == 1:
        return 1, 1
    if ipc == 10:
        return 10, 50
    if ipc == 50:
        return 50, 10
    if ipc == 100:
        return 100, 5
    t_steps = max(1, ipc)
    inner = max(1, 500 // t_steps)
    return t_steps, inner


def synthesize_dc(
    bundle: CIFAR10Bundle,
    ipc: int,
    seed: int,
    device: torch.device,
    arch: str = "convnet3",
    outer_k: int = 1000,
    t_steps: int | None = None,
    inner_steps: int | None = None,
    lr_img: float = 0.1,
    lr_net: float = 0.01,
    batch_real: int = 256,
    init_mode: str = "noise",
    results_dir: Path = Path("results"),
) -> Path:
    """Executa a síntese DC e salva o conjunto destilado (.pt), grade visual e métricas."""
    seed_everything(seed)
    t_default, inner_default = default_dc_loops(ipc)
    T = t_default if t_steps is None else t_steps
    varsigma_theta = inner_default if inner_steps is None else inner_steps

    num_classes = bundle.num_classes
    rng = np.random.default_rng(seed)

    # Inicialização das imagens sintéticas
    if init_mode == "real":
        init_imgs = []
        for c in range(num_classes):
            idx = rng.choice(bundle.indices_by_class[c], size=ipc, replace=False)
            init_imgs.append(bundle.images_train[idx].clone())
        image_syn = torch.cat(init_imgs, dim=0).to(device).detach().requires_grad_(True)
    else:
        image_syn = torch.randn(
            (num_classes * ipc, 3, 32, 32),
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )

    label_syn = torch.arange(num_classes, dtype=torch.long, device=device).repeat_interleave(ipc)
    optimizer_img = torch.optim.SGD([image_syn], lr=lr_img, momentum=0.5)
    criterion = nn.CrossEntropyLoss()

    # Pré-indexação das imagens reais por classe na CPU (transfere só o mini-batch para poupar VRAM)
    real_by_class = [bundle.images_train[bundle.indices_by_class[c]] for c in range(num_classes)]

    out_datasets = results_dir / "datasets"
    out_grids = results_dir / "grids"
    out_datasets.mkdir(parents=True, exist_ok=True)
    out_grids.mkdir(parents=True, exist_ok=True)
    save_path = out_datasets / f"dc_ipc{ipc}_seed{seed}.pt"
    resume_path = out_datasets / f"dc_ipc{ipc}_seed{seed}.resume.pt"

    start_k = 0
    prev_elapsed_sec = 0.0
    prev_peak_alloc_mb = 0.0
    prev_peak_res_mb = 0.0
    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if int(ckpt.get("K_target", -1)) == outer_k and int(ckpt.get("iter", 0)) < outer_k:
            with torch.no_grad():
                image_syn.copy_(ckpt["images"].to(device))
            optimizer_img.load_state_dict(ckpt["optimizer_state"])
            start_k = int(ckpt["iter"])
            prev_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
            prev_peak_alloc_mb = float(ckpt.get("peak_vram_allocated_mb", 0.0))
            prev_peak_res_mb = float(ckpt.get("peak_vram_reserved_mb", 0.0))
            print(
                f"[DC RESUME] IPC={ipc:3d} | seed={seed} | retomando de k={start_k}/{outer_k} "
                f"(tempo acumulado={prev_elapsed_sec / 60:.2f} min)",
                flush=True,
            )

    ckpt_every = 10 if ipc >= 50 else (25 if ipc >= 10 else 50)
    session_t0 = time.perf_counter()

    def _save_resume(k_done: int) -> None:
        """Checkpoint resumível atômico (imagens, otimizador, tempo e pico de VRAM acumulados)."""
        cur_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        cur_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        tmp_resume = resume_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "images": image_syn.detach().cpu(),
                "optimizer_state": optimizer_img.state_dict(),
                "method": "dc",
                "ipc": ipc,
                "seed": seed,
                "iter": k_done,
                "K_target": outer_k,
                "elapsed_sec": prev_elapsed_sec + (time.perf_counter() - session_t0),
                "peak_vram_allocated_mb": max(prev_peak_alloc_mb, cur_alloc),
                "peak_vram_reserved_mb": max(prev_peak_res_mb, cur_res),
            },
            tmp_resume,
        )
        tmp_resume.replace(resume_path)
    with VRAMTimer(device) as timer:
        pbar = tqdm(range(start_k, outer_k), initial=start_k, total=outer_k, desc=f"DC IPC={ipc} seed={seed}", ncols=100)
        for k in pbar:
            net = get_network(arch, num_classes=num_classes, norm="instance").to(device)
            net.train()
            net_params = list(net.parameters())
            optimizer_net = torch.optim.SGD(net.parameters(), lr=lr_net, momentum=0.9, weight_decay=5e-4)

            loss_avg = 0.0
            for t in range(T):
                loss_step = torch.tensor(0.0, device=device)

                # Atualização separada por classe (Algoritmo 1, linhas 5-8)
                for c in range(num_classes):
                    cls_pool = real_by_class[c]
                    perm = torch.randint(0, len(cls_pool), (batch_real,))
                    img_real = cls_pool[perm].to(device, non_blocking=True)
                    lab_real = torch.full((batch_real,), c, dtype=torch.long, device=device)

                    img_syn_c = image_syn[c * ipc : (c + 1) * ipc]
                    lab_syn_c = label_syn[c * ipc : (c + 1) * ipc]

                    out_real = net(img_real)
                    loss_real = criterion(out_real, lab_real)
                    gw_real = torch.autograd.grad(loss_real, net_params)
                    gw_real = tuple(g.detach() for g in gw_real)

                    out_syn = net(img_syn_c)
                    loss_syn = criterion(out_syn, lab_syn_c)
                    gw_syn = torch.autograd.grad(loss_syn, net_params, create_graph=True)

                    loss_step = loss_step + gradient_matching_loss(gw_real, gw_syn)

                optimizer_img.zero_grad(set_to_none=True)
                loss_step.backward()
                optimizer_img.step()
                loss_avg += float(loss_step.item())

                # Quando T == 1 (IPC 1), não é necessário atualizar theta (Apêndice A de Zhao et al.)
                if t == T - 1:
                    break

                # Atualiza theta sobre todo o conjunto sintético S por varsigma_theta passos (slicing direto na GPU)
                img_syn_detached = image_syn.detach()
                n_syn = img_syn_detached.size(0)
                syn_bs = min(256, n_syn)
                steps_done = 0
                while steps_done < varsigma_theta:
                    perm_syn = torch.randperm(n_syn, device=device)
                    for start in range(0, n_syn, syn_bs):
                        idx_b = perm_syn[start : start + syn_bs]
                        optimizer_net.zero_grad(set_to_none=True)
                        l_upd = criterion(net(img_syn_detached[idx_b]), label_syn[idx_b])
                        l_upd.backward()
                        optimizer_net.step()
                        steps_done += 1
                        if steps_done >= varsigma_theta:
                            break

            loss_avg /= float(T * num_classes)
            if (k + 1) % 50 == 0 or k == start_k:
                pbar.set_postfix(loss=f"{loss_avg:.4f}")
                elapsed_min = (prev_elapsed_sec + (time.perf_counter() - session_t0)) / 60.0
                print(
                    f"    [DC] IPC={ipc:3d} seed={seed} | k={k + 1:4d}/{outer_k} | loss={loss_avg:.4f} | t={elapsed_min:.2f} min",
                    flush=True,
                )

            # Checkpoint resumível atômico (a cada 10 iterações para IPC>=50, 25 para IPC=10, 50 para IPC=1)
            if (k + 1) % ckpt_every == 0 and (k + 1) < outer_k:
                _save_resume(k + 1)

            # Pausa graciosa: salva o estado exato ao fim da iteração e encerra
            if stop_requested() and (k + 1) < outer_k:
                if (k + 1) % ckpt_every != 0:
                    _save_resume(k + 1)
                pbar.close()
                print(f"[DC PAUSA] IPC={ipc:3d} | seed={seed} | checkpoint salvo em k={k + 1}/{outer_k}", flush=True)
                raise StopRequested(f"DC IPC={ipc} seed={seed} k={k + 1}/{outer_k}")

    # Salva artefatos finais
    final_imgs = image_syn.detach().cpu()
    final_labs = label_syn.detach().cpu()
    torch.save(
        {
            "images": final_imgs,
            "labels": final_labs,
            "method": "dc",
            "ipc": ipc,
            "seed": seed,
            "K": outer_k,
            "T": T,
            "inner_steps": varsigma_theta,
            "init_mode": init_mode,
        },
        save_path,
    )
    if resume_path.exists():
        resume_path.unlink()

    # Grade visual (até 10 imagens por classe para visualização clara)
    vis_per_cls = min(ipc, 10)
    vis_imgs = torch.cat([final_imgs[c * ipc : c * ipc + vis_per_cls] for c in range(num_classes)], dim=0)
    # Reordena para colunas = classes, linhas = exemplos (como Figs. 2 e F7 de Zhao et al.)
    vis_imgs = vis_imgs.view(num_classes, vis_per_cls, 3, 32, 32).transpose(0, 1).reshape(-1, 3, 32, 32)
    save_distilled_grid(vis_imgs, bundle.mean, bundle.std, out_grids / f"dc_ipc{ipc}_seed{seed}.png", nrow=num_classes)

    assert timer.result is not None
    total_wall_sec = prev_elapsed_sec + timer.result.wall_time_sec
    total_peak_alloc = max(prev_peak_alloc_mb, timer.result.peak_vram_allocated_mb)
    total_peak_res = max(prev_peak_res_mb, timer.result.peak_vram_reserved_mb)
    disk_mb = get_disk_size_mb(save_path)
    append_csv_row(
        results_dir / "synthesis_log.csv",
        {
            "method": "dc",
            "ipc": ipc,
            "seed": seed,
            "K": outer_k,
            "T": T,
            "inner_steps": varsigma_theta,
            "wall_time_sec": total_wall_sec,
            "peak_vram_allocated_mb": total_peak_alloc,
            "peak_vram_reserved_mb": total_peak_res,
            "disk_mb": disk_mb,
        },
    )
    print(
        f"[DC DONE] IPC={ipc:3d} | seed={seed} | K={outer_k} T={T} inner={varsigma_theta} | "
        f"tempo={total_wall_sec / 60:.2f} min | "
        f"VRAM={total_peak_alloc:.1f} MB (res={total_peak_res:.1f} MB) | "
        f"disco={disk_mb:.3f} MB",
        flush=True,
    )
    return save_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Síntese via Dataset Condensation with Gradient Matching (DC).")
    p.add_argument("--ipc", type=int, required=True, help="Imagens sintéticas por classe (1, 10, 50, 100)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", type=str, default="convnet3")
    p.add_argument("--K", type=int, default=1000, help="Iterações externas K (padrão Zhao et al.: 1000)")
    p.add_argument("--T", type=int, default=None, help="Iterações internas T (None = automático por IPC)")
    p.add_argument("--inner-steps", type=int, default=None, help="Passos de atualização de theta (None = automático)")
    p.add_argument("--lr-img", type=float, default=0.1)
    p.add_argument("--lr-net", type=float, default=0.01)
    p.add_argument("--batch-real", type=int, default=256)
    p.add_argument("--init", choices=["noise", "real"], default="noise")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    bundle = load_cifar10(args.data_dir)
    synthesize_dc(
        bundle=bundle,
        ipc=args.ipc,
        seed=args.seed,
        device=device,
        arch=args.arch,
        outer_k=args.K,
        t_steps=args.T,
        inner_steps=args.inner_steps,
        lr_img=args.lr_img,
        lr_net=args.lr_net,
        batch_real=args.batch_real,
        init_mode=args.init,
        results_dir=Path(args.results_dir),
    )


if __name__ == "__main__":
    main()
