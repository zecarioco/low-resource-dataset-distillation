"""Orquestrador resumível da Fase 3 (Blocos 1, 2 e 3) + Análise Estatística (Fase 4).

Características:
- Resume automaticamente: pula datasets já sintetizados e avaliações já presentes em `results/eval_results.csv`.
- Dois perfis validados na literatura (Zhao et al., ICLR 2021):
    * `full`: K=1000, batch_real=256 (padrão exato do artigo)
    * `fast`: K=500,  batch_real=128 (respaldado pela Fig. F6 e Apêndice A de Zhao et al.)
- Execute sempre com o notebook conectado na tomada (75 W na RTX 4050).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import torch

from src.analyze import main as run_analysis
from src.baselines import select_herding, select_random
from src.data import load_cifar10
from src.evaluate import evaluate_saved_dataset
from src.stress_mtt import record_expert_trajectories, run_mtt_vram_stress
from src.synthesize_dc import synthesize_dc
from src.utils import VRAMTimer, append_csv_row, get_device, get_disk_size_mb


def _count_existing_evals(eval_csv: Path, method: str, ipc: int, syn_seed: int, arch: str) -> int:
    if not eval_csv.exists() or eval_csv.stat().st_size == 0:
        return 0
    df = pd.read_csv(eval_csv)
    mask = (
        (df["method"] == method)
        & (df["ipc"] == ipc)
        & (df["syn_seed"] == syn_seed)
        & (df["arch"] == arch)
    )
    return int(mask.sum())


def _is_dc_complete(pt_path: Path, target_k: int) -> bool:
    if not pt_path.exists():
        return False
    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        return int(ckpt.get("K", -1)) == target_k
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Orquestrador resumível dos Blocos 1, 2 e 3 do TCC 2.")
    p.add_argument("--profile", choices=["full", "fast"], default="full")
    p.add_argument("--ipcs", nargs="+", type=int, default=[1, 10, 50, 100])
    p.add_argument("--syn-seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--eval-seeds", type=int, default=10)
    p.add_argument("--archs", nargs="+", default=["convnet3", "resnet18", "vgg11"])
    p.add_argument("--eval-epochs", type=int, default=300)
    p.add_argument("--whole-epochs", type=int, default=100)
    p.add_argument("--whole-seeds", type=int, default=3)
    p.add_argument("--skip-mtt", action="store_true")
    p.add_argument("--skip-whole", action="store_true")
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--skip-dc", action="store_true")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    res_dir = Path(args.results_dir)
    ds_dir = res_dir / "datasets"
    cm_dir = res_dir / "confusion_matrices"
    eval_csv = res_dir / "eval_results.csv"
    syn_csv = res_dir / "synthesis_log.csv"
    ds_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    outer_k = 1000 if args.profile == "full" else 500
    batch_real = 256 if args.profile == "full" else 128

    print(f"=== Orquestrador Fase 3 | perfil={args.profile} (K={outer_k}, batch_real={batch_real}) | GPU={device} ===")
    bundle = load_cifar10(args.data_dir)

    # 1) BLOCO 3: Teste de Estresse MTT em 6 GB VRAM
    if not args.skip_mtt and not (res_dir / "mtt_stress_log.csv").exists():
        print("\n>>> [BLOCO 3] Executando Teste de Estresse MTT (experts + unrolling em 6 GB)...")
        exp_path = record_expert_trajectories(
            bundle=bundle,
            device=device,
            num_experts=3,
            expert_epochs=50,
            results_dir=res_dir,
        )
        run_mtt_vram_stress(
            device=device,
            expert_path=exp_path,
            ipcs=args.ipcs,
            syn_steps_list=[10, 20, 30, 50],
            bench_iters=3,
            syn_batch_size=0,
            results_dir=res_dir,
        )
    else:
        print("\n>>> [BLOCO 3] MTT já concluído ou pulado (--skip-mtt).")

    # 2) REFERÊNCIA: Dataset Completo (Whole Dataset) nas 3 arquiteturas
    if not args.skip_whole:
        print("\n>>> [REFERÊNCIA] Avaliando Dataset Completo (50.000 imagens)...")
        for arch in args.archs:
            done = _count_existing_evals(eval_csv, "whole", 5000, 0, arch)
            if done >= args.whole_seeds:
                print(f"    [SKIP] whole | {arch} (já possui {done} execuções)")
                continue
            evaluate_saved_dataset(
                bundle=bundle,
                dataset_path=None,
                method="whole",
                ipc=5000,
                syn_seed=0,
                archs=[arch],
                eval_seeds=args.whole_seeds,
                epochs=args.whole_epochs,
                lr=0.01,
                out_csv=eval_csv,
                cm_dir=cm_dir,
            )

    # 3) BASELINES: Random & Herding (Blocos 1 e 2)
    if not args.skip_baselines:
        print("\n>>> [BLOCOS 1 & 2] Gerando e avaliando baselines (Random e Herding)...")
        for method in ("random", "herding"):
            for seed in args.syn_seeds:
                for ipc in args.ipcs:
                    pt_path = ds_dir / f"{method}_ipc{ipc}_seed{seed}.pt"
                    if not pt_path.exists():
                        with VRAMTimer(device) as timer:
                            if method == "random":
                                imgs, labs = select_random(bundle, ipc=ipc, seed=seed)
                            else:
                                imgs, labs = select_herding(bundle, ipc=ipc, seed=seed, device=device)
                        torch.save(
                            {"images": imgs.cpu(), "labels": labs.cpu(), "method": method, "ipc": ipc, "seed": seed},
                            pt_path,
                        )
                        assert timer.result is not None
                        append_csv_row(
                            syn_csv,
                            {
                                "method": method,
                                "ipc": ipc,
                                "seed": seed,
                                "K": 0,
                                "T": 0,
                                "inner_steps": 0,
                                "wall_time_sec": timer.result.wall_time_sec,
                                "peak_vram_allocated_mb": timer.result.peak_vram_allocated_mb,
                                "peak_vram_reserved_mb": timer.result.peak_vram_reserved_mb,
                                "disk_mb": get_disk_size_mb(pt_path),
                            },
                        )

                    for arch in args.archs:
                        done = _count_existing_evals(eval_csv, method, ipc, seed, arch)
                        if done >= args.eval_seeds:
                            print(f"    [SKIP] {method:7s} | IPC={ipc:3d} | seed={seed} | {arch}")
                            continue
                        evaluate_saved_dataset(
                            bundle=bundle,
                            dataset_path=pt_path,
                            method=method,
                            ipc=ipc,
                            syn_seed=seed,
                            archs=[arch],
                            eval_seeds=args.eval_seeds,
                            epochs=args.eval_epochs,
                            lr=0.01,
                            out_csv=eval_csv,
                            cm_dir=cm_dir,
                        )

    # 4) MÉTODO PRINCIPAL: DC (Gradient Matching) — Blocos 1 e 2
    if not args.skip_dc:
        print("\n>>> [BLOCOS 1 & 2] Sintetizando e avaliando DC (Gradient Matching)...")
        for ipc in args.ipcs:
            for seed in args.syn_seeds:
                pt_path = ds_dir / f"dc_ipc{ipc}_seed{seed}.pt"
                if not _is_dc_complete(pt_path, target_k=outer_k):
                    synthesize_dc(
                        bundle=bundle,
                        ipc=ipc,
                        seed=seed,
                        device=device,
                        arch="convnet3",
                        outer_k=outer_k,
                        batch_real=batch_real,
                        results_dir=res_dir,
                    )
                else:
                    print(f"    [SKIP SYNTH] dc | IPC={ipc:3d} | seed={seed} (já completo com K={outer_k})")

                for arch in args.archs:
                    done = _count_existing_evals(eval_csv, "dc", ipc, seed, arch)
                    if done >= args.eval_seeds:
                        print(f"    [SKIP EVAL ] dc | IPC={ipc:3d} | seed={seed} | {arch}")
                        continue
                    evaluate_saved_dataset(
                        bundle=bundle,
                        dataset_path=pt_path,
                        method="dc",
                        ipc=ipc,
                        syn_seed=seed,
                        archs=[arch],
                        eval_seeds=args.eval_seeds,
                        epochs=args.eval_epochs,
                        lr=0.01,
                        out_csv=eval_csv,
                        cm_dir=cm_dir,
                    )

    print("\n=== Executando Análise Estatística e Geração de Figuras (Fase 4) ===")
    import sys
    sys.argv = ["analyze.py", "--results-dir", str(res_dir)]
    run_analysis()
    print("\n=== FASE 3 + FASE 4 CONCLUÍDAS ===")


if __name__ == "__main__":
    main()
