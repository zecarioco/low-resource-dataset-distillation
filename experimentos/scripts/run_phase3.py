"""Orquestrador resumível da Fase 3 (Blocos 1, 2 e 3) + Análise Estatística (Fase 4).

Características:
- Resume automaticamente: pula datasets já sintetizados e avaliações já presentes em `results/eval_results.csv`.
- Pausa graciosa via SIGTERM/SIGINT: termina a iteração/seed atual, grava checkpoint atômico e sai com código 75.
- Commit + push automático por marco concluído (--auto-push) em Conventional Commits PT-BR.
- Dois perfis validados na literatura (Zhao et al., ICLR 2021):
    * `full`: K=1000, batch_real=256 (padrão exato do artigo)
    * `fast`: K=500,  batch_real=128 (respaldado pela Fig. F6 e Apêndice A de Zhao et al.)
- Execute sempre com o notebook conectado na tomada (60–75 W na RTX 4050).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import torch

from src.analyze import main as run_analysis
from src.baselines import select_herding, select_random
from src.control import EXIT_PAUSED, StopRequested, check_stop, install_handlers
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


def _git_milestone_push(message: str, enabled: bool) -> None:
    """Faz git add/commit/push dos resultados em Conventional Commits PT-BR sem derrubar o treino."""
    if not enabled:
        return
    if not (REPO_DIR / ".git").exists():
        print(f"[GIT WARN] Repositório Git não encontrado em {REPO_DIR}; pulando push.", flush=True)
        return
    try:
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "add", "experimentos/results/"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        diff = subprocess.run(["git", "-C", str(REPO_DIR), "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            print(f"[GIT] Nenhuma alteração nova para commitar ({message}).", flush=True)
            return
        subprocess.run(
            ["git", "-C", str(REPO_DIR), "commit", "-m", message],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        push = subprocess.run(
            ["git", "-C", str(REPO_DIR), "push"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if push.returncode == 0:
            print(f"[GIT PUSH OK] {message}", flush=True)
        else:
            print(f"[GIT WARN] Commit local criado, mas push falhou: {push.stderr.strip()}", flush=True)
    except Exception as exc:
        print(f"[GIT WARN] Falha ao commitar/enviar marco ({message}): {exc}", flush=True)


def _run_phase4(res_dir: Path) -> None:
    print("\n=== Executando Análise Estatística e Geração de Figuras (Fase 4) ===", flush=True)
    old_argv = sys.argv[:]
    try:
        sys.argv = ["analyze.py", "--results-dir", str(res_dir)]
        run_analysis()
    finally:
        sys.argv = old_argv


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
    p.add_argument("--auto-push", action="store_true", help="Faz commit + push automático ao concluir cada marco")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--results-dir", type=str, default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    install_handlers()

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

    print(
        f"=== Orquestrador Fase 3 | perfil={args.profile} (K={outer_k}, batch_real={batch_real}) | "
        f"GPU={device} | auto_push={args.auto_push} ===",
        flush=True,
    )
    bundle = load_cifar10(args.data_dir)

    try:
        # 1) BLOCO 3: Teste de Estresse MTT em 6 GB VRAM
        if not args.skip_mtt and not (res_dir / "mtt_stress_log.csv").exists():
            check_stop("antes do Bloco 3 (MTT)")
            print("\n>>> [BLOCO 3] Executando Teste de Estresse MTT (experts + unrolling em 6 GB)...", flush=True)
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
            _git_milestone_push("feat(experimentos): conclui teste de estresse MTT em 6 GB", args.auto_push)
        else:
            print("\n>>> [BLOCO 3] MTT já concluído ou pulado (--skip-mtt).", flush=True)

        # 2) REFERÊNCIA: Dataset Completo (Whole Dataset) nas 3 arquiteturas
        if not args.skip_whole:
            print("\n>>> [REFERÊNCIA] Avaliando Dataset Completo (50.000 imagens)...", flush=True)
            whole_ran = False
            for arch in args.archs:
                check_stop(f"whole {arch}")
                done = _count_existing_evals(eval_csv, "whole", 5000, 0, arch)
                if done >= args.whole_seeds:
                    print(f"    [SKIP] whole | {arch} (já possui {done} execuções)", flush=True)
                    continue
                whole_ran = True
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
            if whole_ran:
                _git_milestone_push("feat(experimentos): conclui avaliação do dataset completo", args.auto_push)

        # 3) BASELINES: Random & Herding (Blocos 1 e 2) — agrupados por IPC para marcos limpos
        if not args.skip_baselines:
            print("\n>>> [BLOCOS 1 & 2] Gerando e avaliando baselines (Random e Herding)...", flush=True)
            for ipc in args.ipcs:
                ipc_base_ran = False
                for method in ("random", "herding"):
                    for seed in args.syn_seeds:
                        check_stop(f"baseline {method} IPC={ipc} seed={seed}")
                        pt_path = ds_dir / f"{method}_ipc{ipc}_seed{seed}.pt"
                        if not pt_path.exists():
                            ipc_base_ran = True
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
                            check_stop(f"baseline eval {method} IPC={ipc} seed={seed} {arch}")
                            done = _count_existing_evals(eval_csv, method, ipc, seed, arch)
                            if done >= args.eval_seeds:
                                print(f"    [SKIP] {method:7s} | IPC={ipc:3d} | seed={seed} | {arch}", flush=True)
                                continue
                            ipc_base_ran = True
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
                if ipc_base_ran:
                    _git_milestone_push(
                        f"feat(experimentos): conclui baselines Random e Herding de IPC={ipc}",
                        args.auto_push,
                    )

        # 4) MÉTODO PRINCIPAL: DC (Gradient Matching) — Blocos 1 e 2
        if not args.skip_dc:
            print("\n>>> [BLOCOS 1 & 2] Sintetizando e avaliando DC (Gradient Matching)...", flush=True)
            for ipc in args.ipcs:
                ipc_dc_ran = False
                for seed in args.syn_seeds:
                    check_stop(f"DC IPC={ipc} seed={seed}")
                    seed_ran = False
                    pt_path = ds_dir / f"dc_ipc{ipc}_seed{seed}.pt"
                    if not _is_dc_complete(pt_path, target_k=outer_k):
                        seed_ran = True
                        ipc_dc_ran = True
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
                        print(f"    [SKIP SYNTH] dc | IPC={ipc:3d} | seed={seed} (já completo com K={outer_k})", flush=True)

                    for arch in args.archs:
                        check_stop(f"DC eval IPC={ipc} seed={seed} {arch}")
                        done = _count_existing_evals(eval_csv, "dc", ipc, seed, arch)
                        if done >= args.eval_seeds:
                            print(f"    [SKIP EVAL ] dc | IPC={ipc:3d} | seed={seed} | {arch}", flush=True)
                            continue
                        seed_ran = True
                        ipc_dc_ran = True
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

                    if seed_ran:
                        # Se esta for a última seed do IPC, já roda análise + gráficos antes do commit
                        all_seeds_done = all(
                            _is_dc_complete(ds_dir / f"dc_ipc{ipc}_seed{s}.pt", outer_k)
                            and all(_count_existing_evals(eval_csv, "dc", ipc, s, a) >= args.eval_seeds for a in args.archs)
                            for s in args.syn_seeds
                        )
                        if all_seeds_done:
                            _run_phase4(res_dir)
                            _git_milestone_push(
                                f"feat(experimentos): conclui síntese, avaliação e análise estatística de IPC={ipc}",
                                args.auto_push,
                            )
                        else:
                            _git_milestone_push(
                                f"feat(experimentos): adiciona resultados de DC IPC={ipc} (seed {seed})",
                                args.auto_push,
                            )

                if ipc_dc_ran and not args.auto_push:
                    _run_phase4(res_dir)

        _run_phase4(res_dir)
        _git_milestone_push("feat(experimentos): conclui Fase 3 e análise estatística final (Fase 4)", args.auto_push)
        print("\n=== FASE 3 + FASE 4 CONCLUÍDAS ===", flush=True)

    except StopRequested as exc:
        print(f"\n=== PAUSA GRACIOSA CONCLUÍDA ({exc}) ===", flush=True)
        sys.exit(EXIT_PAUSED)


if __name__ == "__main__":
    main()
