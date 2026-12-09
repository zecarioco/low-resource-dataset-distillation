"""Fase 4: Análise estatística não paramétrica (Wilcoxon / Mann-Whitney U + Cliff's Delta) e geração de gráficos 300 DPI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, wilcoxon

from src.data import CIFAR10_CLASSES


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Calcula o tamanho de efeito não paramétrico Delta de Cliff entre amostras x e y."""
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return float((gt - lt) / (len(x) * len(y)))


def interpret_cliffs_delta(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligível"
    if ad < 0.33:
        return "pequeno"
    if ad < 0.474:
        return "médio"
    return "grande"


def run_statistical_tests(eval_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Compara DC vs. Random e DC vs. Herding em cada (arch, ipc) usando Wilcoxon e Mann-Whitney U."""
    rows: list[dict] = []
    ipcs = sorted(x for x in eval_df["ipc"].unique() if x < 5000)
    for arch in sorted(eval_df["arch"].unique()):
        for ipc in ipcs:
            sub = eval_df[(eval_df["arch"] == arch) & (eval_df["ipc"] == ipc)]
            dc_vals = sub[sub["method"] == "dc"]["test_acc"].to_numpy()
            if len(dc_vals) == 0:
                continue
            for baseline in ("random", "herding"):
                base_vals = sub[sub["method"] == baseline]["test_acc"].to_numpy()
                if len(base_vals) == 0:
                    continue
                u_stat, p_mwu = mannwhitneyu(dc_vals, base_vals, alternative="two-sided")
                p_wilcox = np.nan
                if len(dc_vals) == len(base_vals):
                    try:
                        _, p_wilcox = wilcoxon(dc_vals, base_vals)
                    except ValueError:
                        p_wilcox = np.nan
                cd = cliffs_delta(dc_vals, base_vals)
                rows.append(
                    {
                        "arch": arch,
                        "ipc": ipc,
                        "comparison": f"DC vs {baseline}",
                        "n_dc": len(dc_vals),
                        "n_base": len(base_vals),
                        "dc_mean": round(float(np.mean(dc_vals)), 3),
                        "dc_std": round(float(np.std(dc_vals)), 3),
                        "dc_median": round(float(np.median(dc_vals)), 3),
                        "base_mean": round(float(np.mean(base_vals)), 3),
                        "base_std": round(float(np.std(base_vals)), 3),
                        "base_median": round(float(np.median(base_vals)), 3),
                        "diff_mean": round(float(np.mean(dc_vals) - np.mean(base_vals)), 3),
                        "p_mannwhitney": float(p_mwu),
                        "p_wilcoxon": float(p_wilcox) if not np.isnan(p_wilcox) else None,
                        "sig_005": bool(p_mwu < 0.05),
                        "sig_001": bool(p_mwu < 0.01),
                        "cliffs_delta": round(cd, 4),
                        "effect_size": interpret_cliffs_delta(cd),
                    }
                )
    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def plot_accuracy_vs_ipc(eval_df: pd.DataFrame, fig_dir: Path, arch: str = "convnet3") -> None:
    """Gráfico de linha (média ± desvio padrão) de Acurácia Top-1 vs IPC + linha Whole Dataset."""
    sub = eval_df[eval_df["arch"] == arch]
    if sub.empty:
        return

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    palette = {"dc": "#1f77b4", "herding": "#2ca02c", "random": "#ff7f0e"}
    labels_map = {"dc": "DC (Gradient Matching)", "herding": "Herding (Coreset)", "random": "Seleção Aleatória"}

    for method in ("dc", "herding", "random"):
        msub = sub[(sub["method"] == method) & (sub["ipc"] < 5000)]
        if msub.empty:
            continue
        stats = msub.groupby("ipc")["test_acc"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            stats["ipc"],
            stats["mean"],
            yerr=stats["std"],
            marker="o",
            linewidth=2.0,
            capsize=4,
            label=labels_map[method],
            color=palette[method],
        )

    whole = sub[sub["method"] == "whole"]["test_acc"]
    if not whole.empty:
        ax.axhline(whole.mean(), linestyle="--", color="#444444", linewidth=1.6, label=f"Dataset Completo ({whole.mean():.1f}%)")

    ax.set_xscale("log")
    ax.set_xticks([1, 10, 50, 100])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Imagens por Classe (IPC)")
    ax.set_ylabel("Acurácia Top-1 no Teste Real (%)")
    ax.set_title(f"Trade-off Compressão vs. Acurácia no CIFAR-10 ({arch})")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"acc_vs_ipc_{arch}.pdf", dpi=300)
    fig.savefig(fig_dir / f"acc_vs_ipc_{arch}.png", dpi=300)
    plt.close(fig)


def plot_boxplots(eval_df: pd.DataFrame, fig_dir: Path, arch: str = "convnet3") -> None:
    """Boxplot da distribuição de acurácia por IPC e método."""
    sub = eval_df[(eval_df["arch"] == arch) & (eval_df["ipc"] < 5000)].copy()
    if sub.empty:
        return
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    sns.boxplot(data=sub, x="ipc", y="test_acc", hue="method", ax=ax)
    ax.set_xlabel("Imagens por Classe (IPC)")
    ax.set_ylabel("Acurácia Top-1 (%)")
    ax.set_title(f"Dispersão de Acurácia entre Execuções ({arch})")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"boxplot_{arch}.pdf", dpi=300)
    fig.savefig(fig_dir / f"boxplot_{arch}.png", dpi=300)
    plt.close(fig)


def plot_confusion_matrix(cm_json_path: Path, out_prefix: Path) -> None:
    """Plota matriz de confusão normalizada por classe no CIFAR-10."""
    data = json.loads(cm_json_path.read_text(encoding="utf-8"))
    cm = np.array(data["confusion_matrix_sum"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    sns.set_theme(style="white", context="paper", font_scale=1.05)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        ax=ax,
        cbar_kws={"label": "Taxa de Classificação (%)"},
    )
    ax.set_xlabel("Classe Predita")
    ax.set_ylabel("Classe Verdadeira")
    ax.set_title(f"Matriz de Confusão (%) — {data['method'].upper()} IPC={data['ipc']} ({data['arch']})")
    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_prefix}.pdf", dpi=300)
    fig.savefig(f"{out_prefix}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Executa análise estatística e gera gráficos para o TCC.")
    p.add_argument("--results-dir", type=str, default="results")
    args = p.parse_args()

    res_dir = Path(args.results_dir)
    eval_csv = res_dir / "eval_results.csv"
    if not eval_csv.exists():
        print(f"Arquivo {eval_csv} ainda não encontrado.")
        return

    df = pd.read_csv(eval_csv)
    fig_dir = res_dir / "figures"
    stats_df = run_statistical_tests(df, res_dir / "statistical_tests.csv")
    print(stats_df.to_string(index=False))

    for arch in df["arch"].unique():
        plot_accuracy_vs_ipc(df, fig_dir, arch=arch)
        plot_boxplots(df, fig_dir, arch=arch)

    cm_dir = res_dir / "confusion_matrices"
    if cm_dir.exists():
        for cm_file in sorted(cm_dir.glob("cm_dc_*_s0_convnet3.json")):
            plot_confusion_matrix(cm_file, fig_dir / cm_file.stem)


if __name__ == "__main__":
    main()
