#!/usr/bin/env python3
"""Gera figuras vetoriais individuais com destaques guiados (300 DPI) para os slides da defesa."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_slides")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT_SLIDES = Path(__file__).resolve().parent
RES_DIR = ROOT_SLIDES.parent / "experimentos" / "results"
OUT_DIR = ROOT_SLIDES / "figuras"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
IPCS = [1, 10, 50, 100]


# -----------------------------------------------------------------------------
# 1) Fluxograma do Pipeline (completo + 4 versões com destaque no bloco ativo)
# -----------------------------------------------------------------------------
def gen_flowcharts() -> None:
    specs = [
        ("entrada", 0.15, 1.55, 1.85, 1.5, "Entrada",
         "CIFAR-10\n50k treino / 10k teste\n32×32 RGB normalizado\nRTX 4050 (6 GB VRAM)", "#edf2f7", "#4a5568"),
        ("b1", 2.55, 3.15, 2.75, 1.25, "Bloco 1: Compressão (PQ1)",
         "DC (K=1000, batch=256)\nvs. Random, Herding e Whole\nIPC ∈ {1, 10, 50, 100} (3 seeds)", "#ebf8ff", "#2b6cb0"),
        ("b2", 2.55, 1.65, 2.75, 1.25, "Bloco 2: Cross-Arch (PQ2)",
         "Síntese em ConvNet-3\nAvaliação do zero (10 seeds):\nConvNet-3, VGG-11, ResNet-18", "#f0fff4", "#2f855a"),
        ("b3", 2.55, 0.15, 2.75, 1.25, "Bloco 3: Estresse MTT (PQ3)",
         "3 experts (50 épocas) + disco\nUnrolling N ∈ {10,20,30,50}\nFull-batch vs. batch=64 (OOM)", "#fff5f5", "#c53030"),
        ("coleta", 5.85, 1.55, 2.05, 1.5, "Coleta Padronizada",
         "Acurácia Top-1 e F1-Macro\nMatriz de Confusão\nTempo (síntese e treino)\nPico VRAM (MB) e Disco", "#faf5ff", "#6b46c1"),
        ("f4", 8.35, 1.55, 2.0, 1.5, "Análise (Fase 4)",
         "Wilcoxon & Mann-Whitney\n(α = 0,05 e α = 0,01)\nDelta de Cliff (efeito)\nInspeção visual / LGPD", "#fffff0", "#b7791f"),
    ]

    variants: list[tuple[str, set[str] | None]] = [
        ("fluxograma_full.pdf", None),
        ("fluxograma_b1.pdf", {"entrada", "b1"}),
        ("fluxograma_b2.pdf", {"b2"}),
        ("fluxograma_b3.pdf", {"b3"}),
        ("fluxograma_f4.pdf", {"coleta", "f4"}),
    ]

    for fname, active in variants:
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        ax.set_xlim(0, 10.5)
        ax.set_ylim(0, 4.6)
        ax.axis("off")

        for key, x, y, w, h, title, body, fc, ec in specs:
            is_hi = active is None or key in active
            alpha = 1.0 if is_hi else 0.28
            lw = 2.6 if (active is not None and key in active) else 1.6
            rect = mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.08,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha,
            )
            ax.add_patch(rect)
            ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top",
                    fontsize=9.5, fontweight="bold", color="#1a1a1a", alpha=alpha)
            ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                    fontsize=8.3, color="#2c2c2c", linespacing=1.35, alpha=alpha)

        def draw_arrow(x1: float, y1: float, x2: float, y2: float, hi: bool) -> None:
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.22,head_length=0.35",
                    lw=1.8 if hi else 1.2,
                    color="#222222" if hi else "#999999",
                    alpha=1.0 if hi else 0.35,
                ),
            )

        for key, yb in (("b1", 3.77), ("b2", 2.27), ("b3", 0.77)):
            draw_arrow(2.08, 2.30, 2.47, yb, active is None or key in active)
            draw_arrow(5.38, yb, 5.77, 2.30, active is None or key in active or "coleta" in active)
        draw_arrow(7.98, 2.30, 8.27, 2.30, active is None or "f4" in active)

        fig.tight_layout(pad=0.2)
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


# -----------------------------------------------------------------------------
# 2) Boxplot ConvNet-3 (completo, com destaque em IPC 1-50 ou em IPC 100)
# -----------------------------------------------------------------------------
def gen_boxplots_convnet3(eval_df: pd.DataFrame) -> None:
    sub = eval_df[(eval_df["arch"] == "convnet3") & (eval_df["ipc"].isin(IPCS))].copy()
    name_map = {"random": "Seleção Aleatória", "herding": "Herding (Coreset)", "dc": "DC (Gradient Matching)"}
    sub["Método"] = sub["method"].map(name_map)
    order = ["Seleção Aleatória", "Herding (Coreset)", "DC (Gradient Matching)"]
    palette = {"Seleção Aleatória": "#ff7f0e", "Herding (Coreset)": "#2ca02c", "DC (Gradient Matching)": "#1f77b4"}

    for mode, fname in (("ipc1_50", "boxplot_convnet3_hi1.pdf"), ("ipc100", "boxplot_convnet3_hi2.pdf")):
        sns.set_theme(style="whitegrid", context="talk", font_scale=0.84)
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        sns.boxplot(data=sub, x="ipc", y="test_acc", hue="Método", hue_order=order, palette=palette, width=0.62, ax=ax)

        if mode == "ipc1_50":
            ax.axvspan(-0.46, 2.46, color="#2563eb", alpha=0.08, zorder=0)
            rect = mpatches.FancyBboxPatch(
                (-0.44, 12.2), 2.88, 44.3,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="none", edgecolor="#1d4ed8", linewidth=2.0, linestyle="--", zorder=4,
            )
            ax.add_patch(rect)
            ax.text(1.52, 57.6, "DC sem sobreposição (δ = +1,000)", ha="center", va="bottom",
                    fontsize=10.2, fontweight="bold", color="#1d4ed8")
        else:
            ax.axvspan(2.54, 3.46, color="#dc2626", alpha=0.09, zorder=0)
            rect = mpatches.FancyBboxPatch(
                (2.56, 48.0), 0.88, 9.4,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="none", edgecolor="#b91c1c", linewidth=2.2, linestyle="-", zorder=4,
            )
            ax.add_patch(rect)
            ax.text(3.0, 58.2, "Herding passa o DC", ha="center", va="bottom",
                    fontsize=10.2, fontweight="bold", color="#b91c1c")

        ax.set_ylim(10.5, 62.5)
        ax.set_xlabel("Imagens por Classe (IPC)")
        ax.set_ylabel("Acurácia Top-1 (%)")
        ax.set_title("Dispersão da Acurácia Top-1 (ConvNet-3, N = 30 por grupo)", fontweight="bold", pad=10)
        ax.legend(title="", frameon=True, loc="upper left", fontsize=9.2)
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


# -----------------------------------------------------------------------------
# 3) VRAM na RTX 4050 (completo, destacando a folga até 5.771 MiB em IPC 100)
# -----------------------------------------------------------------------------
def gen_eficiencia_vram(eval_df: pd.DataFrame, syn_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.86)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))

    v_labels = [f"IPC={i}" for i in IPCS] + ["Whole\n(50k)"]
    v_synth = [syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["peak_vram_allocated_mb"].mean() for i in IPCS] + [0.0]
    v_c3 = [eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["peak_vram_allocated_mb"].mean() for i in IPCS] + [
        eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "whole")]["peak_vram_allocated_mb"].mean()
    ]
    v_r18 = [eval_df[(eval_df["arch"] == "resnet18") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["peak_vram_allocated_mb"].mean() for i in IPCS] + [
        eval_df[(eval_df["arch"] == "resnet18") & (eval_df["method"] == "whole")]["peak_vram_allocated_mb"].mean()
    ]

    xv = np.arange(len(v_labels))
    wv = 0.25
    b_syn = ax.bar(xv[:-1] - wv, v_synth[:-1], width=wv, label="Síntese DC (ConvNet-3)", color="#dd6b20")
    ax.bar(xv, v_c3, width=wv, label="Treino ConvNet-3", color="#2b6cb0")
    ax.bar(xv + wv, v_r18, width=wv, label="Treino ResNet-18", color="#38a169")
    ax.axhline(5771, linestyle="--", color="#c53030", linewidth=2.0, label="Limite utilizável (5.771 MiB)")

    for bar in b_syn:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 110, f"{v:.0f} MB",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#9c4221")

    # Seta destacando a margem de segurança em IPC=100 (3.111 MB -> 5.771 MiB)
    x_hi = 3 - wv
    ax.annotate(
        "", xy=(x_hi, 5720), xytext=(x_hi, 3650),
        arrowprops=dict(arrowstyle="<->", color="#0f766e", lw=2.0),
    )
    ax.text(x_hi + 0.12, 4680, "Folga de 46%\n(cabe em 6 GB)", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color="#0f766e")

    ax.set_ylim(0, 6500)
    ax.set_xticks(xv)
    ax.set_xticklabels(v_labels)
    ax.set_ylabel("Pico de VRAM Alocada (MB)")
    ax.set_title("Pegada de Memória VRAM na RTX 4050 (6 GB)", fontweight="bold", pad=10)
    ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(0.01, 0.86), ncol=2, fontsize=9.0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "eficiencia_vram_hi.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 4) Tempo de Síntese vs. Treino (completo, <1> destaque treino, <2> destaque síntese)
# -----------------------------------------------------------------------------
def gen_eficiencia_tempo(eval_df: pd.DataFrame, syn_df: pd.DataFrame) -> None:
    labels = [f"DC\nIPC={i}" for i in IPCS] + ["Whole\n(50k)"]
    train_t = [
        eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["train_time_sec"].mean()
        for i in IPCS
    ] + [eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "whole")]["train_time_sec"].mean()]
    synth_t = [
        syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["wall_time_sec"].mean()
        for i in IPCS
    ] + [0.0]
    whole_t = train_t[-1]
    x = np.arange(len(labels))
    w = 0.36

    for mode, fname in (("train", "eficiencia_tempo_hi1.pdf"), ("synth", "eficiencia_tempo_hi2.pdf")):
        sns.set_theme(style="whitegrid", context="talk", font_scale=0.86)
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        a_tr = 1.0 if mode == "train" else 0.25
        a_sy = 1.0 if mode == "synth" else 0.25

        b1 = ax.bar(x - w / 2, train_t, width=w, label="Treino ConvNet-3 (por execução)", color="#2b6cb0", alpha=a_tr)
        b2 = ax.bar(x[:-1] + w / 2, synth_t[:-1], width=w, label="Síntese DC (custo único)", color="#dd6b20", alpha=a_sy)

        ax.set_yscale("log")
        ax.set_ylim(0.2, 700000)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Tempo de Relógio (segundos, escala log)")
        ax.set_title("Custo de Síntese vs. Tempo de Treinamento (ConvNet-3)", fontweight="bold", pad=10)
        ax.legend(frameon=True, loc="upper left", fontsize=9.4)

        for idx, bar in enumerate(b1):
            val = bar.get_height()
            txt = f"{val:.2f}s" if val < 10 else f"{val:.1f}s"
            if idx < len(IPCS):
                txt += f"\n({whole_t / val:.0f}×)"
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.22, txt, ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color="#1a365d", alpha=a_tr)
        for idx, bar in enumerate(b2):
            val = bar.get_height()
            txt = f"{val / 60:.1f}m" if val < 3600 else f"{val / 3600:.1f}h"
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.22, txt, ha="center", va="bottom",
                    fontsize=9.2, fontweight="bold", color="#9c4221", alpha=a_sy)

        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


# -----------------------------------------------------------------------------
# 5) Curvas individuais (ConvNet-3, VGG-11, ResNet-18) com destaque da região
# -----------------------------------------------------------------------------
def gen_acc_single_arch(eval_df: pd.DataFrame, arch: str, title: str, out_name: str, highlight: str) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.86)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))

    palette = {"dc": "#1f77b4", "herding": "#2ca02c", "random": "#ff7f0e"}
    labels_map = {
        "dc": "DC (Gradient Matching)",
        "herding": "Herding (Coreset)",
        "random": "Seleção Aleatória",
    }

    sub = eval_df[eval_df["arch"] == arch]
    end_vals: dict[str, float] = {}

    for method in ("dc", "herding", "random"):
        msub = sub[(sub["method"] == method) & (sub["ipc"].isin(IPCS))]
        stats = msub.groupby("ipc")["test_acc"].agg(["mean", "std"]).reset_index()
        ax.errorbar(
            stats["ipc"], stats["mean"], yerr=stats["std"],
            marker="o", markersize=6.5, linewidth=2.5, capsize=4,
            label=labels_map[method], color=palette[method],
        )
        end_vals[method] = float(stats.loc[stats["ipc"] == 100, "mean"].iloc[0])

    whole = sub[sub["method"] == "whole"]["test_acc"]
    w_mean = float(whole.mean())
    ax.axhline(w_mean, linestyle="--", color="#444444", linewidth=1.8, label="Dataset Completo")
    ax.text(1.06, w_mean + 1.8, f"Conjunto completo: {w_mean:.1f}%", fontsize=10.2, fontweight="bold", color="#333333")

    ordered = sorted(end_vals.items(), key=lambda kv: kv[1])
    ys: list[float] = []
    for _m, val in ordered:
        y = val
        if ys and (y - ys[-1]) < 4.8:
            y = ys[-1] + 4.8
        ys.append(y)
    for (method, val), y_pos in zip(ordered, ys):
        ax.text(116, y_pos, f"{val:.1f}%", va="center", ha="left",
                fontsize=10.4, fontweight="bold", color=palette[method])

    # Destaques guiados diretamente sobre o gráfico completo
    if highlight == "c3_lead":
        ax.axvspan(0.85, 58, color="#2563eb", alpha=0.07, zorder=0)
        ax.text(7.5, 57.5, "Faixa útil do DC (IPC 1 a 50)", ha="center", va="bottom",
                fontsize=10.2, fontweight="bold", color="#1d4ed8")
    elif highlight == "c3_plateau":
        ax.axvspan(45, 112, color="#dc2626", alpha=0.09, zorder=0)
        ax.annotate(
            "Platô (+0,006 p.p.)\ne inversão", xy=(75, 53.8), xytext=(18, 66.0),
            ha="center", fontsize=10.0, fontweight="bold", color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.8),
        )
    elif highlight == "vgg_drop":
        ax.axvspan(42, 112, color="#dc2626", alpha=0.09, zorder=0)
        ax.annotate(
            "DC cai abaixo\ndo Herding (−6,5 p.p.)", xy=(85, 36.5), xytext=(18, 53.0),
            ha="center", fontsize=10.0, fontweight="bold", color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.8),
        )
    elif highlight == "r18_drop":
        ax.axvspan(8.5, 112, color="#dc2626", alpha=0.09, zorder=0)
        ax.annotate(
            "DC abaixo até da seleção aleatória\n(−7,9 p.p. vs. Herding)", xy=(50, 20.2), xytext=(18, 46.0),
            ha="center", fontsize=10.0, fontweight="bold", color="#b91c1c",
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.8),
        )

    ax.set_xscale("log")
    ax.set_xticks(IPCS)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlim(0.75, 210)
    ax.set_ylim(10, 92)
    ax.set_xlabel("Imagens por Classe (IPC)")
    ax.set_ylabel("Acurácia Top-1 no Teste Real (%)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.72), frameon=True, fontsize=9.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / out_name, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 6) Heatmap MTT (completo, <1> destaque full-batch, <2> destaque mini-batch=64)
# -----------------------------------------------------------------------------
def gen_mtt_estresse(mtt_df: pd.DataFrame) -> None:
    row_specs = [
        ("MTT IPC=1 (full, B=10)", 1, 10),
        ("MTT IPC=10 (full, B=100)", 10, 100),
        ("MTT IPC=50 (full, B=500)", 50, 500),
        ("MTT IPC=100 (full, B=1000)", 100, 1000),
        ("MTT IPC=50 (mini-batch=64)", 50, 64),
        ("MTT IPC=100 (mini-batch=64)", 100, 64),
    ]
    n_vals = [10, 20, 30, 50]
    mat = np.zeros((len(row_specs), len(n_vals)))
    annot = np.empty((len(row_specs), len(n_vals)), dtype=object)

    for r_idx, (_lbl, ipc, bs) in enumerate(row_specs):
        for c_idx, n_step in enumerate(n_vals):
            row = mtt_df[(mtt_df["ipc"] == ipc) & (mtt_df["syn_batch_size"] == bs) & (mtt_df["syn_steps_N"] == n_step)].iloc[0]
            vram = float(row["peak_vram_allocated_mb"])
            if row["status"] == "OOM":
                mat[r_idx, c_idx] = 6000.0
                annot[r_idx, c_idx] = "OOM\n(>5,5 GB)"
            else:
                mat[r_idx, c_idx] = vram
                annot[r_idx, c_idx] = f"{vram:.0f} MB\n(OK)"

    for mode, fname in (("full", "mtt_estresse_vram_hi1.pdf"), ("mini", "mtt_estresse_vram_hi2.pdf")):
        sns.set_theme(style="whitegrid", context="talk", font_scale=0.84)
        fig, ax = plt.subplots(figsize=(8.8, 4.3))
        sns.heatmap(
            mat, annot=annot, fmt="", cmap="YlOrRd", vmin=0, vmax=6000,
            xticklabels=[f"N = {n}" for n in n_vals],
            yticklabels=[r[0] for r in row_specs],
            cbar_kws={"label": "Pico de VRAM Alocada (MB)"},
            linewidths=1.0, linecolor="white", ax=ax,
            annot_kws={"fontsize": 9.5, "fontweight": "bold"},
        )
        if mode == "full":
            ax.add_patch(mpatches.Rectangle((0.03, 2.03), 3.94, 1.94, fill=False, edgecolor="#111827", lw=3.0))
        else:
            ax.add_patch(mpatches.Rectangle((2.03, 4.03), 1.94, 1.94, fill=False, edgecolor="#111827", lw=3.0))

        ax.set_xlabel("Passos Desenrolados do Estudante (N)")
        ax.set_title("Estresse de VRAM e CUDA OOM no MTT (RTX 4050, 6 GB)", fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


# -----------------------------------------------------------------------------
# 7) DC vs. MTT (completo, destacando IPC 50 e 100)
# -----------------------------------------------------------------------------
def gen_dc_vs_mtt(mtt_df: pd.DataFrame, syn_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.86)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))

    dc_vram = [syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["peak_vram_allocated_mb"].mean() for i in IPCS]
    mtt_vram = [
        float(mtt_df[(mtt_df["ipc"] == i) & (mtt_df["syn_batch_size"] == i * 10) & (mtt_df["syn_steps_N"] == 20)]["peak_vram_allocated_mb"].iloc[0])
        for i in IPCS
    ]
    mtt_oom = [
        mtt_df[(mtt_df["ipc"] == i) & (mtt_df["syn_batch_size"] == i * 10) & (mtt_df["syn_steps_N"] == 20)]["status"].iloc[0] == "OOM"
        for i in IPCS
    ]

    x = np.arange(len(IPCS))
    w = 0.34
    ax.axvspan(1.52, 3.48, color="#dc2626", alpha=0.07, zorder=0)
    bars_dc = ax.bar(x - w / 2, dc_vram, width=w, label="DC (Síntese completa, K=1000)", color="#1f77b4")
    bars_mtt = ax.bar(
        x + w / 2, [5850 if o else v for v, o in zip(mtt_vram, mtt_oom)], width=w,
        label="MTT (N=20, full-batch)", color=["#e53e3e" if o else "#ed8936" for o in mtt_oom],
    )
    ax.axhline(5771, linestyle="--", color="#9b2c2c", linewidth=2.0, label="Limite utilizável (5.771 MiB)")
    ax.set_ylim(0, 6800)
    ax.set_xticks(x)
    ax.set_xticklabels([f"IPC = {i}" for i in IPCS])
    ax.set_ylabel("Pico de VRAM Alocada (MB)")
    ax.set_title("Contraste Direto de VRAM: DC vs. MTT (N=20) em 6 GB", fontweight="bold", pad=10)
    ax.legend(frameon=True, loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=9.2)

    for b in bars_dc:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:.0f} MB", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#1a365d")
    for b, oom in zip(bars_mtt, mtt_oom):
        v = b.get_height()
        txt = "CUDA OOM!" if oom else f"{v:.0f} MB"
        ax.text(b.get_x() + b.get_width() / 2, v + 120, txt, ha="center", va="bottom",
                fontsize=9.6, fontweight="bold", color="#9b2c2c" if oom else "#7b341e")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "dc_vs_mtt_vram_hi.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 8) Painel completo de imagens destiladas (IPC 1, 10, 50, 100) com destaque de linha
# -----------------------------------------------------------------------------
def gen_distilled_panel_highlighted() -> None:
    specs = [
        (1, "DC IPC=1"),
        (10, "DC IPC=10"),
        (50, "DC IPC=50"),
        (100, "DC IPC=100"),
    ]
    for hi_row, hi_color, fname in (
        (0, "#1d4ed8", "painel_destiladas_hi1.pdf"),
        (3, "#b91c1c", "painel_destiladas_hi2.pdf"),
    ):
        fig, axes = plt.subplots(4, 10, figsize=(11.2, 4.9), gridspec_kw={"wspace": 0.08, "hspace": 0.16})
        for r_idx, (ipc, row_label) in enumerate(specs):
            pt = RES_DIR / "datasets" / f"dc_ipc{ipc}_seed0.pt"
            imgs = torch.load(pt, map_location="cpu", weights_only=True)["images"]
            is_hi = r_idx == hi_row
            for c in range(10):
                ax = axes[r_idx, c]
                img = (imgs[c * ipc] * CIFAR10_STD + CIFAR10_MEAN).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                ax.imshow(img, interpolation="nearest", alpha=1.0 if is_hi else 0.35)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    if is_hi:
                        sp.set_visible(True)
                        sp.set_edgecolor(hi_color)
                        sp.set_linewidth(2.2)
                    else:
                        sp.set_visible(False)
                if r_idx == 0:
                    ax.set_title(CIFAR10_CLASSES[c], fontsize=10.0, fontweight="bold", pad=5)
            axes[r_idx, 0].set_ylabel(
                row_label, fontsize=10.0, fontweight="bold",
                color=hi_color if is_hi else "#6b7280",
                rotation=0, ha="right", va="center", labelpad=10,
            )
        fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.03)
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


# -----------------------------------------------------------------------------
# 9) Matriz de Confusão completa com destaque na diagonal (<1>) e confusões (<2>)
# -----------------------------------------------------------------------------
def gen_confusion_matrix_highlighted() -> None:
    cm_path = RES_DIR / "confusion_matrices" / "cm_dc_ipc100_s0_convnet3.json"
    data = json.loads(cm_path.read_text(encoding="utf-8"))
    cm = np.array(data["confusion_matrix_sum"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    # Top diagonal hits: automobile(1), frog(6), horse(7), airplane(0)
    top_diag = [(0, 0), (1, 1), (6, 6), (7, 7)]
    # Top confusions: truck(9)->automobile(1), cat(3)->dog(5), dog(5)->cat(3)
    top_conf = [(9, 1), (3, 5), (5, 3)]

    for mode, cells, edge_col, fname in (
        ("hits", top_diag, "#0f766e", "cm_dc_hi1.pdf"),
        ("conf", top_conf, "#b91c1c", "cm_dc_hi2.pdf"),
    ):
        sns.set_theme(style="white", context="paper", font_scale=1.05)
        fig, ax = plt.subplots(figsize=(7.4, 5.9))
        sns.heatmap(
            cm_norm, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
            ax=ax, cbar_kws={"label": "Taxa de Classificação (%)"},
        )
        for r, c in cells:
            ax.add_patch(mpatches.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, edgecolor=edge_col, lw=2.8))

        ax.set_xlabel("Classe Predita")
        ax.set_ylabel("Classe Verdadeira")
        ax.set_title("Matriz de Confusão (%) — DC IPC=100 (ConvNet-3)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    eval_df = pd.read_csv(RES_DIR / "eval_results.csv")
    syn_df = pd.read_csv(RES_DIR / "synthesis_log.csv")
    mtt_df = pd.read_csv(RES_DIR / "mtt_stress_log.csv")

    gen_flowcharts()
    gen_boxplots_convnet3(eval_df)
    gen_eficiencia_vram(eval_df, syn_df)
    gen_eficiencia_tempo(eval_df, syn_df)
    gen_acc_single_arch(eval_df, "convnet3", "ConvNet-3 (Arquitetura Nativa da Síntese)", "acc_convnet3_hi1.pdf", "c3_lead")
    gen_acc_single_arch(eval_df, "convnet3", "ConvNet-3 (Arquitetura Nativa da Síntese)", "acc_convnet3_hi2.pdf", "c3_plateau")
    gen_acc_single_arch(eval_df, "vgg11", "VGG-11 (Transferência Cross-Architecture)", "acc_vgg11_hi.pdf", "vgg_drop")
    gen_acc_single_arch(eval_df, "resnet18", "ResNet-18 (Transferência Cross-Architecture)", "acc_resnet18_hi.pdf", "r18_drop")
    gen_mtt_estresse(mtt_df)
    gen_dc_vs_mtt(mtt_df, syn_df)
    gen_distilled_panel_highlighted()
    gen_confusion_matrix_highlighted()
    print(f"Todas as figuras com destaques geradas em {OUT_DIR}")


if __name__ == "__main__":
    main()
