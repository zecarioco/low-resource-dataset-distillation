#!/usr/bin/env python3
"""Gera todas as figuras vetoriais (300 DPI, PDF) da monografia a partir dos CSVs/artefatos em experimentos/results/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_monografia")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT_MONO = Path(__file__).resolve().parent
RES_DIR = ROOT_MONO.parent / "experimentos" / "results"
FIG_DIR = ROOT_MONO / "dados" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def _complete_ipcs(eval_df: pd.DataFrame) -> list[int]:
    """Retorna apenas os IPCs que já têm DC, Random e Herding completos (n>=30 em convnet3)."""
    ipcs = []
    for ipc in (1, 10, 50, 100):
        sub = eval_df[(eval_df["ipc"] == ipc) & (eval_df["arch"] == "convnet3")]
        counts = sub.groupby("method")["test_acc"].count()
        if all(counts.get(m, 0) >= 30 for m in ("dc", "herding", "random")):
            ipcs.append(ipc)
    return ipcs


def gen_flowchart() -> None:
    """Figura do Capítulo 3: Fluxograma do pipeline experimental em 3 blocos."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1a1a1a")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.3, color="#2c2c2c", linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, color="#444444"),
        )

    # Entrada
    box(0.15, 1.55, 1.85, 1.5, "Entrada", "CIFAR-10\n50k treino / 10k teste\n32×32 RGB normalizado\nRTX 4050 (6 GB VRAM)", "#edf2f7", "#4a5568")

    # 3 Blocos
    box(2.55, 3.15, 2.75, 1.25, "Bloco 1: Compressão (PQ1)", "DC (K=1000, batch=256)\nvs. Random, Herding e Whole\nIPC ∈ {1, 10, 50, 100} (3 seeds)", "#ebf8ff", "#2b6cb0")
    box(2.55, 1.65, 2.75, 1.25, "Bloco 2: Cross-Arch (PQ2)", "Síntese em ConvNet-3\nAvaliação do zero (10 seeds):\nConvNet-3, VGG-11, ResNet-18", "#f0fff4", "#2f855a")
    box(2.55, 0.15, 2.75, 1.25, "Bloco 3: Estresse MTT (PQ3)", "3 experts (50 épocas) + disco\nUnrolling N ∈ {10,20,30,50}\nFull-batch vs. batch=64 (OOM)", "#fff5f5", "#c53030")

    # Avaliação / Telemetria
    box(5.85, 1.55, 2.05, 1.5, "Coleta Padronizada", "Acurácia Top-1 e F1-Macro\nMatriz de Confusão\nTempo (síntese e treino)\nPico VRAM (MB) e Disco", "#faf5ff", "#6b46c1")

    # Análise Estatística
    box(8.35, 1.55, 2.0, 1.5, "Análise (Fase 4)", "Wilcoxon & Mann-Whitney\n(α = 0,05 e α = 0,01)\nDelta de Cliff (efeito)\nInspeção visual / LGPD", "#fffff0", "#b7791f")

    for yb in (3.77, 2.27, 0.77):
        arrow(2.08, 2.30, 2.47, yb)
        arrow(5.38, yb, 5.77, 2.30)
    arrow(7.98, 2.30, 8.27, 2.30)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fluxograma_metodologia.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_acc_vs_ipc_all_archs(eval_df: pd.DataFrame, ipcs: list[int]) -> None:
    """Painel 1x3: Curvas Acurácia vs IPC para ConvNet-3, VGG-11 e ResNet-18."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), sharey=True)

    palette = {"dc": "#1f77b4", "herding": "#2ca02c", "random": "#ff7f0e"}
    labels_map = {"dc": "DC (Gradient Matching)", "herding": "Herding (Coreset)", "random": "Seleção Aleatória"}
    arch_titles = [("convnet3", "ConvNet-3 (Nativa)"), ("vgg11", "VGG-11 (Transferência)"), ("resnet18", "ResNet-18 (Transferência)")]

    for ax, (arch, title) in zip(axes, arch_titles):
        sub = eval_df[eval_df["arch"] == arch]
        for method in ("dc", "herding", "random"):
            msub = sub[(sub["method"] == method) & (sub["ipc"].isin(ipcs))]
            if msub.empty:
                continue
            stats = msub.groupby("ipc")["test_acc"].agg(["mean", "std"]).reset_index()
            ax.errorbar(
                stats["ipc"], stats["mean"], yerr=stats["std"],
                marker="o", linewidth=2.0, capsize=3.5,
                label=labels_map[method], color=palette[method],
            )
        whole = sub[sub["method"] == "whole"]["test_acc"]
        if not whole.empty:
            w_mean = whole.mean()
            ax.axhline(w_mean, linestyle="--", color="#444444", linewidth=1.4, label="Dataset Completo")
            ax.text(ipcs[0] * 1.05, w_mean + 1.5, f"Whole: {w_mean:.1f}%", fontsize=8.2, color="#333333")

        ax.set_xscale("log")
        ax.set_xticks(ipcs)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlim(0.75, max(ipcs) * 1.4)
        ax.set_ylim(10, 92)
        ax.set_xlabel("Imagens por Classe (IPC)")
        ax.set_title(title, fontweight="bold")

    axes[0].set_ylabel("Acurácia Top-1 no Teste Real (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    # Garante ordem fixa com os 4 itens na legenda superior
    order_lbls = ["DC (Gradient Matching)", "Herding (Coreset)", "Seleção Aleatória", "Dataset Completo"]
    lbl_map = dict(zip(labels, handles))
    ordered_h = [lbl_map[l] for l in order_lbls if l in lbl_map]
    ordered_l = [l for l in order_lbls if l in lbl_map]
    fig.legend(ordered_h, ordered_l, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIG_DIR / "acc_vs_ipc_all_archs.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_boxplot_convnet3(eval_df: pd.DataFrame, ipcs: list[int]) -> None:
    """Boxplot limpo da dispersão entre N=30 execuções na ConvNet-3."""
    sub = eval_df[(eval_df["arch"] == "convnet3") & (eval_df["ipc"].isin(ipcs))].copy()
    name_map = {"random": "Seleção Aleatória", "herding": "Herding (Coreset)", "dc": "DC (Gradient Matching)"}
    sub["Método"] = sub["method"].map(name_map)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    order = ["Seleção Aleatória", "Herding (Coreset)", "DC (Gradient Matching)"]
    palette = {"Seleção Aleatória": "#ff7f0e", "Herding (Coreset)": "#2ca02c", "DC (Gradient Matching)": "#1f77b4"}
    sns.boxplot(data=sub, x="ipc", y="test_acc", hue="Método", hue_order=order, palette=palette, width=0.62, ax=ax)
    ax.set_xlabel("Imagens por Classe (IPC)")
    ax.set_ylabel("Acurácia Top-1 (%)")
    ax.set_title("Dispersão da Acurácia Top-1 (ConvNet-3, N = 30 execuções por grupo)")
    ax.legend(title="", frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "boxplot_convnet3.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_eficiencia_tempo_vram(eval_df: pd.DataFrame, syn_df: pd.DataFrame, ipcs: list[int]) -> None:
    """Painel 1x2: (a) Tempo de treino vs síntese (log); (b) Pico de VRAM síntese/treino vs limite 6 GB."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # (a) Tempo de treino (ConvNet-3) vs Síntese DC
    labels = [f"DC\nIPC={i}" for i in ipcs] + ["Whole\n(50k)"]
    train_t = [
        eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["train_time_sec"].mean()
        for i in ipcs
    ] + [eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "whole")]["train_time_sec"].mean()]
    synth_t = [
        syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["wall_time_sec"].mean()
        for i in ipcs
    ] + [0.0]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, train_t, width=w, label="Treino ConvNet-3 (por execução)", color="#2b6cb0")
    b2 = ax1.bar(x[:-1] + w / 2, synth_t[:-1], width=w, label="Síntese DC (custo único)", color="#dd6b20")
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 600000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Tempo de Relógio (segundos, escala log)")
    ax1.set_title("(a) Custo de Síntese vs. Treinamento (ConvNet-3)")
    ax1.legend(frameon=True, loc="upper left", fontsize=8.5)

    whole_t = train_t[-1]
    for idx, bar in enumerate(b1):
        val = bar.get_height()
        txt = f"{val:.2f}s" if val < 10 else f"{val:.1f}s"
        if idx < len(ipcs):
            txt += f"\n({whole_t / val:.0f}×)"
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, txt, ha="center", va="bottom", fontsize=7.6, color="#1a365d")
    for bar in b2:
        val = bar.get_height()
        txt = f"{val / 60:.1f}m" if val < 3600 else f"{val / 3600:.1f}h"
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, txt, ha="center", va="bottom", fontsize=7.6, color="#9c4221")

    # (b) Pico de VRAM alocada (MB) — Síntese DC vs Treino (ConvNet-3 / ResNet-18)
    v_labels = [f"IPC={i}" for i in ipcs] + ["Whole"]
    v_synth = [
        syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["peak_vram_allocated_mb"].mean()
        for i in ipcs
    ] + [0.0]
    v_c3 = [
        eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["peak_vram_allocated_mb"].mean()
        for i in ipcs
    ] + [eval_df[(eval_df["arch"] == "convnet3") & (eval_df["method"] == "whole")]["peak_vram_allocated_mb"].mean()]
    v_r18 = [
        eval_df[(eval_df["arch"] == "resnet18") & (eval_df["method"] == "dc") & (eval_df["ipc"] == i)]["peak_vram_allocated_mb"].mean()
        for i in ipcs
    ] + [eval_df[(eval_df["arch"] == "resnet18") & (eval_df["method"] == "whole")]["peak_vram_allocated_mb"].mean()]

    xv = np.arange(len(v_labels))
    wv = 0.25
    ax2.bar(xv[:-1] - wv, v_synth[:-1], width=wv, label="Síntese DC (ConvNet-3)", color="#dd6b20")
    ax2.bar(xv, v_c3, width=wv, label="Treino ConvNet-3", color="#2b6cb0")
    ax2.bar(xv + wv, v_r18, width=wv, label="Treino ResNet-18", color="#38a169")
    ax2.axhline(5771, linestyle="--", color="#c53030", linewidth=1.6, label="Limite utilizável (5.771 MiB)")
    ax2.set_ylim(0, 6400)
    ax2.set_xticks(xv)
    ax2.set_xticklabels(v_labels)
    ax2.set_ylabel("Pico de VRAM Alocada (MB)")
    ax2.set_title("(b) Pegada de Memória VRAM na RTX 4050 (6 GB)")
    ax2.legend(frameon=True, loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "eficiencia_tempo_vram.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_mtt_vs_dc_vram(mtt_df: pd.DataFrame, syn_df: pd.DataFrame) -> None:
    """Figura do Bloco 3 (PQ3): Matriz de Estresse MTT (full-batch e batch=64) vs DC em 6 GB VRAM."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (a) Heatmap de VRAM alocada e OOM do MTT (full-batch + mini-batch=64)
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

    sns.heatmap(
        mat, annot=annot, fmt="", cmap="YlOrRd", vmin=0, vmax=6000,
        xticklabels=[f"N={n}" for n in n_vals],
        yticklabels=[r[0] for r in row_specs],
        cbar_kws={"label": "Pico de VRAM Alocada (MB)"},
        linewidths=0.8, linecolor="white", ax=ax1, annot_kws={"fontsize": 8.0, "fontweight": "bold"},
    )
    ax1.set_xlabel("Passos Desenrolados do Estudante (N)")
    ax1.set_title("(a) Estresse de VRAM e OOM no MTT (RTX 4050, 6 GB)")

    # (b) Comparação direta DC vs MTT (N=20 full-batch) por IPC
    ipcs_cmp = [1, 10, 50, 100]
    dc_vram = [
        syn_df[(syn_df["method"] == "dc") & (syn_df["ipc"] == i)]["peak_vram_allocated_mb"].mean()
        for i in ipcs_cmp
    ]
    mtt_vram = [
        float(mtt_df[(mtt_df["ipc"] == i) & (mtt_df["syn_batch_size"] == i * 10) & (mtt_df["syn_steps_N"] == 20)]["peak_vram_allocated_mb"].iloc[0])
        for i in ipcs_cmp
    ]
    mtt_oom = [
        mtt_df[(mtt_df["ipc"] == i) & (mtt_df["syn_batch_size"] == i * 10) & (mtt_df["syn_steps_N"] == 20)]["status"].iloc[0] == "OOM"
        for i in ipcs_cmp
    ]

    x = np.arange(len(ipcs_cmp))
    w = 0.34
    bars_dc = ax2.bar(x - w / 2, dc_vram, width=w, label="DC (Síntese completa)", color="#1f77b4")
    bars_mtt = ax2.bar(x + w / 2, [5850 if o else v for v, o in zip(mtt_vram, mtt_oom)], width=w,
                       label="MTT (N=20, full-batch)", color=["#e53e3e" if o else "#ed8936" for o in mtt_oom])
    ax2.axhline(5771, linestyle="--", color="#9b2c2c", linewidth=1.6, label="Limite utilizável (5.771 MiB)")
    ax2.set_ylim(0, 7600)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"IPC={i}" for i in ipcs_cmp])
    ax2.set_ylabel("Pico de VRAM Alocada (MB)")
    ax2.set_title("(b) DC vs. MTT (N=20) sob Limite de 6 GB")
    ax2.legend(frameon=True, loc="upper left", fontsize=8.0)

    for b in bars_dc:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 100, f"{v:.0f}\nMB", ha="center", va="bottom", fontsize=7.8, color="#1a365d")
    for b, oom in zip(bars_mtt, mtt_oom):
        v = b.get_height()
        txt = "OOM!" if oom else f"{v:.0f}\nMB"
        ax2.text(b.get_x() + b.get_width() / 2, v + 100, txt, ha="center", va="bottom", fontsize=8.0,
                 fontweight="bold" if oom else "normal", color="#9b2c2c" if oom else "#7b341e")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "mtt_vs_dc_vram.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_distilled_panel() -> None:
    """Painel visual anotado de imagens sintéticas DC (IPC=1, 10, 50 e 100) com cabeçalho de classes."""
    specs = [
        (1, 1, "DC IPC=1"),
        (10, 2, "DC IPC=10\n(2 de 10)"),
        (50, 2, "DC IPC=50\n(2 de 50)"),
        (100, 2, "DC IPC=100\n(2 de 100)"),
    ]
    total_rows = sum(s[1] for s in specs)
    fig, axes = plt.subplots(total_rows, 10, figsize=(10.2, 7.6), gridspec_kw={"wspace": 0.06, "hspace": 0.10})

    row_cursor = 0
    for ipc, n_rows, row_label in specs:
        pt = RES_DIR / "datasets" / f"dc_ipc{ipc}_seed0.pt"
        ckpt = torch.load(pt, map_location="cpu", weights_only=True)
        imgs = ckpt["images"]
        for r in range(n_rows):
            for c in range(10):
                ax = axes[row_cursor, c]
                img = imgs[c * ipc + r] * CIFAR10_STD + CIFAR10_MEAN
                img = img.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                ax.imshow(img, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if row_cursor == 0:
                    ax.set_title(CIFAR10_CLASSES[c], fontsize=8.5, fontweight="bold", pad=4)
            if r == n_rows // 2:
                axes[row_cursor, 0].set_ylabel(row_label, fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
            row_cursor += 1

    fig.subplots_adjust(left=0.13, right=0.99, top=0.94, bottom=0.02)
    fig.savefig(FIG_DIR / "painel_destiladas.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gen_confusion_matrix_best(ipcs: list[int]) -> None:
    """Gera matriz de confusão do maior IPC concluído (DC seed 0, ConvNet-3)."""
    best_ipc = max(ipcs)
    cm_path = RES_DIR / "confusion_matrices" / f"cm_dc_ipc{best_ipc}_s0_convnet3.json"
    data = json.loads(cm_path.read_text(encoding="utf-8"))
    cm = np.array(data["confusion_matrix_sum"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    sns.set_theme(style="white", context="paper", font_scale=1.02)
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    sns.heatmap(
        cm_norm, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
        ax=ax, cbar_kws={"label": "Taxa de Classificação (%)"},
    )
    ax.set_xlabel("Classe Predita")
    ax.set_ylabel("Classe Verdadeira")
    ax.set_title(f"Matriz de Confusão (%) — DC IPC={best_ipc} (ConvNet-3, média de 10 avaliações)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cm_dc_convnet3.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    eval_df = pd.read_csv(RES_DIR / "eval_results.csv")
    syn_df = pd.read_csv(RES_DIR / "synthesis_log.csv")
    mtt_df = pd.read_csv(RES_DIR / "mtt_stress_log.csv")
    ipcs = _complete_ipcs(eval_df)
    print(f"IPCs completos detectados: {ipcs}")

    gen_flowchart()
    gen_acc_vs_ipc_all_archs(eval_df, ipcs)
    gen_boxplot_convnet3(eval_df, ipcs)
    gen_eficiencia_tempo_vram(eval_df, syn_df, ipcs)
    gen_mtt_vs_dc_vram(mtt_df, syn_df)
    gen_distilled_panel()
    gen_confusion_matrix_best(ipcs)
    print(f"7 figuras PDF geradas com sucesso em {FIG_DIR}")


if __name__ == "__main__":
    main()
