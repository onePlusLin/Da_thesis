#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Publication-quality IEEE/DAC style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-friendly muted academic palette
C_BLUE = "#2B5B84"     # PULP / primary
C_ORANGE = "#D96B27"   # Spatz / secondary
C_TEAL = "#2A9D8F"     # Overlap / acc critical path
C_GRAY = "#6C757D"     # Gap / sync overhead
C_SLATE = "#3D405B"    # Host ops
C_RED = "#B23A48"      # Reference / roofline
C_LIGHT_BLUE = "#7DA1BF"

EXP_DIR = Path(__file__).resolve().parent
DATA_PATH = EXP_DIR / "summary.json"
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    rows = json.loads(DATA_PATH.read_text())
    return {(r["model"], r["config"]): r for r in rows}


def save_fig(fig, name):
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def fig1_speed_ratio_mismatch(data):
    models = ["AutoEncoder", "DS-CNN", "Transformer"]
    subtitles = ["AutoEncoder\n(Small/Med Dense)", "DS-CNN\n(DW/PW Conv2D)", "Transformer\n(Large Dense/FFN)"]
    ratios = [
        data[(m, "PULP-only")]["pulp_cycles"] / data[(m, "Spatz-only")]["spatz_cycles"]
        for m in models
    ]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(len(models))
    bars = ax.bar(x, ratios, width=0.52, color=[C_BLUE, C_TEAL, C_ORANGE], edgecolor="black", linewidth=0.6)

    ax.axhline(1.0, color=C_GRAY, linestyle="--", linewidth=1.2, label="Default 8:8 assumption (1.00×)")
    ax.axhline(1.62, color=C_RED, linestyle="-.", linewidth=1.2, label="Global 8:13 calibration (1.62×)")

    for bar, r in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            r + 0.14,
            f"{r:.2f}×",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(subtitles)
    ax.set_ylabel("Measured Accelerator Speed Ratio\n(PULP cycles / Spatz cycles)")
    ax.set_ylim(0, 5.9)
    ax.set_title("Per-Model Heterogeneity: PULP vs. Spatz Speed Ratio")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.tight_layout()
    save_fig(fig, "fig1_speed_ratio_mismatch")


def fig2_e2e_breakdown(data):
    models = [
        ("AutoEncoder", 1e3, "Cycles (×10³)"),
        ("DS-CNN", 1e6, "Cycles (×10⁶)"),
        ("Transformer", 1e6, "Cycles (×10⁶)"),
    ]
    configs = ["PULP-only", "Spatz-only", "Parallel 8:8", "Parallel 8:13"]
    cfg_labels = ["PULP\nonly", "Spatz\nonly", "Parallel\n8:8", "Parallel\n8:13"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35), sharex=False)

    for ax, (model, scale, ylabel) in zip(axes, models):
        p = data[(model, "PULP-only")]
        s = data[(model, "Spatz-only")]
        ideal_acc = (p["pulp_cycles"] * s["spatz_cycles"]) / (p["pulp_cycles"] + s["spatz_cycles"])
        ideal_e2e = (p["host_cycles"] + ideal_acc) / scale

        host_vals, acc_vals, gap_vals, totals = [], [], [], []
        for cfg in configs:
            r = data[(model, cfg)]
            h = r["host_cycles"] / scale
            g = r["gap_cycles"] / scale
            t = r["total_cycles"] / scale
            a = max(0.0, t - h - g)
            host_vals.append(h)
            acc_vals.append(a)
            gap_vals.append(g)
            totals.append(t)

        x = np.arange(len(configs))
        w = 0.58
        ax.bar(x, host_vals, width=w, color=C_SLATE, edgecolor="black", linewidth=0.5, label="Host ops (incl. slice/concat)")
        ax.bar(x, acc_vals, width=w, bottom=host_vals, color=C_TEAL, edgecolor="black", linewidth=0.5, label="Accelerator critical path")
        bottom2 = np.array(host_vals) + np.array(acc_vals)
        ax.bar(x, gap_vals, width=w, bottom=bottom2, color=C_GRAY, edgecolor="black", linewidth=0.5, label="Dispatch / sync gap")

        # For DS-CNN Spatz-only, annotate missing DW-Conv fallback
        ymax = max(totals) * 1.24
        if model == "DS-CNN":
            ymax = 11.8
            ax.annotate(
                "No DW-Conv\non Spatz\n(Host fallback)",
                xy=(1.28, totals[1] - 0.5),
                xytext=(2.35, 8.2),
                ha="center",
                fontsize=7.2,
                color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
            )

        ax.axhline(ideal_e2e, color=C_RED, linestyle="--", linewidth=1.2, label="Harmonic roofline (0 gap)")

        for i, t in enumerate(totals):
            fmt = f"{t:.0f}k" if scale == 1e3 else f"{t:.2f}M"
            ax.text(i, t + ymax * 0.02, fmt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(cfg_labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.set_title(model)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.07),
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "fig2_e2e_breakdown")


def fig3_load_imbalance_overlap(data):
    entries = [
        ("AutoEncoder\n(8:8)", "AutoEncoder", "Parallel 8:8", 1e3),
        ("AutoEncoder\n(8:13)", "AutoEncoder", "Parallel 8:13", 1e3),
        ("DS-CNN\n(8:8)", "DS-CNN", "Parallel 8:8", 1e6),
        ("DS-CNN\n(8:13)", "DS-CNN", "Parallel 8:13", 1e6),
        ("Transformer\n(8:8)", "Transformer", "Parallel 8:8", 1e6),
        ("Transformer\n(8:13)", "Transformer", "Parallel 8:13", 1e6),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    groups = [
        ("AutoEncoder", entries[0:2], "Cycles (×10³)"),
        ("DS-CNN", entries[2:4], "Cycles (×10⁶)"),
        ("Transformer", entries[4:6], "Cycles (×10⁶)"),
    ]

    for ax, (title, sub, ylabel) in zip(axes, groups):
        labels_x = [e[0].split("\n")[1] for e in sub]
        pulp_v = [data[(e[1], e[2])]["pulp_cycles"] / e[3] for e in sub]
        spatz_v = [data[(e[1], e[2])]["spatz_cycles"] / e[3] for e in sub]
        ovlp_v = [data[(e[1], e[2])]["overlap_12_cycles"] / e[3] for e in sub]

        x = np.arange(len(sub))
        w = 0.25
        b1 = ax.bar(x - w, pulp_v, width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label="PULP busy")
        b2 = ax.bar(x, spatz_v, width=w, color=C_ORANGE, edgecolor="black", linewidth=0.5, label="Spatz busy")
        b3 = ax.bar(x + w, ovlp_v, width=w, color=C_TEAL, edgecolor="black", linewidth=0.5, label="True overlap (PULP ∥ Spatz)")

        ymax = max(pulp_v + spatz_v) * 1.28
        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                fmt = f"{val:.0f}k" if sub[0][3] == 1e3 else f"{val:.2f}M"
                ax.text(bar.get_x() + bar.get_width() / 2, val + ymax * 0.02, fmt, ha="center", va="bottom", fontsize=7.0)

        # Annotate Spatz idle % relative to max(PULP, Spatz)
        for i, (pv, sv) in enumerate(zip(pulp_v, spatz_v)):
            idle_pct = max(0.0, (pv - sv) / pv * 100) if pv > sv else 0.0
            if idle_pct >= 5:
                ax.text(
                    i,
                    ymax * 0.90,
                    f"Spatz waits {idle_pct:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color=C_RED,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#FFF3F3", ec=C_RED, lw=0.6),
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels_x)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.07),
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig3_load_imbalance_overlap")


def main():
    data = load_data()
    fig1_speed_ratio_mismatch(data)
    fig2_e2e_breakdown(data)
    fig3_load_imbalance_overlap(data)


if __name__ == "__main__":
    main()
