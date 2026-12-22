"""Generate the clean two-panel headline figure (`assets/headline_results.png`) from saved JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#16181d"
SUB = "#5b616e"
BG = "#fcfcfb"
GRID = "#e6e7eb"

BLUE = "#2b6cb0"
CORAL = "#dd6b20"
TEAL = "#1f9d8b"
SLATE = "#718096"


def main():
    root = Path(__file__).resolve().parents[1]
    e1 = json.load(open(root / "results/exp1_goodhart_test.json"))
    e2 = json.load(open(root / "results/exp2_final_test.json"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": SUB,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": SUB,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), facecolor=BG)

    # ------------------------------------------------------------------ Panel 1: Goodhart & Anchoring
    ax1.set_facecolor(BG)
    mat = e1["matrix"]
    x = np.arange(3)
    w = 0.25
    labels = ["Latent L2\n(default)", "2D Probe\n(readout)", "Anchored\n(probe + 3·L2)"]
    keys = ["latent", "probe", "anchored"]

    # Plot 4 compact bars per objective or Weak vs Strong on Mixture + Near callout?
    # Cleanest & most intuitive: 2x2 grouped — Far (left pair) vs Near (right pair) for Weak & Strong!
    # Actually even clearer: show Mixture (bars) with Near & Far clearly visible, OR show Far & Near side-by-side!
    # Let's show Weak vs Strong on BOTH Near (circles/bars) and Far — actually grouped bars on Far + Near for Strong vs Weak!
    # Wait: 4 groups on x-axis: Far (Weak), Far (Strong), Near (Weak), Near (Strong) -> 3 bars each!
    xg = np.array([0.0, 1.05, 2.35, 3.40])
    group_labels = ["Far goals\nWeak 64×5", "Far goals\nStrong 300×30", "Near goals\nWeak 64×5", "Near goals\nStrong 300×30"]
    cells = [("weak", "far"), ("strong", "far"), ("weak", "near"), ("strong", "near")]
    colors = [SLATE, CORAL, TEAL]
    names = ["Latent L2", "2D Probe", "Anchored (λ=3)"]

    for j, (k, col, nm) in enumerate(zip(keys, colors, names)):
        vals = [100 * mat[b][k][f]["mean"] for b, f in cells]
        los = [100 * (mat[b][k][f]["mean"] - mat[b][k][f]["ci95"][0]) for b, f in cells]
        his = [100 * (mat[b][k][f]["ci95"][1] - mat[b][k][f]["mean"]) for b, f in cells]
        pos = xg + (j - 1) * w
        bars = ax1.bar(pos, vals, width=w * 0.92, color=col, edgecolor=BG, linewidth=0.8, label=nm, zorder=3)
        ax1.errorbar(pos, vals, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.2, zorder=4)
        for p_, v_, hi_ in zip(pos, vals, his):
            lbl = "100" if v_ >= 99.95 else f"{v_:.1f}"
            ax1.text(p_, v_ + hi_ + 1.5, lbl, ha="center", va="bottom", fontsize=7.0, color=INK, fontweight="bold" if k == "anchored" else "normal")

    # Subtle divider between Far and Near
    ax1.axvline(1.70, color=GRID, lw=1.2, ls="--", zorder=1)
    # Callout highlighting Goodhart drop on Strong Near
    p_st = 100 * mat["strong"]["probe"]["near"]["mean"]
    inter = 100 * e1["contrasts"]["goodhart_interaction_near"]["diff"]
    ax1.annotate(
        f"Goodhart drop: {inter:+.1f} pts vs L2\n(probe predicts 0.5 px; real miss 43 px)",
        xy=(3.40, p_st - 4.0),
        xytext=(2.62, 46),
        ha="center",
        fontsize=7.3,
        color="#9c4221",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#9c4221", lw=1.2, connectionstyle="arc3,rad=-0.22"),
        bbox=dict(boxstyle="round,pad=0.32", fc="#fff8f1", ec="#dd6b20", lw=0.9),
    )

    ax1.set_xticks(xg)
    ax1.set_xticklabels(group_labels, fontsize=8.3)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Episode Success (%)", fontweight="bold")
    ax1.set_title("1. Readout Exploitation & 1-Line Latent Anchoring\n(Standard TwoRoom, held-out seed 2026, n=200/family)", loc="left", fontsize=10, fontweight="bold", color=INK, pad=10)
    ax1.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.0, handlelength=1.2, columnspacing=1.0)
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # ------------------------------------------------------------------ Panel 2: Adaptation + Summed Cost
    ax2.set_facecolor(BG)
    arms = e2["arms"]
    stages = ["Frozen encoder\n(terminal cost)", "+ Matched adapt\n(terminal cost)", "+ Summed cost\n(0% latency cost)"]
    xs = np.arange(len(stages))
    w2 = 0.32

    b0_keys = ["frozen_B0_terminal", "adapted_B0_terminal", "adapted_B0_summed"]
    b3_keys = ["frozen_B3_terminal", "adapted_B3_terminal", "adapted_B3_summed"]

    for offset, keys_s, col, nm in [(-w2 / 2, b0_keys, BLUE, "B0 (context-blind)"), (w2 / 2, b3_keys, CORAL, "B3 (spatial context)")]:
        vals = [100 * arms[k]["mean"] for k in keys_s]
        los = [100 * (arms[k]["mean"] - arms[k]["ci95"][0]) for k in keys_s]
        his = [100 * (arms[k]["ci95"][1] - arms[k]["mean"]) for k in keys_s]
        pos = xs + offset
        ax2.bar(pos, vals, width=w2 * 0.92, color=col, edgecolor=BG, linewidth=0.8, label=nm, zorder=3)
        ax2.errorbar(pos, vals, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.6, zorder=4)
        for p_, v_, hi_ in zip(pos, vals, his):
            ax2.text(p_, v_ + hi_ + 1.5, f"{v_:.1f}%", ha="center", va="bottom", fontsize=8.0, color=INK, fontweight="bold" if nm.startswith("B3") else "normal")

    # Step-by-step gain annotations
    g_adapt = 100 * e2["contrasts"]["adapt_gain_B3"]["diff"]
    g_sum = 100 * e2["contrasts"]["summed_gain_B3"]["diff"]
    t_term = arms["adapted_B3_terminal"]["t_succ_median"]
    t_sum = arms["adapted_B3_summed"]["t_succ_median"]
    f_term = 100 * arms["adapted_B3_terminal"]["frac_target_room_fail"]
    f_sum = 100 * arms["adapted_B3_summed"]["frac_target_room_fail"]

    ax2.annotate(
        f"{g_adapt:+.1f} pts\n(representation)",
        xy=(1 + w2 / 2, 100 * arms["adapted_B3_terminal"]["mean"] + 8.5),
        xytext=(0.45, 73),
        ha="center",
        fontsize=7.8,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=SUB, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#f3f4f6", ec=SUB, lw=0.7),
    )
    ax2.annotate(
        f"{g_sum:+.1f} pts at 0% latency\ndeferral {f_term:.0f}%→{f_sum:.0f}% · {t_term:.0f}→{t_sum:.0f} steps",
        xy=(2 + w2 / 2, 100 * arms["adapted_B3_summed"]["mean"] + 9.5),
        xytext=(1.55, 89),
        ha="center",
        fontsize=7.6,
        color="#1a5e53",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2, connectionstyle="arc3,rad=-0.14"),
        bbox=dict(boxstyle="round,pad=0.32", fc="#e6f7f4", ec=TEAL, lw=0.9),
    )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Episode Success (%)", fontweight="bold")
    ax2.set_title("2. Representation Transfer & Summed-Cost MPC\n(Variable-Geometry TwoRoom, 63 unseen test layouts, n=504)", loc="left", fontsize=10, fontweight="bold", color=INK, pad=10)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.0, handlelength=1.2)
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(pad=1.6)
    out = root / "assets/headline_results.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=BG)
    print(f"Saved headline figure -> {out}")


if __name__ == "__main__":
    main()
