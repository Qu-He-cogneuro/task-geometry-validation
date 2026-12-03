"""
Generates FIG_D1-D5 for DMCC55B.
Categorical palette: blue #2a78d6, orange #eb6834, aqua #1baf7a,
yellow #eda100, magenta #e87ba4, green #008300, violet #4a3aa7, red #e34948.

Run after scripts/reliability/dmcc_pattern_and_rsm_reliability.py,
scripts/dimensionality/dmcc_dimensionality_and_distributed_geometry.py, and
scripts/nulls/dmcc_run_position_confound_test.py have produced results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/dmcc"
FIG = ROOT / "figures/dmcc"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#e3e3e3"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def savefig(fig, name, outdir):
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=300)
    fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)
    print(f"saved {name}")


def fig_d1_pattern_vs_geometry():
    pat = pd.read_csv(RES / "PATTERN_RELIABILITY.tsv", sep="\t")
    rsm = pd.read_csv(RES / "RSM_RELIABILITY_WITHIN_SUBJECT.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].hist(pat["same_condition_r"], bins=20, color=BLUE, edgecolor="white")
    axes[0].axvline(0, color=MUTED, lw=1)
    axes[0].set_xlabel("same-condition pattern r (split A vs B)")
    axes[0].set_ylabel("count (subject x condition)")
    axes[0].set_title("Pattern reliability")
    axes[1].scatter(rsm["raw_r"], rsm["run_controlled_r"], color=ORANGE, s=30)
    lims = [
        min(rsm["raw_r"].min(), rsm["run_controlled_r"].min()) - 0.05,
        max(rsm["raw_r"].max(), rsm["run_controlled_r"].max()) + 0.05,
    ]
    axes[1].plot(lims, lims, color=MUTED, lw=1, ls="--")
    axes[1].set_xlabel("raw RSM reliability r")
    axes[1].set_ylabel("same-task-controlled RSM reliability r")
    axes[1].set_title("RSM reliability: raw vs controlled")
    savefig(fig, "FIG_D1_pattern_vs_geometry", FIG)


def fig_d2_rsm_reliability():
    rsm = pd.read_csv(RES / "RSM_RELIABILITY_WITHIN_SUBJECT.tsv", sep="\t")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = np.argsort(rsm["run_controlled_r"].values)
    subs = rsm["subject"].values[order]
    vals = rsm["run_controlled_r"].values[order]
    null95 = rsm["null_within_task_perm_95pct"].values[order]
    y = np.arange(len(subs))
    ax.barh(y, vals, color=BLUE, height=0.6, label="run-controlled RSM reliability r")
    ax.scatter(null95, y, color=RED, marker="|", s=200, label="within-task-perm null 95th pct")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("sub-f", "") for s in subs], fontsize=7)
    ax.set_xlabel("Pearson r")
    ax.set_title(f"DMCC55B within-subject RSM reliability (N={len(subs)})")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    savefig(fig, "FIG_D2_RSM_reliability", FIG)


def fig_d3_dimensionality():
    fcv = pd.read_csv(RES / "DIMENSIONALITY_FCV.tsv", sep="\t")
    g = fcv.groupby("rank")["f_cv_mean"].agg(["mean", "std", "count"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(
        g.index, g["mean"], yerr=g["std"] / np.sqrt(g["count"]), color=BLUE, marker="o", capsize=3
    )
    ax.set_xlabel("rank r")
    ax.set_ylabel("F_cv(r) (cross-fitted)")
    ax.set_title(f"DMCC55B dimensionality (N={fcv['subject'].nunique()} subjects)")
    ax.set_xticks(sorted(fcv["rank"].unique()))
    savefig(fig, "FIG_D3_dimensionality", FIG)


def fig_d4_pc_ablation():
    pc = pd.read_csv(RES / "PC_ABLATION.tsv", sep="\t")
    g = pc.groupby("rank")[["full_r", "deflated_r", "restricted_r"]].agg(["mean", "std"])
    ranks = sorted(pc["rank"].unique())
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    full_mean = g[("full_r", "mean")].values
    defl_mean = g[("deflated_r", "mean")].values
    rest_mean = g[("restricted_r", "mean")].values
    ax.plot(ranks, full_mean, color=MUTED, ls="--", marker="o", label="full (no ablation)")
    ax.plot(ranks, defl_mean, color=BLUE, marker="o", label="top-k removed (deflated)")
    ax.plot(ranks, rest_mean, color=ORANGE, marker="o", label="top-k only (restricted)")
    ax.set_xlabel("k (leading PCs)")
    ax.set_ylabel("same-task-controlled RSM reliability r")
    ax.set_title(f"DMCC55B PC ablation (N={pc['subject'].nunique()} subjects)")
    ax.set_xticks(ranks)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, "FIG_D4_PC_ablation", FIG)


def fig_d5_cross_subject():
    loso = pd.read_csv(RES / "CROSS_SUBJECT_LOSO.tsv", sep="\t")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    data = [
        loso["cross_split_r_groupA_vs_heldB"],
        loso["cross_split_r_groupB_vs_heldA"],
        loso["same_split_negative_control_r"],
    ]
    bp = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.5,
        tick_labels=[
            "cross-split\n(A group->B held)",
            "cross-split\n(B group->A held)",
            "same-split\n(negative control)",
        ],
    )
    colors = [BLUE, BLUE, MUTED]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylabel("same-task-controlled RSM reliability r")
    ax.set_title(f"DMCC55B cross-subject LOSO (N={len(loso)} held-out subjects)")
    savefig(fig, "FIG_D5_cross_subject", FIG)


if __name__ == "__main__":
    fig_d1_pattern_vs_geometry()
    fig_d2_rsm_reliability()
    fig_d3_dimensionality()
    fig_d4_pc_ablation()
    fig_d5_cross_subject()
    print("All figures generated.")
