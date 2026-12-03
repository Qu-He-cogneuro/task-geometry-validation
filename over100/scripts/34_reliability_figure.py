"""Figure: RSM reliability before and after run-structure control.

Reads results/core/within_subject_run_controlled.tsv and
results/cross_subject/run_controlled_loso.tsv (written by scripts/32_run_controlled_rsm.py)
and writes figures/rsm_reliability_run_control.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, CONTROLLED, NULL, LINK = "#257de0", "#f47230", "#666666", "#c8c8c8"
TEXT, MUTED = "#191919", "#666666"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def draw(ax, x, raw, controlled, null95):
    for xi, a, b in zip(x, raw, controlled):
        ax.plot([xi, xi], [a, b], color=LINK, lw=1.5, zorder=1)
    ax.scatter(x, raw, s=55, color=RAW, edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(x, controlled, s=55, color=CONTROLLED, edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(x, null95, s=140, marker="_", color=NULL, linewidth=2, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylim(-0.005, 0.075)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def main():
    w = pd.read_csv(ROOT / "results/core/within_subject_run_controlled.tsv", sep="\t")
    loso = pd.read_csv(ROOT / "results/cross_subject/run_controlled_loso.tsv", sep="\t")
    subjects = sorted(w.subject.unique())
    raw = w[w.model == "raw"].set_index("subject").loc[subjects]
    run = w[w.model == "run"].set_index("subject").loc[subjects]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = range(len(subjects))
    draw(axes[0], x, raw.rsm_r, run.rsm_r, run.null_95pct)
    axes[0].set_xticks(list(x), subjects)
    axes[0].set_ylabel("Correlation between RSMs")
    axes[0].set_title("Within participants: TEST vs TRAINING block", loc="left", fontsize=10.5)

    offsets = {"test": -0.15, "training": 0.15}
    xs = [subjects.index(s) + offsets[g] for s, g in zip(loso.heldout_subject, loso.group_block)]
    draw(axes[1], xs, loso.raw_r, loso.run_controlled_r, loso.null_95pct)
    axes[1].set_xticks(list(x), subjects)
    axes[1].set_title(
        "Held-out participants: group RSM from the other block", loc="left", fontsize=10.5
    )
    axes[1].set_xlabel("Two folds per participant (group from TEST or from TRAINING)", color=MUTED)

    handles = [
        Line2D([], [], marker="o", ls="", color=RAW, markersize=7, label="Raw"),
        Line2D(
            [], [], marker="o", ls="", color=CONTROLLED, markersize=7, label="Run structure removed"
        ),
        Line2D(
            [],
            [],
            marker="_",
            ls="",
            color=NULL,
            markersize=12,
            markeredgewidth=2,
            label="Null, 95th percentile (run structure removed)",
        ),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / "figures" / "rsm_reliability_run_control.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
