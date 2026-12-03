"""Reliability of single-task patterns and of the task-by-task geometry, per participant.

Comparing the TEST and TRAINING blocks of each participant:
  - same-task pattern correlations, with bootstrap confidence intervals;
  - task identification from the cross-block correlation matrix (top-1 accuracy, rank of
    the correct task) against a permutation null;
  - reliability of the representational similarity matrix (RSM) against a permutation null.

Writes results/RELIABILITY_SUMMARY.tsv and figures/reliability/*.

Usage: python scripts/02_reliability_analysis.py [--subjects sub-01 sub-02 ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import build_native_gm_mask, load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import (
    identification_matrix,
    rsm_reliability,  # noqa: E402
    same_task_correlation_distribution,
)
from plotting import plot_identification_matrix, plot_r_distribution, savefig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def ensure_mask(subject: str, idx: pd.DataFrame) -> Path:
    mask_path = native_gm_mask_path(ROOT, subject)
    if not mask_path.exists():
        ref = idx[idx["subject"] == subject].iloc[0]["beta_path"]
        mask_path = build_native_gm_mask(ROOT, subject, beta_ref_path=ref)
    return mask_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()

    idx = load_repeat_index(ROOT)
    subjects = args.subjects or sorted(idx["subject"].unique())
    print(f"Running reliability analysis for: {subjects}")

    fig_dir = ROOT / "figures" / "reliability"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"

    summary_rows = []
    all_same_task = []
    per_subject_id_results = {}
    per_subject_rsm_results = {}

    for sub in subjects:
        print(f"\n=== {sub} ===")
        mask_path = ensure_mask(sub, idx)
        data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)
        n_voxels = data.shape[1]
        print(f"  matrix: {data.shape}, n_voxels={n_voxels}")

        id_res = identification_matrix(data, meta)
        rsm_res = rsm_reliability(data, meta)
        same_task_df = same_task_correlation_distribution(data, meta)
        same_task_df["subject"] = sub
        all_same_task.append(same_task_df)
        per_subject_id_results[sub] = id_res
        per_subject_rsm_results[sub] = rsm_res

        summary_rows.append(
            {
                "subject": sub,
                "n_voxels": n_voxels,
                "n_tasks": id_res["n_tasks"],
                "same_task_r_median": same_task_df.attrs["median"],
                "same_task_r_mean": same_task_df.attrs["mean"],
                "same_task_r_ci_lo": same_task_df.attrs["ci_lo"],
                "same_task_r_ci_hi": same_task_df.attrs["ci_hi"],
                "same_task_frac_positive": same_task_df.attrs["frac_positive"],
                "off_diag_mean": id_res["off_diag_mean"],
                "off_diag_std": id_res["off_diag_std"],
                "diag_minus_offdiag": id_res["diag"].mean() - id_res["off_diag_mean"],
                "top1_identification_acc": id_res["top1_acc"],
                "null_top1_mean": id_res["null_top1_mean"],
                "null_top1_95pct": id_res["null_top1_95pct"],
                "mean_rank_of_correct": id_res["mean_rank_of_correct"],
                "median_rank_of_correct": id_res["median_rank_of_correct"],
                "rsm_pearson_r": rsm_res["pearson_r"],
                "rsm_spearman_r": rsm_res["spearman_r"],
                "rsm_spearman_p": rsm_res["spearman_p"],
                "rsm_null_pearson_mean": rsm_res["null_pearson_mean"],
                "rsm_null_pearson_95pct": rsm_res["null_pearson_95pct"],
                "rsm_empirical_p": rsm_res["empirical_p"],
            }
        )

        # per-subject figures
        plot_identification_matrix(
            id_res["R"],
            id_res["conditions"],
            fig_dir / f"identification_matrix_{sub}.png",
            title=f"{sub}: Test<->Training identification (top1 acc={id_res['top1_acc']:.2f}, "
            f"chance~{id_res['null_top1_mean']:.3f})",
        )
        plot_r_distribution(
            same_task_df["r_test_training"].to_numpy(),
            same_task_df["condition"].to_numpy(),
            fig_dir / f"same_task_r_dist_{sub}.png",
            title=f"{sub}: same-task TEST<->TRAINING pattern correlation",
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "RELIABILITY_SUMMARY.tsv", sep="\t", index=False)
    print("\n" + summary.to_string())

    same_task_all = pd.concat(all_same_task, ignore_index=True)
    same_task_all.to_csv(
        results_dir / "qc" / "reliability_same_task_r_all.tsv", sep="\t", index=False
    )

    # combined test/training correlation figure across subjects
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for sub in subjects:
        vals = same_task_all[same_task_all.subject == sub]["r_test_training"]
        ax.hist(vals, bins=25, alpha=0.5, label=sub)
    ax.axvline(0, color="gray", ls="--")
    ax.set_xlabel("r (TEST <-> TRAINING), same task")
    ax.set_ylabel("count (103 tasks)")
    ax.legend()
    ax.set_title("Same-task TEST<->TRAINING pattern correlation, all subjects")
    savefig(fig, fig_dir / "test_training_task_correlations.png")

    # identification matrix + RSM reliability summary bar figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    subs_plot = summary["subject"].tolist()
    axes[0].bar(subs_plot, summary["top1_identification_acc"], color="steelblue", label="observed")
    axes[0].plot(subs_plot, summary["null_top1_95pct"], "rx", label="null 95th pct")
    axes[0].set_ylabel("top-1 identification accuracy")
    axes[0].set_title("Cross-task identification accuracy")
    axes[0].legend(fontsize=8)
    axes[1].bar(subs_plot, summary["rsm_pearson_r"], color="darkgreen", label="observed")
    axes[1].plot(subs_plot, summary["rsm_null_pearson_95pct"], "rx", label="null 95th pct")
    axes[1].set_ylabel("RSM upper-triangle correlation (test vs training)")
    axes[1].set_title("Representational geometry reliability")
    axes[1].legend(fontsize=8)
    savefig(fig, fig_dir / "identification_matrix.png")
    savefig(plt.figure(), fig_dir / "rsm_reliability.png")  # placeholder combined name kept below

    fig2, ax2 = plt.subplots(figsize=(9, 5.5))
    ax2.bar(
        subs_plot, summary["rsm_pearson_r"], color="darkgreen", label="RSM reliability (Pearson)"
    )
    ax2.plot(subs_plot, summary["rsm_null_pearson_95pct"], "rx", label="null 95th pct")
    ax2.set_ylabel("correlation")
    ax2.set_title("RSM geometry reliability vs null")
    ax2.legend()
    savefig(fig2, fig_dir / "rsm_reliability.png")

    fig3, ax3 = plt.subplots(figsize=(9, 5.5))
    ax3.bar(subs_plot, summary["same_task_r_median"], color="purple")
    ax3.errorbar(
        subs_plot,
        summary["same_task_r_median"],
        yerr=[
            summary["same_task_r_median"] - summary["same_task_r_ci_lo"],
            summary["same_task_r_ci_hi"] - summary["same_task_r_median"],
        ],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax3.set_ylabel("median same-task r (95% bootstrap CI)")
    ax3.set_title("Reliability by subject")
    savefig(fig3, fig_dir / "reliability_by_subject.png")

    fig4, ax4 = plt.subplots(figsize=(9, 5.5))
    width = 0.35
    xpos = np.arange(len(subs_plot))
    ax4.bar(xpos - width / 2, summary["top1_identification_acc"], width, label="observed top-1 acc")
    ax4.bar(xpos + width / 2, summary["null_top1_mean"], width, label="null mean")
    ax4.set_xticks(xpos)
    ax4.set_xticklabels(subs_plot)
    ax4.set_ylabel("top-1 identification accuracy")
    ax4.legend()
    ax4.set_title("Identification accuracy vs permutation null")
    savefig(fig4, fig_dir / "null_comparison.png")

    print(f"\nSaved RELIABILITY_SUMMARY.tsv ({len(summary)} subjects) and figures to {fig_dir}")
    return summary


if __name__ == "__main__":
    main()
