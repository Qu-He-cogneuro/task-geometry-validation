"""Representation matrices, spectral dimensionality and cross-validated reconstruction.

- X_test, X_training and X_all per participant (native space), raw and centred across
  tasks (see the centring notes in src/reliability.py);
- SVD spectrum, r50/r80/r90, participation ratio and entropy rank;
- cross-validated reconstruction F_cv(r): a basis fitted on one block is evaluated on the
  other (both directions), against a random-subspace null of matched rank.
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
from reliability import build_split_patterns  # noqa: E402
from dimensionality import spectral_summary, cv_reconstruction_curve  # noqa: E402
from nulls import random_orthonormal_overlap  # noqa: E402
from subspaces import projector_overlap  # noqa: E402
from dimensionality import basis_from  # noqa: E402
from plotting import plot_spectrum, plot_growth_curve, savefig  # noqa: E402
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
    print(f"Running dimensionality analysis for: {subjects}")

    fig_dir = ROOT / "figures" / "dimensionality"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results" / "dimensionality"
    results_dir.mkdir(parents=True, exist_ok=True)

    rank_metrics_rows = []
    cv_curve_rows = []
    ranks_to_test = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50]

    for sub in subjects:
        print(f"\n=== {sub} ===")
        mask_path = ensure_mask(sub, idx)
        data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)
        splits = build_split_patterns(data, meta, center_across_tasks=True)
        test_conds, X_test = splits["test"]
        train_conds, X_train = splits["training"]
        common = sorted(set(test_conds) & set(train_conds))
        ti = [test_conds.index(c) for c in common]
        tj = [train_conds.index(c) for c in common]
        X_test = X_test[ti]
        X_train = X_train[tj]
        X_all = (X_test + X_train) / 2  # simple full-data estimate, same task rows

        # in-sample spectral summary for each representation
        for label, X in [("test", X_test), ("training", X_train), ("all", X_all)]:
            summ = spectral_summary(X)
            rank_metrics_rows.append(
                {
                    "subject": sub,
                    "representation": label,
                    "n_tasks": summ["n_tasks"],
                    "n_voxels": summ["n_voxels"],
                    "r50": summ["r50"],
                    "r80": summ["r80"],
                    "r90": summ["r90"],
                    "participation_ratio": summ["participation_ratio"],
                    "entropy_effective_rank": summ["entropy_effective_rank"],
                }
            )
            if label == "all":
                plot_spectrum(
                    summ["eigenvalues"],
                    fig_dir / f"05_scree_{sub}.png",
                    title=f"{sub}: singular spectrum (X_all, task-centered)",
                )

        # cross-validated reconstruction, TEST<->TRAINING symmetric
        cv = cv_reconstruction_curve(X_train, X_test, ranks_to_test)
        n_voxels = X_train.shape[1]
        null_means, null_95 = [], []
        for r in ranks_to_test:
            null_overlap = random_orthonormal_overlap(n_voxels, r, n_reps=200)
            null_means.append(null_overlap.mean())
            null_95.append(np.percentile(null_overlap, 95))
        for i, r in enumerate(ranks_to_test):
            cv_curve_rows.append(
                {
                    "subject": sub,
                    "rank": r,
                    "f_cv": cv["f_cv"][i],
                    "f_train_to_test": cv["f_train_to_test"][i],
                    "f_test_to_train": cv["f_test_to_train"][i],
                    "null_subspace_overlap_mean": null_means[i],
                    "null_subspace_overlap_95pct": null_95[i],
                }
            )

        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.plot(ranks_to_test, cv["f_cv"], "o-", label="F_cv(r) (TEST<->TRAINING)")
        ax.set_xlabel("rank r")
        ax.set_ylabel("cross-validated reconstruction fraction")
        ax.set_title(f"{sub}: CV reconstruction dimensionality")
        ax.axhline(0, color="gray", lw=0.5)
        ax.legend()
        savefig(fig, fig_dir / f"06_cv_reconstruction_{sub}.png")

    rank_metrics = pd.DataFrame(rank_metrics_rows)
    rank_metrics.to_csv(results_dir / "rank_metrics.tsv", sep="\t", index=False)
    cv_curves = pd.DataFrame(cv_curve_rows)
    cv_curves.to_csv(results_dir / "cv_reconstruction_curves.tsv", sep="\t", index=False)

    print("\n" + rank_metrics.to_string())
    print(f"\nSaved rank_metrics.tsv and cv_reconstruction_curves.tsv to {results_dir}")
    return rank_metrics, cv_curves


if __name__ == "__main__":
    main()
