"""Reliability of task patterns and of the task-by-task geometry.

Implements:
  2C. test<->training same-task correlation + cross-task identification
      matrix (R_ij = corr(TEST pattern for task i, TRAINING pattern for
      task j)), diagonal-vs-off-diagonal test, top-1 identification
      accuracy, rank of correct match, permutation null.
  2D. RSM (representational similarity matrix) geometry reliability:
      correlation between TEST-derived and TRAINING-derived task x task
      similarity structure (upper triangles), Pearson + Spearman,
      permutation inference.
  2E. reliability-aware noise ceiling for individual task patterns.

All analyses operate per-subject in native space on mean-centered
(across voxels, per pattern) but NOT z-scored patterns by default --
magnitude is preserved. A pattern here = mean beta vector across a condition's
repetitions within one split (test or training).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RNG_SEED = 20260909  # deterministic seed for this project, recorded once here


def build_split_patterns(
    data: np.ndarray, meta: pd.DataFrame, center_across_tasks: bool = True
) -> dict[str, tuple[list[str], np.ndarray]]:
    """Average repetitions within each split, per condition.

    Returns {'test': (condition_names, pattern_matrix), 'training': (...)}
    pattern_matrix shape: (n_conditions, n_voxels).

    Two centering steps, both applied by default (the "task-centered
    pattern geometry" option, tested against the raw alternative):
      1. per-pattern voxel-mean-centering (removes each task pattern's own
         scalar offset).
      2. across-task (per-voxel, column-wise) centering within the split
         -- removes the shared "average task" spatial template (e.g. a
         generic engaged-task-vs-rest response common to most of the 103
         tasks) that would otherwise inflate ALL pairwise pattern
         correlations roughly equally and swamp task-specific structure.
         Standard practice in representational similarity analysis;
         controlled via center_across_tasks (set False to inspect the
         raw/uncentered geometry as a sensitivity check).
    """
    out = {}
    for split in ["test", "training"]:
        sub = meta[meta["split"] == split]
        conditions = sorted(sub["condition"].unique())
        mat = np.zeros((len(conditions), data.shape[1]), dtype=np.float64)
        for i, cond in enumerate(conditions):
            rows = sub[sub["condition"] == cond].index.to_numpy()
            pattern = np.nanmean(data[rows], axis=0)
            mat[i] = pattern - np.nanmean(pattern)  # per-pattern voxel-mean-centered
        if center_across_tasks:
            mat = mat - mat.mean(axis=0, keepdims=True)  # remove shared across-task template
        out[split] = (conditions, mat)
    return out


def pearson_rowwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Full pairwise Pearson correlation matrix between rows of A and B
    (both mean-centered already is fine, but this recenters per-row
    defensively), handling NaN voxels by pairwise-complete masking is
    NOT done here for speed -- inputs must already be NaN-free (masked
    to the analysis mask upstream)."""
    An = A - A.mean(axis=1, keepdims=True)
    Bn = B - B.mean(axis=1, keepdims=True)
    An = An / (np.linalg.norm(An, axis=1, keepdims=True) + 1e-12)
    Bn = Bn / (np.linalg.norm(Bn, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def identification_matrix(
    data: np.ndarray, meta: pd.DataFrame, center_across_tasks: bool = True
) -> dict:
    """Same-task correlations and cross-task identification (2C) for one subject.

    Returns dict with: conditions, R (n_cond x n_cond, rows=test,
    cols=training), diag (same-task r), off_diag_mean, top1_acc,
    mean_rank_of_correct (1=best), null_top1_acc (permutation), etc.
    """
    splits = build_split_patterns(data, meta, center_across_tasks=center_across_tasks)
    test_conds, test_mat = splits["test"]
    train_conds, train_mat = splits["training"]

    common = sorted(set(test_conds) & set(train_conds))
    ti = [test_conds.index(c) for c in common]
    tj = [train_conds.index(c) for c in common]
    test_mat = test_mat[ti]
    train_mat = train_mat[tj]

    R = pearson_rowwise(test_mat, train_mat)  # rows=test task i, cols=training task j
    n = R.shape[0]
    diag = np.diag(R)
    off_diag_vals = R[~np.eye(n, dtype=bool)]

    # top-1 identification: for each test row, is the max-correlation
    # training column the same (correct) task?
    pred = np.argmax(R, axis=1)
    correct = pred == np.arange(n)
    top1_acc = correct.mean()

    # rank of correct match (1 = best) per test row
    ranks = np.array(
        [(R[i] >= R[i, i]).sum() for i in range(n)]
    )  # number of training tasks with correlation >= the correct one

    rng = np.random.default_rng(RNG_SEED)
    n_perm = 2000
    perm_top1 = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        perm_top1[p] = (pred == perm).mean()  # chance under random correspondence

    return {
        "conditions": common,
        "R": R,
        "diag": diag,
        "off_diag_mean": off_diag_vals.mean(),
        "off_diag_std": off_diag_vals.std(),
        "top1_acc": top1_acc,
        "mean_rank_of_correct": ranks.mean(),
        "median_rank_of_correct": np.median(ranks),
        "n_tasks": n,
        "null_top1_mean": perm_top1.mean(),
        "null_top1_std": perm_top1.std(),
        "null_top1_95pct": np.percentile(perm_top1, 95),
    }


def rsm_reliability(data: np.ndarray, meta: pd.DataFrame, center_across_tasks: bool = True) -> dict:
    """Does the task x task similarity geometry replicate across the
    independent test/training splits (2D)?"""
    splits = build_split_patterns(data, meta, center_across_tasks=center_across_tasks)
    test_conds, test_mat = splits["test"]
    train_conds, train_mat = splits["training"]
    common = sorted(set(test_conds) & set(train_conds))
    ti = [test_conds.index(c) for c in common]
    tj = [train_conds.index(c) for c in common]
    test_mat = test_mat[ti]
    train_mat = train_mat[tj]

    rsm_test = pearson_rowwise(test_mat, test_mat)
    rsm_train = pearson_rowwise(train_mat, train_mat)

    n = len(common)
    iu = np.triu_indices(n, k=1)
    v_test = rsm_test[iu]
    v_train = rsm_train[iu]

    pearson_r = np.corrcoef(v_test, v_train)[0, 1]
    spearman_r, spearman_p = spearmanr(v_test, v_train)

    rng = np.random.default_rng(RNG_SEED + 1)
    n_perm = 2000
    null_pearson = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        rsm_train_perm = rsm_train[np.ix_(perm, perm)]
        null_pearson[p] = np.corrcoef(v_test, rsm_train_perm[iu])[0, 1]

    return {
        "conditions": common,
        "rsm_test": rsm_test,
        "rsm_train": rsm_train,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
        "null_pearson_mean": null_pearson.mean(),
        "null_pearson_std": null_pearson.std(),
        "null_pearson_95pct": np.percentile(null_pearson, 95),
        "empirical_p": (null_pearson >= pearson_r).mean(),
    }


def same_task_correlation_distribution(
    data: np.ndarray, meta: pd.DataFrame, center_across_tasks: bool = True
) -> pd.DataFrame:
    """Per-task TEST<->TRAINING pattern correlation (the diagonal of the
    identification matrix), plus a bootstrap CI via task resampling."""
    result = identification_matrix(data, meta, center_across_tasks=center_across_tasks)
    conditions, diag = result["conditions"], result["diag"]

    rng = np.random.default_rng(RNG_SEED + 2)
    n_boot = 5000
    n = len(diag)
    boot_medians = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(diag, size=n, replace=True)
        boot_medians[b] = np.median(sample)
    ci_lo, ci_hi = np.percentile(boot_medians, [2.5, 97.5])

    df = pd.DataFrame({"condition": conditions, "r_test_training": diag})
    df.attrs["median"] = float(np.median(diag))
    df.attrs["mean"] = float(np.mean(diag))
    df.attrs["ci_lo"] = float(ci_lo)
    df.attrs["ci_hi"] = float(ci_hi)
    df.attrs["frac_positive"] = float((diag > 0).mean())
    return df


def spearman_brown_ceiling(r_split_half: float) -> float:
    """Spearman-Brown correction: predicted reliability of the FULL
    (double-length) measurement given a split-half correlation computed
    from two half-length halves. r_full = 2r / (1+r)."""
    if r_split_half <= -1:
        return np.nan
    return float(2 * r_split_half / (1 + r_split_half))


def noise_ceiling_same_task(
    data: np.ndarray, meta: pd.DataFrame, center_across_tasks: bool = True
) -> dict:
    """Practical reliability/noise ceiling (2E) for individual task
    patterns, using the test/training split as one split-half estimate
    (test = 4 reps, training = 8 reps -- unequal, so also compute an
    odd/even TRAINING-only split, which is more balanced, as a second
    ceiling estimate) and reporting Spearman-Brown-corrected values.
    """
    same_task_df = same_task_correlation_distribution(
        data, meta, center_across_tasks=center_across_tasks
    )
    r_test_train = same_task_df["r_test_training"].to_numpy()
    sb_test_train = np.array([spearman_brown_ceiling(r) for r in r_test_train])

    # odd/even split within TRAINING runs only (more balanced repeat counts)
    train_meta = meta[meta["split"] == "training"].copy()
    train_meta = train_meta.sort_values(["condition", "run"])
    train_meta["half"] = train_meta.groupby("condition").cumcount() % 2
    conditions = sorted(train_meta["condition"].unique())
    half_a = np.zeros((len(conditions), data.shape[1]))
    half_b = np.zeros((len(conditions), data.shape[1]))
    for i, cond in enumerate(conditions):
        rows_a = train_meta[
            (train_meta.condition == cond) & (train_meta.half == 0)
        ].index.to_numpy()
        rows_b = train_meta[
            (train_meta.condition == cond) & (train_meta.half == 1)
        ].index.to_numpy()
        half_a[i] = np.nanmean(data[rows_a], axis=0) if len(rows_a) else np.nan
        half_b[i] = np.nanmean(data[rows_b], axis=0) if len(rows_b) else np.nan
    if center_across_tasks:
        half_a = half_a - np.nanmean(half_a, axis=0, keepdims=True)
        half_b = half_b - np.nanmean(half_b, axis=0, keepdims=True)
    r_odd_even = np.array(
        [
            np.corrcoef(half_a[i] - np.nanmean(half_a[i]), half_b[i] - np.nanmean(half_b[i]))[0, 1]
            for i in range(len(conditions))
        ]
    )
    sb_odd_even = np.array([spearman_brown_ceiling(r) for r in r_odd_even])

    return {
        "conditions_test_train": same_task_df["condition"].tolist(),
        "r_test_train": r_test_train,
        "sb_ceiling_test_train": sb_test_train,
        "conditions_odd_even": conditions,
        "r_odd_even": r_odd_even,
        "sb_ceiling_odd_even": sb_odd_even,
        "median_sb_ceiling_odd_even": float(np.nanmedian(sb_odd_even)),
        "median_r_odd_even": float(np.nanmedian(r_odd_even)),
    }
