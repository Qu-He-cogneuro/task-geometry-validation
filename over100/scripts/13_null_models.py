"""Null models for the stability of the leading subspace across TEST and TRAINING.

NULL A, task-correspondence shuffle: permutes task identity between blocks. It is
  informative for RSM reliability and identification, but leaves projector overlap
  unchanged, because the right singular vectors of X are invariant to permuting its rows;
  this is checked empirically.
NULL B, spectrum-matched random orientation: surrogates with the observed singular values
  and a uniformly random orientation, testing whether a steep spectrum alone makes
  subspaces easier to align.
NULL C, label shuffle within a block: permutes which repetition-level betas carry which
  task label, keeping the number of repetitions per pseudo-task. It removes task-specific
  signal and keeps spatial covariance, smoothness, global signal, run structure, noise
  level and the averaging and centring steps. scripts/25_run_balanced_null.py restricts the
  permutation to within runs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import build_split_patterns, pearson_rowwise  # noqa: E402
from dimensionality import basis_from  # noqa: E402
from subspaces import projector_overlap, right_basis_all, overlap_all_ranks  # noqa: E402

SEED = 20260909
RANKS = [1, 2, 3, 5, 10, 20]
N_PERM = 200
KMAX = max(RANKS)


def patterns_from_labels(data, meta, split, labels, conds):
    """Average rows per (pseudo-)label within one split, then center."""
    sel = meta["split"].to_numpy() == split
    rows = np.where(sel)[0]
    lab = labels[sel]
    M = np.zeros((len(conds), data.shape[1]))
    for i, c in enumerate(conds):
        idx = rows[lab == c]
        p = np.nanmean(data[idx], axis=0)
        M[i] = p - np.nanmean(p)
    return M - M.mean(axis=0, keepdims=True)


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rng = np.random.default_rng(SEED)
    rows = []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
        meta = meta.reset_index(drop=True)
        sp = build_split_patterns(data, meta, center_across_tasks=True)
        tc, Xte = sp["test"]
        rc, Xtr = sp["training"]
        conds = sorted(set(tc) & set(rc))
        Xte = Xte[[tc.index(c) for c in conds]]
        Xtr = Xtr[[rc.index(c) for c in conds]]
        n_vox = Xte.shape[1]
        labels_all = meta["condition"].to_numpy()

        obs = overlap_all_ranks(right_basis_all(Xte, KMAX), right_basis_all(Xtr, KMAX), RANKS)

        # ---- NULL A: verify permutation-invariance of the voxel-space basis ----
        perm = rng.permutation(len(conds))
        a_check = overlap_all_ranks(
            right_basis_all(Xte, KMAX), right_basis_all(Xtr[perm], KMAX), RANKS
        )

        # ---- NULL B: spectrum-matched, independent random orientations ----
        b_vals = {r: [] for r in RANKS}
        s_te = np.linalg.svd(Xte, compute_uv=False)
        s_tr = np.linalg.svd(Xtr, compute_uv=False)
        for _ in range(30):

            def surrogate(svals):
                k = len(svals)
                A = rng.standard_normal((n_vox, k))
                Q, _ = np.linalg.qr(A)  # random orthonormal voxel directions
                U = rng.standard_normal((k, k))
                Qu, _ = np.linalg.qr(U)
                return (Qu * svals) @ Q.T  # (k, n_vox) with the given spectrum

            Ste, Str = surrogate(s_te), surrogate(s_tr)
            ov_b = overlap_all_ranks(right_basis_all(Ste, KMAX), right_basis_all(Str, KMAX), RANKS)
            for r in RANKS:
                b_vals[r].append(ov_b[r])

        # ---- NULL C: label shuffle within split ----
        c_vals = {r: [] for r in RANKS}
        for _ in range(N_PERM):
            lab = labels_all.copy()
            for split in ["test", "training"]:
                m = meta["split"].to_numpy() == split
                lab[m] = rng.permutation(lab[m])
            Nte = patterns_from_labels(data, meta, "test", lab, conds)
            Ntr = patterns_from_labels(data, meta, "training", lab, conds)
            ov_c = overlap_all_ranks(right_basis_all(Nte, KMAX), right_basis_all(Ntr, KMAX), RANKS)
            for r in RANKS:
                c_vals[r].append(ov_c[r])

        for r in RANKS:
            cv = np.array(c_vals[r])
            bv = np.array(b_vals[r])
            rows.append(
                dict(
                    subject=sub,
                    rank=r,
                    observed_overlap=obs[r],
                    nullA_taskshuffle_overlap=a_check[r],
                    nullA_is_noop=bool(abs(a_check[r] - obs[r]) < 1e-9),
                    nullB_spectrum_mean=float(bv.mean()),
                    nullB_spectrum_95pct=float(np.percentile(bv, 95)),
                    nullC_labelshuffle_mean=float(cv.mean()),
                    nullC_labelshuffle_95pct=float(np.percentile(cv, 95)),
                    nullC_p=float((cv >= obs[r]).mean()),
                    obs_over_nullC=float(obs[r] / max(cv.mean(), 1e-12)),
                    random_null=r / n_vox,
                )
            )
        print(
            pd.DataFrame([x for x in rows if x["subject"] == sub])[
                ["rank", "observed_overlap", "nullC_labelshuffle_mean", "nullC_p"]
            ]
            .round(4)
            .to_string(index=False)
        )

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "core" / "null_results.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    print(f"\nSaved {out}")
    print("\n=== SUMMARY (mean across subjects) ===")
    print(
        df.groupby("rank")[
            [
                "observed_overlap",
                "nullB_spectrum_mean",
                "nullC_labelshuffle_mean",
                "nullC_p",
                "random_null",
            ]
        ]
        .mean()
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
