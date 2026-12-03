"""Is there a core rank at which the core is stable and the remaining periphery reproducible?

(A) Periphery reliability against core rank (r = 1..20), cross-fitted: each block is
    deflated by a basis estimated on the other block, so nothing is removed in-sample.
    Reported per rank: same-task periphery pattern reliability (median over tasks),
    periphery RSM reliability with a permutation p-value, and the core fraction.
(B) Reliability against the number of repetitions, from disjoint subsets of n repetitions
    (n = 1..4) within TRAINING. scripts/16_reliability_vs_reps.py explains why this
    within-block split is biased and uses a cross-block design instead.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import build_split_patterns, spearman_brown_ceiling  # noqa: E402
from subspaces import right_basis_all  # noqa: E402

SEED = 20260909
RANKS = list(range(1, 21))
N_PERM = 500
N_BOOT_REPS = 40


def rowwise_corr(A, B):
    An = A - A.mean(axis=1, keepdims=True)
    Bn = B - B.mean(axis=1, keepdims=True)
    num = np.sum(An * Bn, axis=1)
    den = np.linalg.norm(An, axis=1) * np.linalg.norm(Bn, axis=1)
    return num / (den + 1e-12)


def rsm_pair(A, B):
    def rsm(X):
        Xn = X - X.mean(axis=1, keepdims=True)
        Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)
        return Xn @ Xn.T

    Ra, Rb = rsm(A), rsm(B)
    iu = np.triu_indices(A.shape[0], k=1)
    return Ra, Rb, Ra[iu], Rb[iu]


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rng = np.random.default_rng(SEED)
    per_rows, rep_rows = [], []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
        meta = meta.reset_index(drop=True)
        sp = build_split_patterns(data, meta, center_across_tasks=True)
        tc, Xte = sp["test"]
        rc, Xtr = sp["training"]
        conds = sorted(set(tc) & set(rc))
        Xte = Xte[[tc.index(c) for c in conds]].astype(np.float64)
        Xtr = Xtr[[rc.index(c) for c in conds]].astype(np.float64)
        n_tasks = len(conds)

        V_te = right_basis_all(Xte, max(RANKS))
        V_tr = right_basis_all(Xtr, max(RANKS))
        iu = np.triu_indices(n_tasks, k=1)

        for r in RANKS:
            # cross-fitted deflation: each split deflated by the OTHER's basis
            Pte = Xte - (Xte @ V_tr[:r].T) @ V_tr[:r]
            Ptr = Xtr - (Xtr @ V_te[:r].T) @ V_te[:r]

            same_task = rowwise_corr(Pte, Ptr)
            Ra, Rb, va, vb = rsm_pair(Pte, Ptr)
            rsm_r = float(np.corrcoef(va, vb)[0, 1])
            null = np.empty(N_PERM)
            for i in range(N_PERM):
                p = rng.permutation(n_tasks)
                null[i] = np.corrcoef(Ra[np.ix_(p, p)][iu], vb)[0, 1]

            core_frac_te = float(np.sum(((Xte @ V_tr[:r].T) @ V_tr[:r]) ** 2) / np.sum(Xte**2))
            core_frac_tr = float(np.sum(((Xtr @ V_te[:r].T) @ V_te[:r]) ** 2) / np.sum(Xtr**2))

            per_rows.append(
                dict(
                    subject=sub,
                    core_rank=r,
                    periphery_same_task_r_median=float(np.median(same_task)),
                    periphery_rsm_r=rsm_r,
                    periphery_rsm_p=float((null >= rsm_r).mean()),
                    periphery_rsm_null95=float(np.percentile(null, 95)),
                    periphery_rsm_above_null=bool(rsm_r > np.percentile(null, 95)),
                    core_fraction_crossfit_test=core_frac_te,
                    core_fraction_crossfit_train=core_frac_tr,
                )
            )

        pr = pd.DataFrame([x for x in per_rows if x["subject"] == sub])
        print(
            "  periphery RSM r by rank:",
            {
                int(row.core_rank): round(row.periphery_rsm_r, 4)
                for row in pr.itertuples()
                if row.core_rank in (1, 5, 10, 20)
            },
            f"| above-null at {int(pr.periphery_rsm_above_null.sum())}/{len(pr)} ranks",
        )

        # ---------------- (B) reliability vs number of repetitions ----------------
        tr_meta = meta[meta.split == "training"]
        for n in [1, 2, 3, 4]:
            vals = []
            for _ in range(N_BOOT_REPS):
                A = np.zeros((n_tasks, data.shape[1]))
                B = np.zeros((n_tasks, data.shape[1]))
                ok = True
                for i, c in enumerate(conds):
                    rows = tr_meta[tr_meta.condition == c].index.to_numpy()
                    if len(rows) < 2 * n:
                        ok = False
                        break
                    pick = rng.permutation(rows)[: 2 * n]
                    pa = np.nanmean(data[pick[:n]], axis=0)
                    pb = np.nanmean(data[pick[n:]], axis=0)
                    A[i] = pa - np.nanmean(pa)
                    B[i] = pb - np.nanmean(pb)
                if not ok:
                    break
                A -= A.mean(axis=0, keepdims=True)
                B -= B.mean(axis=0, keepdims=True)
                vals.append(float(np.median(rowwise_corr(A, B))))
            if vals:
                m = float(np.mean(vals))
                rep_rows.append(
                    dict(
                        subject=sub,
                        n_reps_per_half=n,
                        same_task_r_median=m,
                        spearman_brown_full=spearman_brown_ceiling(m),
                        n_bootstraps=len(vals),
                    )
                )
        rr = pd.DataFrame([x for x in rep_rows if x["subject"] == sub])
        print(
            "  reliability vs n reps/half:",
            {int(row.n_reps_per_half): round(row.same_task_r_median, 4) for row in rr.itertuples()},
        )

    out = ROOT / "results" / "core"
    pd.DataFrame(per_rows).to_csv(out / "periphery_by_rank.tsv", sep="\t", index=False)
    pd.DataFrame(rep_rows).to_csv(out / "reliability_vs_repetitions.tsv", sep="\t", index=False)
    print(f"\nSaved periphery_by_rank.tsv and reliability_vs_repetitions.tsv to {out}")


if __name__ == "__main__":
    main()
