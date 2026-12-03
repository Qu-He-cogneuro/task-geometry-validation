"""Reliability as a function of the number of repetitions, in a cross-block design.

Statistic: the discrimination index d = mean(diagonal) - mean(off-diagonal) of the
cross-half task correlation matrix. Across-task centring shifts same-task correlations, so
a same-task correlation below zero does not mean worse than chance; d is free of this
offset, because E[diag] = E[offdiag] under permutation of task labels. In simulation the
null is centred on 0 (sd 0.0014) and an injected shared signal is recovered (d = +0.082).

The halves are taken across blocks (n repetitions from TEST and n from TRAINING per task,
n = 1..4), not within TRAINING. Within a block, a task's two halves necessarily fall in
different runs, whereas two different tasks often share runs, and run-level nuisance then
inflates the off-diagonal. In sub-01 (n = 2 per half), off-diagonal pairs sharing 0, 1 or
2 runs correlate at -0.080, +0.180 and +0.460, and the diagonal (0 shared runs) at -0.084.
TEST and TRAINING are separate acquisitions, so no pair shares runs across them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402

SEED = 20260909
N_BOOT = 30
N_PERM_PER_BOOT = 20


def corr_matrix(A, B):
    An = A - A.mean(axis=1, keepdims=True)
    Bn = B - B.mean(axis=1, keepdims=True)
    An /= np.linalg.norm(An, axis=1, keepdims=True) + 1e-12
    Bn /= np.linalg.norm(Bn, axis=1, keepdims=True) + 1e-12
    return An @ Bn.T


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rng = np.random.default_rng(SEED)
    rows = []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
        meta = meta.reset_index(drop=True)
        te = meta[meta.split == "test"]
        tr = meta[meta.split == "training"]
        conds = sorted(set(te.condition) & set(tr.condition))
        reps_te = {c: te[te.condition == c].index.to_numpy() for c in conds}
        reps_tr = {c: tr[tr.condition == c].index.to_numpy() for c in conds}
        max_n = min(min(len(reps_te[c]) for c in conds), min(len(reps_tr[c]) for c in conds))
        print(
            f"  min reps/task: TEST={min(len(v) for v in reps_te.values())}, "
            f"TRAINING={min(len(v) for v in reps_tr.values())} -> n up to {max_n}"
        )

        for n in range(1, max_n + 1):
            diffs, sames, offs, nulls = [], [], [], []
            for _ in range(N_BOOT):
                usable = [c for c in conds if len(reps_te[c]) >= n and len(reps_tr[c]) >= n]
                A = np.zeros((len(usable), data.shape[1]))
                B = np.zeros((len(usable), data.shape[1]))
                for i, c in enumerate(usable):
                    pa = np.nanmean(data[rng.permutation(reps_te[c])[:n]], axis=0)
                    pb = np.nanmean(data[rng.permutation(reps_tr[c])[:n]], axis=0)
                    A[i] = pa - np.nanmean(pa)
                    B[i] = pb - np.nanmean(pb)
                A -= A.mean(axis=0, keepdims=True)
                B -= B.mean(axis=0, keepdims=True)
                R = corr_matrix(A, B)
                m = R.shape[0]
                eye = np.eye(m, dtype=bool)
                d, o = np.diag(R), R[~eye]
                sames.append(float(d.mean()))
                offs.append(float(o.mean()))
                diffs.append(float(d.mean() - o.mean()))
                for _ in range(N_PERM_PER_BOOT):
                    Rp = R[:, rng.permutation(m)]
                    nulls.append(float(np.diag(Rp).mean() - Rp[~eye].mean()))
            nulls = np.array(nulls)
            obs_d = float(np.mean(diffs))
            rows.append(
                dict(
                    subject=sub,
                    n_reps_per_side=n,
                    n_tasks_usable=len(usable),
                    same_task_r_mean=float(np.mean(sames)),
                    diff_task_r_mean=float(np.mean(offs)),
                    discrimination=obs_d,
                    discrimination_sd=float(np.std(diffs)),
                    null_mean=float(nulls.mean()),
                    null_95pct=float(np.percentile(nulls, 95)),
                    empirical_p=float((nulls >= obs_d).mean()),
                )
            )
        sr = [r for r in rows if r["subject"] == sub]
        print(
            "  discrimination d by n:",
            {r["n_reps_per_side"]: round(r["discrimination"], 4) for r in sr},
        )
        print(
            "  empirical p by n     :",
            {r["n_reps_per_side"]: round(r["empirical_p"], 4) for r in sr},
        )

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "core" / "reliability_vs_repetitions.tsv"
    df.to_csv(out, sep="\t", index=False)
    print("\n=== mean across subjects (CROSS-BLOCK, artifact-free) ===")
    print(
        df.groupby("n_reps_per_side")[
            ["same_task_r_mean", "diff_task_r_mean", "discrimination", "empirical_p"]
        ]
        .mean()
        .round(5)
        .to_string()
    )
    g = df.groupby("n_reps_per_side")["discrimination"].mean()
    if len(g) >= 2:
        print(
            f"\nd(n=1)={g.iloc[0]:.4f} -> d(n={g.index[-1]})={g.iloc[-1]:.4f} "
            f"({g.iloc[-1]/max(g.iloc[0],1e-9):.2f}x); still rising: {g.iloc[-1] > g.iloc[-2]}"
        )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
