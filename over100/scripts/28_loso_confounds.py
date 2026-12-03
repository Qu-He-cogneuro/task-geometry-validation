"""Run-structure and motion confounds of the cross-participant (LOSO) result.

The task-to-run assignment is identical in all six participants (results/data_checks.tsv),
so run co-occurrence correlates at r = 1.000 between participants, and it predicts the
within-block RSM (r = 0.65 in TEST, 0.33 in TRAINING). Shared acquisition structure could
therefore produce cross-participant RSM correspondence without shared cognitive geometry.

Group and held-out data always come from different blocks, and the TEST and TRAINING run
designs are nearly independent (corr(Co_TEST, Co_TRAINING) = +0.031). This script partials
run structure and motion out of both RSMs before recomputing every fold, and runs the
same-block comparison to show the size of the confound where it is present.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from mni_data import build_common_mask, load_mni_matrices  # noqa: E402

SEED = 20260909
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_PERM = 5000
OUT = ROOT / "results"


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def rsm(M):
    M = M - M.mean(axis=1, keepdims=True)
    M = M - M.mean(axis=0, keepdims=True)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return Mn @ Mn.T


def residualise(v, D):
    D = np.column_stack([np.ones(len(v))] + list(D))
    beta, *_ = np.linalg.lstsq(D, v, rcond=None)
    return v - D @ beta


idx = load_repeat_index(ROOT)
t = idx[idx.is_task]
d1 = t[t.subject == "sub-01"]
conds = sorted(d1.condition.unique())
n = len(conds)
iu = np.triu_indices(n, k=1)


def cooc(split):
    dd = d1[d1.split == split]
    rs = {c: set(dd.run[dd.condition == c]) for c in conds}
    return np.array([[len(rs[a] & rs[b]) for b in conds] for a in conds], float)


Co = {"test": cooc("test"), "training": cooc("training")}
print(
    f"corr(Co_TEST, Co_TRAINING) = " f"{np.corrcoef(Co['test'][iu], Co['training'][iu])[0,1]:+.4f}"
)

# per-task motion, identical design so identical run sets; subject-specific FD
mot = {}
for s in SUBJECTS:
    mo = pd.read_csv(ROOT / f"results/qc/{s}_motion_summary.tsv", sep="\t")
    mo["blk"] = np.where(mo.run.str.startswith("test"), "test", "training")
    mo["rn"] = mo.run.str.extract(r"run-(\d+)").astype(int)
    fd = {(r.blk, r.rn): r.mean_fd_mm for r in mo.itertuples()}
    for split in ["test", "training"]:
        dd = d1[d1.split == split]
        v = np.array(
            [
                np.mean([fd.get((split, r), np.nan) for r in dd.run[dd.condition == c]])
                for c in conds
            ]
        )
        mot[(s, split)] = np.nan_to_num(v, nan=float(np.nanmean(v)))

mask_path = build_common_mask(SUBJECTS)
mats, conds_mni = load_mni_matrices(SUBJECTS, mask_path)
assert list(conds_mni) == conds, "condition ordering mismatch between native and MNI"
Rs = {k: rsm(v.astype(np.float64)) for k, v in mats.items()}

rows = []
rng = np.random.default_rng(SEED)

for held in SUBJECTS:
    others = [s for s in SUBJECTS if s != held]
    for gsplit in ["test", "training"]:
        esplit = "training" if gsplit == "test" else "test"
        for design, gs, es in [
            ("cross-block (as published)", gsplit, esplit),
            ("same-block (confound demo)", gsplit, gsplit),
        ]:
            Rg = np.mean([Rs[(s, gs)] for s in others], axis=0)
            Rh = Rs[(held, es)]
            vg, vh = Rg[iu], Rh[iu]
            base = float(np.corrcoef(vg, vh)[0, 1])

            def pm(v):
                return np.abs(v[:, None] - v[None, :])[iu], (v[:, None] * v[None, :])[iu]

            nuis_run = [Co[gs][iu], Co[es][iu]]
            mg = np.mean([mot[(s, gs)] for s in others], axis=0)
            nuis_mot = list(pm(mg)) + list(pm(mot[(held, es)]))

            for label, D in [
                ("raw", []),
                ("run_cooccurrence_controlled", nuis_run),
                ("run+motion_controlled", nuis_run + nuis_mot),
            ]:
                a, b = (residualise(vg, D), residualise(vh, D)) if D else (vg, vh)
                r = float(np.corrcoef(a, b)[0, 1])
                A = np.zeros((n, n))
                A[iu] = a
                A = A + A.T
                null = np.array(
                    [
                        np.corrcoef(A[np.ix_(p, p)][iu], b)[0, 1]
                        for p in (rng.permutation(n) for _ in range(N_PERM))
                    ]
                )
                rows.append(
                    dict(
                        held_out=held,
                        group_split=gs,
                        eval_split=es,
                        design=design,
                        control=label,
                        rsm_r=r,
                        raw_r=base,
                        pct_of_raw=100 * r / base if base else np.nan,
                        empirical_p=emp_p(null, r),
                        null_95pct=float(np.percentile(null, 95)),
                        n_perm=N_PERM,
                    )
                )
    print(f"  {held} done")

df = pd.DataFrame(rows)
df.to_csv(OUT / "cross_subject/loso_confounds.tsv", sep="\t", index=False)

print("\n=== LOSO: effect of controlling shared acquisition structure ===")
for design in df.design.unique():
    d = df[df.design == design]
    print(f"\n{design}")
    s = d.groupby("control").agg(
        mean_r=("rsm_r", "mean"),
        median_r=("rsm_r", "median"),
        pct_of_raw=("pct_of_raw", "mean"),
        n_sig=("empirical_p", lambda x: int((x < 0.05).sum())),
        n=("rsm_r", "size"),
    )
    print(s.round(4).to_string())
print(f"\nSaved {OUT/'cross_subject/loso_confounds.tsv'}")
