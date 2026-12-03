"""Unequal repetition counts in the TRAINING block (5 to 8 per task; results/data_checks.tsv, I08b).

Tasks averaged over fewer repetitions have more residual noise (variance ~ sigma^2 / n), so
unequal n creates a per-task reliability gradient shared by any two analyses of the same
block, a possible source of spurious structure.
  R1  how the TRAINING maps were built (all available repetitions?)
  R2  distribution of n_train, and whether it is confounded with task family
  R3  correlation of n_train with pattern norm, per-task reliability, RSM row mean and
      periphery reliability
  R4  sensitivity analysis: TRAINING rebuilt from exactly 5 repetitions per task (the
      common minimum) over many deterministic resamples, with the main statistics
      recomputed. The primary analysis keeps all repetitions.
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
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_RESAMPLE = 50
N_PERM = 5000
OUT = ROOT / "results"


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def prep(M):
    M = M - M.mean(axis=1, keepdims=True)
    return M - M.mean(axis=0, keepdims=True)


def unit(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


def rsm_of(M):
    U = unit(prep(M))
    return U @ U.T


def top_basis(X, k):
    G = X @ X.T
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][:k]
    V = (U[:, o] / np.sqrt(np.maximum(w[o], 1e-24))).T @ X
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-24)


idx = load_repeat_index(ROOT)
task = idx[idx.is_task]
d1 = task[task.subject == "sub-01"]
conds = sorted(d1.condition.unique())
n = len(conds)
iu = np.triu_indices(n, k=1)

# ---------------------------------------------------------------- R1 / R2
tr1 = d1[d1.split == "training"]
n_train = np.array([int((tr1.condition == c).sum()) for c in conds], float)
fam = {c: d1.task_family[d1.condition == c].iloc[0] for c in conds}
print("=" * 72)
print("R1/R2  TRAINING REPETITION STRUCTURE")
print("=" * 72)
print(
    f"  n per task: min {int(n_train.min())}, max {int(n_train.max())}, "
    f"mean {n_train.mean():.2f}, total {int(n_train.sum())}"
)
print("  distribution:", pd.Series(n_train.astype(int)).value_counts().sort_index().to_dict())
same = np.array([[1.0 if fam[a] == fam[b] else 0.0 for b in conds] for a in conds])
print(
    f"  identical across all 6 subjects: "
    f"{all((task[(task.subject==s)&(task.split=='training')].condition.value_counts()[conds].to_numpy()==n_train).all() for s in SUBJECTS)}"
)
famdf = pd.DataFrame({"family": [fam[c] for c in conds], "n": n_train})
g = famdf.groupby("family").n.agg(["mean", "size"]).sort_values("mean")
print("\n  mean n_train by task family (is n confounded with content?):")
print(g.round(2).to_string())
# one-way F-test across families
grand = n_train.mean()
ssb = sum(len(v) * (v.mean() - grand) ** 2 for _, v in famdf.groupby("family").n)
ssw = sum(((v - v.mean()) ** 2).sum() for _, v in famdf.groupby("family").n)
k = famdf.family.nunique()
F = (ssb / (k - 1)) / (ssw / (n - k))
print(f"  one-way F across {k} families = {F:.3f} " f"(eta^2 = {ssb/(ssb+ssw):.3f})")

# ---------------------------------------------------------------- R3
print()
print("=" * 72)
print("R3  IS n_train CONFOUNDED WITH THE MEASURES WE REPORT?")
print("=" * 72)
rows_r3, rows_r4 = [], []
CACHE = ROOT / "data" / "interim" / "rsm_cache"

for s in SUBJECTS:
    rng = np.random.default_rng(SEED)
    data, meta = load_subject_matrix(ROOT, s, idx, native_gm_mask_path(ROOT, s))
    meta = meta.reset_index(drop=True)
    data = data.astype(np.float64)
    te = meta[meta.split == "test"]
    tr = meta[meta.split == "training"]
    rows_te = {c: te.index[te.condition == c].to_numpy() for c in conds}
    rows_tr = {c: tr.index[tr.condition == c].to_numpy() for c in conds}

    Mte = prep(np.array([data[rows_te[c]].mean(axis=0) for c in conds]))
    Mtr_all = prep(np.array([data[rows_tr[c]].mean(axis=0) for c in conds]))

    Rte, Rtr = rsm_of(Mte), rsm_of(Mtr_all)
    raw_r = float(np.corrcoef(Rte[iu], Rtr[iu])[0, 1])

    # per-task quantities
    norm_tr = np.linalg.norm(Mtr_all, axis=1)
    Ucross = unit(Mte) @ unit(Mtr_all).T
    same_task_r = np.diag(Ucross)
    off = ~np.eye(n, dtype=bool)
    rsm_rowmean = np.array([Rtr[i][off[i]].mean() for i in range(n)])
    # periphery: residual after removing a cross-fitted rank-5 core
    V5 = top_basis(Mte, 5)
    per_tr = Mtr_all - (Mtr_all @ V5.T) @ V5
    per_norm = np.linalg.norm(per_tr, axis=1)

    for label, v in [
        ("pattern_norm_training", norm_tr),
        ("same_task_reliability", same_task_r),
        ("rsm_row_mean_training", rsm_rowmean),
        ("periphery_norm_training", per_norm),
    ]:
        rows_r3.append(
            dict(subject=s, measure=label, corr_with_n_train=float(np.corrcoef(n_train, v)[0, 1]))
        )

    # ---------------------------------------------------------------- R4
    rs, ident, disc = [], [], []
    for _ in range(N_RESAMPLE):
        Mb = prep(np.array([data[rng.permutation(rows_tr[c])[:5]].mean(axis=0) for c in conds]))
        Rb = rsm_of(Mb)
        rs.append(float(np.corrcoef(Rte[iu], Rb[iu])[0, 1]))
        Rc = unit(Mte) @ unit(Mb).T
        ident.append(float((np.argmax(Rc, axis=1) == np.arange(n)).mean()))
        disc.append(float(np.diag(Rc).mean() - Rc[~np.eye(n, dtype=bool)].mean()))
    bal_r = float(np.mean(rs))
    A = np.zeros((n, n))
    A[iu] = Rte[iu]
    A += A.T
    Mb_last = Rb
    null = np.array(
        [
            np.corrcoef(A[np.ix_(p, p)][iu], Mb_last[iu])[0, 1]
            for p in (rng.permutation(n) for _ in range(N_PERM))
        ]
    )
    raw_ident = float((np.argmax(Ucross, axis=1) == np.arange(n)).mean())
    raw_disc = float(same_task_r.mean() - Ucross[off].mean())
    rows_r4.append(
        dict(
            subject=s,
            rsm_r_all_reps=raw_r,
            rsm_r_balanced5=bal_r,
            rsm_r_balanced5_sd=float(np.std(rs)),
            rsm_p_balanced5=emp_p(null, bal_r),
            ident_all_reps=raw_ident,
            ident_balanced5=float(np.mean(ident)),
            disc_all_reps=raw_disc,
            disc_balanced5=float(np.mean(disc)),
            n_resample=N_RESAMPLE,
        )
    )
    print(
        f"  {s}: RSM all-reps {raw_r:.4f} -> balanced-5 {bal_r:.4f} "
        f"(sd {np.std(rs):.4f}, p {emp_p(null, bal_r):.4f}) | "
        f"disc {raw_disc:.4f} -> {np.mean(disc):.4f}"
    )
    del data

R3 = pd.DataFrame(rows_r3)
R4 = pd.DataFrame(rows_r4)
R3.to_csv(OUT / "core/repetition_imbalance_correlations.tsv", sep="\t", index=False)
R4.to_csv(OUT / "core/repetition_imbalance_sensitivity.tsv", sep="\t", index=False)

print("\n  --- R3 summary: corr(n_train, measure), mean across subjects ---")
print(R3.groupby("measure").corr_with_n_train.agg(["mean", "min", "max"]).round(4).to_string())

print("\n  --- R4 summary: all-repetitions vs balanced-5 ---")
print(
    f"  RSM r          : {R4.rsm_r_all_reps.mean():.4f} -> {R4.rsm_r_balanced5.mean():.4f}"
    f"   ({(R4.rsm_p_balanced5 < .05).sum()}/6 significant when balanced)"
)
print(f"  identification : {R4.ident_all_reps.mean():.4f} -> {R4.ident_balanced5.mean():.4f}")
print(f"  discrimination : {R4.disc_all_reps.mean():.4f} -> {R4.disc_balanced5.mean():.4f}")
print(f"\nSaved sensitivity tables to {OUT/'core'}")
