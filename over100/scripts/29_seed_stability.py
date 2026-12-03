"""Stability of the stochastic analyses across seeds and resampling depth.

  (a) run-balanced NULL C inference (2000 permutations);
  (b) repetition scaling d, which varies between runs at 30 bootstrap draws (per-participant
      relative differences of up to 113%).
Both are rerun under three deterministic seeds, and (b) also with 500 bootstrap draws.
Everything uses the cached repetition-level Gram matrices (see scripts/25_run_balanced_null.py).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402

SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
SEEDS = [20260909, 12345, 987654321]
RANKS = [1, 2, 3, 5, 10, 20]
KMAX = 20
N_PERM = 2000
N_BOOT = 500
GCACHE = ROOT / "data" / "interim" / "gram_cache"
GCACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "results"


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def avg_op(labels, conds, n_rows):
    A = np.zeros((len(conds), n_rows))
    pos = {c: i for i, c in enumerate(conds)}
    for j, lab in enumerate(labels):
        A[pos[lab], j] = 1.0
    A /= np.maximum(A.sum(axis=1, keepdims=True), 1)
    return A - A.mean(axis=0, keepdims=True)


def overlap_rsm(Ae, At, K_ee, K_tt, K_et):
    Ge, Gt, Get = Ae @ K_ee @ Ae.T, At @ K_tt @ At.T, Ae @ K_et @ At.T
    de, dt = np.sqrt(np.maximum(np.diag(Ge), 1e-24)), np.sqrt(np.maximum(np.diag(Gt), 1e-24))
    iu = np.triu_indices(Ge.shape[0], k=1)
    rsm_r = float(np.corrcoef((Ge / np.outer(de, de))[iu], (Gt / np.outer(dt, dt))[iu])[0, 1])

    def eig(G):
        w, U = np.linalg.eigh(G)
        o = np.argsort(w)[::-1][:KMAX]
        return w[o], U[:, o]

    we, Ue = eig(Ge)
    wt, Ut = eig(Gt)
    M = (Ue / np.sqrt(np.maximum(we, 1e-24))).T @ Get @ (Ut / np.sqrt(np.maximum(wt, 1e-24)))
    cs = np.cumsum(np.cumsum(M**2, axis=0), axis=1)
    return {r: float(cs[r - 1, r - 1] / r) for r in RANKS}, rsm_r


def disc_from_grams(sel_e, sel_t, conds, K_ee, K_tt, K_et):
    """Discrimination d for a chosen repetition subset, via Grams."""
    ne, nt = K_ee.shape[0], K_tt.shape[0]
    Ae = np.zeros((len(conds), ne))
    At = np.zeros((len(conds), nt))
    for i in range(len(conds)):
        Ae[i, sel_e[i]] = 1.0 / len(sel_e[i])
        At[i, sel_t[i]] = 1.0 / len(sel_t[i])
    Ae -= Ae.mean(axis=0, keepdims=True)
    At -= At.mean(axis=0, keepdims=True)
    Ge, Gt, Get = Ae @ K_ee @ Ae.T, At @ K_tt @ At.T, Ae @ K_et @ At.T
    de, dt = np.sqrt(np.maximum(np.diag(Ge), 1e-24)), np.sqrt(np.maximum(np.diag(Gt), 1e-24))
    R = Get / np.outer(de, dt)
    e = np.eye(len(conds), dtype=bool)
    return float(np.diag(R).mean() - R[~e].mean())


rows_null, rows_rep = [], []
idx = load_repeat_index(ROOT)

for sub in SUBJECTS:
    t0 = time.time()
    gf = GCACHE / f"{sub}_grams.npz"
    if gf.exists():
        z = np.load(gf, allow_pickle=True)
        K_ee, K_tt, K_et = z["K_ee"], z["K_tt"], z["K_et"]
        lab_e, lab_t = z["lab_e"], z["lab_t"]
        run_e, run_t = z["run_e"], z["run_t"]
    else:
        data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
        meta = meta.reset_index(drop=True)
        data = data.astype(np.float64)
        data -= data.mean(axis=1, keepdims=True)
        ie = (meta.split == "test").to_numpy()
        it = (meta.split == "training").to_numpy()
        De, Dt = data[ie], data[it]
        K_ee, K_tt, K_et = De @ De.T, Dt @ Dt.T, De @ Dt.T
        lab_e = meta.condition.to_numpy()[ie]
        lab_t = meta.condition.to_numpy()[it]
        run_e = meta.run.to_numpy()[ie]
        run_t = meta.run.to_numpy()[it]
        np.savez(
            gf, K_ee=K_ee, K_tt=K_tt, K_et=K_et, lab_e=lab_e, lab_t=lab_t, run_e=run_e, run_t=run_t
        )
        del data, De, Dt
    conds = sorted(set(lab_e) & set(lab_t))
    obs_ov, obs_rsm = overlap_rsm(
        avg_op(lab_e, conds, len(lab_e)), avg_op(lab_t, conds, len(lab_t)), K_ee, K_tt, K_et
    )

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        nv = {r: [] for r in RANKS}
        nr = []
        for _ in range(N_PERM):
            pe, pt = lab_e.copy(), lab_t.copy()
            for rr in np.unique(run_e):
                m = run_e == rr
                pe[m] = rng.permutation(pe[m])
            for rr in np.unique(run_t):
                m = run_t == rr
                pt[m] = rng.permutation(pt[m])
            ov, rs = overlap_rsm(
                avg_op(pe, conds, len(pe)), avg_op(pt, conds, len(pt)), K_ee, K_tt, K_et
            )
            for r in RANKS:
                nv[r].append(ov[r])
            nr.append(rs)
        for r in RANKS:
            rows_null.append(
                dict(
                    subject=sub,
                    seed=seed,
                    rank=r,
                    observed=obs_ov[r],
                    p_runbal=emp_p(nv[r], obs_ov[r]),
                )
            )
        rows_null.append(
            dict(subject=sub, seed=seed, rank=-1, observed=obs_rsm, p_runbal=emp_p(nr, obs_rsm))
        )

        # repetition scaling, 500 bootstraps
        rep_e = {c: np.where(lab_e == c)[0] for c in conds}
        rep_t = {c: np.where(lab_t == c)[0] for c in conds}
        for n in [1, 2, 3, 4]:
            ds = []
            for _ in range(N_BOOT):
                se = [rng.permutation(rep_e[c])[:n] for c in conds]
                st = [rng.permutation(rep_t[c])[:n] for c in conds]
                ds.append(disc_from_grams(se, st, conds, K_ee, K_tt, K_et))
            rows_rep.append(
                dict(
                    subject=sub,
                    seed=seed,
                    n_reps_per_side=n,
                    d_mean=float(np.mean(ds)),
                    d_sd=float(np.std(ds)),
                    d_ci_lo=float(np.percentile(ds, 2.5)),
                    d_ci_hi=float(np.percentile(ds, 97.5)),
                    n_boot=N_BOOT,
                )
            )
    print(f"  {sub} done [{time.time()-t0:.0f}s]")

dn = pd.DataFrame(rows_null)
dr = pd.DataFrame(rows_rep)
dn.to_csv(OUT / "core/seed_stability_null.tsv", sep="\t", index=False)
dr.to_csv(OUT / "core/seed_stability_repetition.tsv", sep="\t", index=False)

print("\n=== SEED STABILITY: run-balanced NULL C, subjects with p<.05 ===")
piv = (
    dn[dn["rank"] > 0]
    .groupby(["rank", "seed"])
    .p_runbal.apply(lambda s: int((s < 0.05).sum()))
    .unstack()
)
print(piv.to_string())
print("\n=== SEED STABILITY: RSM vs run-balanced null, subjects with p<.05 ===")
print(
    dn[dn["rank"] == -1].groupby("seed").p_runbal.apply(lambda s: int((s < 0.05).sum())).to_string()
)

print("\n=== REPETITION SCALING, 500 bootstraps, group mean by seed ===")
g = dr.groupby(["n_reps_per_side", "seed"]).d_mean.mean().unstack()
print(g.round(5).to_string())
print("\nper-subject monotonicity (seed-averaged):")
m = dr.groupby(["subject", "n_reps_per_side"]).d_mean.mean().unstack()
print(m.round(4).to_string())
print(
    "monotonic increasing:",
    {s: bool(v) for s, v in (m.diff(axis=1).iloc[:, 1:] > 0).all(axis=1).items()},
)
print(f"\nSaved stability tables to {OUT/'core'}")
