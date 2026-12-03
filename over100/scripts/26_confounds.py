"""Design and covariate confounds of the TEST-TRAINING and cross-participant RSM correspondence.

Can acquisition and design structure, rather than task representation, explain it?
  F1  Run co-occurrence. Within a block, tasks i and j that appear in many of the same runs
      share run-level nuisance, which inflates RSM_ij. If co-occurrence is similar in TEST
      and TRAINING, it alone could create TEST-TRAINING RSM correspondence. Measured, then
      partialled out.
  F2  Additive task effects, RSM_ij ~ mu + a_i + a_j. A per-task term (amplitude, SNR,
      reliability) shared across blocks would produce correspondence that is not pairwise.
      Removed by fitting and subtracting the additive model.
  F3  Unequal repetition counts. TRAINING has 5-8 repetitions per task
      (results/data_checks.tsv, I08b); tasks with fewer repetitions are noisier.
  F4  Low-level task covariates: duration, number of events, pattern norm.
  F5  Head motion: per-task mean framewise displacement over the runs containing the task.
  F6  Block or temporal proximity: mean absolute difference in run index.

For each participant the RSM upper triangles are regressed on the nuisance set, and the
residual correlation is recomputed with a Mantel permutation null on the residualised
matrices. scripts/32_run_controlled_rsm.py residualises each block on its own run structure.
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

SEED = 20260909
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_PERM = 5000
OUT = ROOT / "results"
CACHE = ROOT / "data" / "interim" / "rsm_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def build(data, meta, split, conds):
    sub = meta[meta.split == split]
    M = np.zeros((len(conds), data.shape[1]))
    for i, c in enumerate(conds):
        M[i] = data[sub.index[sub.condition == c].to_numpy()].mean(axis=0)
    M -= M.mean(axis=1, keepdims=True)
    M -= M.mean(axis=0, keepdims=True)
    return M


def rsm(M):
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return Mn @ Mn.T


def additive_residual(R):
    """Remove mu + a_i + a_j from the off-diagonal of a symmetric matrix
    by alternating projection (Sinkhorn-style on the additive model)."""
    n = R.shape[0]
    off = ~np.eye(n, dtype=bool)
    X = R.copy().astype(float)
    X[~off] = np.nan
    for _ in range(200):
        rm = np.nanmean(X, axis=1, keepdims=True)
        X = X - (rm + rm.T) / 2
    X[~off] = 0.0
    return X


def upper(M):
    return M[np.triu_indices(M.shape[0], k=1)]


def residualise(v, D):
    """Residual of v after regressing on design D (columns), with intercept."""
    D = np.column_stack([np.ones(len(v))] + list(D))
    beta, *_ = np.linalg.lstsq(D, v, rcond=None)
    return v - D @ beta


rows = []
idx = load_repeat_index(ROOT)
ti = pd.read_csv(ROOT / "results/TASK_INVENTORY.tsv", sep="\t")
dur_map = dict(zip(ti.task, ti.duration))
nev_map = dict(zip(ti.task, ti.number_of_trials))

for sub in SUBJECTS:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cache_f = CACHE / f"{sub}_rsm.npz"
    meta_f = CACHE / f"{sub}_meta.parquet"

    data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
    meta = meta.reset_index(drop=True)
    te, tr = meta[meta.split == "test"], meta[meta.split == "training"]
    conds = sorted(set(te.condition) & set(tr.condition))
    n = len(conds)

    if cache_f.exists():
        z = np.load(cache_f)
        R_te, R_tr, norm_te, norm_tr = z["R_te"], z["R_tr"], z["norm_te"], z["norm_tr"]
    else:
        data = data.astype(np.float64)
        Mte, Mtr = build(data, meta, "test", conds), build(data, meta, "training", conds)
        R_te, R_tr = rsm(Mte), rsm(Mtr)
        norm_te = np.linalg.norm(Mte, axis=1)
        norm_tr = np.linalg.norm(Mtr, axis=1)
        np.savez(cache_f, R_te=R_te, R_tr=R_tr, norm_te=norm_te, norm_tr=norm_tr)
        del data, Mte, Mtr
    meta.to_parquet(meta_f)

    # ---------------- design-derived nuisance matrices
    runs_te = {c: set(te.run[te.condition == c]) for c in conds}
    runs_tr = {c: set(tr.run[tr.condition == c]) for c in conds}
    Co_te = np.array([[len(runs_te[a] & runs_te[b]) for b in conds] for a in conds], float)
    Co_tr = np.array([[len(runs_tr[a] & runs_tr[b]) for b in conds] for a in conds], float)
    mean_run_te = np.array([np.mean(list(runs_te[c])) for c in conds])
    mean_run_tr = np.array([np.mean(list(runs_tr[c])) for c in conds])
    Dist_te = np.abs(mean_run_te[:, None] - mean_run_te[None, :])
    Dist_tr = np.abs(mean_run_tr[:, None] - mean_run_tr[None, :])
    nrep_tr = np.array([len(runs_tr[c]) for c in conds], float)

    mo = pd.read_csv(ROOT / f"results/qc/{sub}_motion_summary.tsv", sep="\t")
    mo["blk"] = np.where(mo.run.str.startswith("test"), "test", "training")
    mo["rn"] = mo.run.str.extract(r"run-(\d+)").astype(int)
    fd = {(r.blk, r.rn): r.mean_fd_mm for r in mo.itertuples()}
    mot_te = np.array([np.mean([fd.get(("test", r), np.nan) for r in runs_te[c]]) for c in conds])
    mot_tr = np.array(
        [np.mean([fd.get(("training", r), np.nan) for r in runs_tr[c]]) for c in conds]
    )
    mot_te = np.nan_to_num(mot_te, nan=float(np.nanmean(mot_te)))
    mot_tr = np.nan_to_num(mot_tr, nan=float(np.nanmean(mot_tr)))

    dur = np.array([dur_map.get(c, np.nan) for c in conds], float)
    nev = np.array([nev_map.get(c, np.nan) for c in conds], float)
    dur = np.nan_to_num(dur, nan=float(np.nanmean(dur)))
    nev = np.nan_to_num(nev, nan=float(np.nanmean(nev)))

    def pairmat(v, kind="absdiff"):
        return np.abs(v[:, None] - v[None, :]) if kind == "absdiff" else v[:, None] * v[None, :]

    v_te, v_tr = upper(R_te), upper(R_tr)
    obs = float(np.corrcoef(v_te, v_tr)[0, 1])

    # ---------------- F1: is run co-occurrence shared across blocks?
    co_corr = float(np.corrcoef(upper(Co_te), upper(Co_tr))[0, 1])
    co_te_rsm = float(np.corrcoef(upper(Co_te), v_te)[0, 1])
    co_tr_rsm = float(np.corrcoef(upper(Co_tr), v_tr)[0, 1])

    # ---------------- nuisance sets
    sets = {
        "raw": [],
        "F1_run_cooccurrence": [upper(Co_te), upper(Co_tr), upper(Dist_te), upper(Dist_tr)],
        "F3_repetition_count": [upper(pairmat(nrep_tr, "prod")), upper(pairmat(nrep_tr))],
        "F4_task_covariates": [
            upper(pairmat(dur)),
            upper(pairmat(dur, "prod")),
            upper(pairmat(nev)),
            upper(pairmat(nev, "prod")),
            upper(pairmat(norm_te, "prod")),
            upper(pairmat(norm_tr, "prod")),
        ],
        "F5_motion": [
            upper(pairmat(mot_te)),
            upper(pairmat(mot_te, "prod")),
            upper(pairmat(mot_tr)),
            upper(pairmat(mot_tr, "prod")),
        ],
    }
    sets["F1+F3+F4+F5_all_nuisance"] = (
        sets["F1_run_cooccurrence"]
        + sets["F3_repetition_count"]
        + sets["F4_task_covariates"]
        + sets["F5_motion"]
    )

    iu = np.triu_indices(n, k=1)
    for name, D in sets.items():
        if D:
            a, b = residualise(v_te, D), residualise(v_tr, D)
        else:
            a, b = v_te, v_tr
        r = float(np.corrcoef(a, b)[0, 1])
        # Mantel null on the residualised matrices
        A = np.zeros((n, n))
        A[iu] = a
        A = A + A.T
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            p = rng.permutation(n)
            null[i] = np.corrcoef(A[np.ix_(p, p)][iu], b)[0, 1]
        rows.append(
            dict(
                subject=sub,
                control=name,
                rsm_r=r,
                rsm_r_raw=obs,
                pct_of_raw=100 * r / obs if obs else np.nan,
                empirical_p=emp_p(null, r),
                null_95pct=float(np.percentile(null, 95)),
                n_perm=N_PERM,
            )
        )

    # ---------------- F2: additive task-effect removal (relational core)
    Ate, Atr = additive_residual(R_te), additive_residual(R_tr)
    a, b = upper(Ate), upper(Atr)
    r_add = float(np.corrcoef(a, b)[0, 1])
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p = rng.permutation(n)
        null[i] = np.corrcoef(Ate[np.ix_(p, p)][iu], b)[0, 1]
    rows.append(
        dict(
            subject=sub,
            control="F2_additive_task_effects_removed",
            rsm_r=r_add,
            rsm_r_raw=obs,
            pct_of_raw=100 * r_add / obs if obs else np.nan,
            empirical_p=emp_p(null, r_add),
            null_95pct=float(np.percentile(null, 95)),
            n_perm=N_PERM,
        )
    )

    rows.append(
        dict(
            subject=sub,
            control="DIAG_cooccurrence_shared_across_blocks",
            rsm_r=co_corr,
            rsm_r_raw=obs,
            pct_of_raw=np.nan,
            empirical_p=np.nan,
            null_95pct=np.nan,
            n_perm=0,
        )
    )
    rows.append(
        dict(
            subject=sub,
            control="DIAG_cooccurrence_predicts_TEST_rsm",
            rsm_r=co_te_rsm,
            rsm_r_raw=obs,
            pct_of_raw=np.nan,
            empirical_p=np.nan,
            null_95pct=np.nan,
            n_perm=0,
        )
    )
    rows.append(
        dict(
            subject=sub,
            control="DIAG_cooccurrence_predicts_TRAINING_rsm",
            rsm_r=co_tr_rsm,
            rsm_r_raw=obs,
            pct_of_raw=np.nan,
            empirical_p=np.nan,
            null_95pct=np.nan,
            n_perm=0,
        )
    )

    print(
        f"{sub}: raw={obs:.4f} | all-nuisance="
        f"{[x for x in rows if x['subject']==sub and x['control']=='F1+F3+F4+F5_all_nuisance'][0]['rsm_r']:.4f}"
        f" | additive-removed={r_add:.4f} | cooc(te,tr)={co_corr:+.3f}"
        f" | cooc->rsm te/tr={co_te_rsm:+.3f}/{co_tr_rsm:+.3f}  [{time.time()-t0:.0f}s]"
    )

df = pd.DataFrame(rows)
df.to_csv(OUT / "core/confounds.tsv", sep="\t", index=False)
print("\n=== SUMMARY (mean across 6 subjects) ===")
s = (
    df[~df.control.str.startswith("DIAG")]
    .groupby("control")
    .agg(
        mean_r=("rsm_r", "mean"),
        pct_of_raw=("pct_of_raw", "mean"),
        n_sig=("empirical_p", lambda x: int((x < 0.05).sum())),
    )
)
print(s.round(4).to_string())
print("\n=== DIAGNOSTICS ===")
print(df[df.control.str.startswith("DIAG")].groupby("control").rsm_r.mean().round(4).to_string())
print(f"\nSaved {OUT/'core/confounds.tsv'}")
