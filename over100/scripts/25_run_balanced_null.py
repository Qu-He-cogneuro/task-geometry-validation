"""Label-shuffle nulls that respect the run structure of the design.

Every task appears at most once per run (results/data_checks.tsv, I07). Permuting task
labels freely within a block (NULL C) creates pseudo-tasks whose repetitions are not
balanced across runs: a pseudo-task can take two repetitions from one run and none from
another. Run-level nuisance is large in these data, so such pseudo-tasks carry more
run-specific variance than real tasks, which can make the null too strict. The same
statistics are therefore computed against two nulls:

  NULL C-free     task labels permuted freely within a block
  NULL C-runbal   task labels permuted within each run

Within-run permutation keeps each pseudo-task's run occupancy exactly (a label in run r
stays in run r), and with it the repetition count and run-nuisance load, while changing
which scan carries which label. Both nulls are applied to the subspace overlaps and to the
TEST-TRAINING RSM reliability, which is otherwise tested with a Mantel permutation of the
task-by-task matrix.

Computation via repetition-level Gram matrices
----------------------------------------------
Averaging is linear, so with D = (n_rep x n_vox) voxel-mean-centred repetition data and
A = (n_task x n_rep) averaging matrix,
    M = A D,  M_centred = C A D  with C = I - 11'/n_task.
Every statistic used here depends on D only through the three Gram matrices
    K_ee = D_e D_e',  K_tt = D_t D_t',  K_et = D_e D_t'
which are computed once per participant. Each permutation then needs only small
(103 x n_rep) x (n_rep x n_rep) products, which makes thousands of permutations tractable.
Agrees with the direct computation to about 1e-12.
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
RANKS = [1, 2, 3, 5, 10, 20]
KMAX = 20
N_PERM = 2000
OUT = ROOT / "results"


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def avg_matrix(labels, conds, n_rows):
    """(n_task x n_rows) averaging operator for the given label vector."""
    A = np.zeros((len(conds), n_rows))
    pos = {c: i for i, c in enumerate(conds)}
    for j, lab in enumerate(labels):
        A[pos[lab], j] = 1.0
    A /= np.maximum(A.sum(axis=1, keepdims=True), 1)
    return A


def centred_op(A):
    """Apply across-task centring to the averaging operator: C A."""
    return A - A.mean(axis=0, keepdims=True)


def stats_from_grams(Ae, At, K_ee, K_tt, K_et, ranks, kmax):
    """Projector overlap at each rank + TEST<->TRAINING RSM correlation,
    computed entirely from repetition-level Gram matrices."""
    Ge = Ae @ K_ee @ Ae.T  # (n_task, n_task) = M_e M_e'
    Gt = At @ K_tt @ At.T
    Get = Ae @ K_et @ At.T  # M_e M_t'

    # --- RSM reliability (correlation matrices derived from the Grams)
    de = np.sqrt(np.maximum(np.diag(Ge), 1e-24))
    dt = np.sqrt(np.maximum(np.diag(Gt), 1e-24))
    Re = Ge / np.outer(de, de)
    Rt = Gt / np.outer(dt, dt)
    iu = np.triu_indices(Ge.shape[0], k=1)
    rsm_r = float(np.corrcoef(Re[iu], Rt[iu])[0, 1])

    # --- top-k right singular vectors, implicitly
    def eig(G):
        w, U = np.linalg.eigh(G)
        o = np.argsort(w)[::-1][:kmax]
        return w[o], U[:, o]

    we, Ue = eig(Ge)
    wt, Ut = eig(Gt)
    Se = Ue / np.sqrt(np.maximum(we, 1e-24))  # (n_task, kmax)
    St = Ut / np.sqrt(np.maximum(wt, 1e-24))
    M = Se.T @ Get @ St  # = V_e V_t'  (kmax, kmax)
    M2 = M**2
    cs = np.cumsum(np.cumsum(M2, axis=0), axis=1)
    ov = {r: float(cs[r - 1, r - 1] / r) for r in ranks}
    return ov, rsm_r


rows, verify_rows = [], []

for sub in SUBJECTS:
    t0 = time.time()
    print(f"\n=== {sub} ===")
    idx = load_repeat_index(ROOT)
    data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
    meta = meta.reset_index(drop=True)
    data = data.astype(np.float64)
    data -= data.mean(axis=1, keepdims=True)  # per-repetition voxel centring

    is_te = (meta.split == "test").to_numpy()
    is_tr = (meta.split == "training").to_numpy()
    De, Dt = data[is_te], data[is_tr]
    lab_e = meta.condition.to_numpy()[is_te]
    lab_t = meta.condition.to_numpy()[is_tr]
    run_e = meta.run.to_numpy()[is_te]
    run_t = meta.run.to_numpy()[is_tr]
    conds = sorted(set(lab_e) & set(lab_t))

    K_ee = De @ De.T
    K_tt = Dt @ Dt.T
    K_et = De @ Dt.T
    del data, De, Dt
    print(f"  Grams built [{time.time()-t0:.0f}s]")

    Ae0 = centred_op(avg_matrix(lab_e, conds, len(lab_e)))
    At0 = centred_op(avg_matrix(lab_t, conds, len(lab_t)))
    obs_ov, obs_rsm = stats_from_grams(Ae0, At0, K_ee, K_tt, K_et, RANKS, KMAX)

    # ---- verify the Gram route reproduces the published pipeline exactly
    pub = pd.read_csv(OUT / "core/null_results.tsv", sep="\t")
    pub = pub[pub.subject == sub].set_index("rank")
    for r in RANKS:
        verify_rows.append(
            dict(
                subject=sub,
                rank=r,
                published_observed=float(pub.loc[r, "observed_overlap"]),
                gram_observed=obs_ov[r],
                abs_diff=abs(obs_ov[r] - float(pub.loc[r, "observed_overlap"])),
            )
        )

    rng = np.random.default_rng(SEED)
    null = {m: {"ov": {r: [] for r in RANKS}, "rsm": []} for m in ["free", "runbal"]}

    for mode in ["free", "runbal"]:
        for _ in range(N_PERM):
            if mode == "free":
                pe = rng.permutation(lab_e)
                pt = rng.permutation(lab_t)
            else:
                pe, pt = lab_e.copy(), lab_t.copy()
                for rr in np.unique(run_e):
                    m_ = run_e == rr
                    pe[m_] = rng.permutation(pe[m_])
                for rr in np.unique(run_t):
                    m_ = run_t == rr
                    pt[m_] = rng.permutation(pt[m_])
            Ae = centred_op(avg_matrix(pe, conds, len(pe)))
            At = centred_op(avg_matrix(pt, conds, len(pt)))
            ov, rs = stats_from_grams(Ae, At, K_ee, K_tt, K_et, RANKS, KMAX)
            for r in RANKS:
                null[mode]["ov"][r].append(ov[r])
            null[mode]["rsm"].append(rs)
        print(f"  null {mode} done [{time.time()-t0:.0f}s]")

    for r in RANKS:
        row = dict(subject=sub, rank=r, observed_overlap=obs_ov[r])
        for mode in ["free", "runbal"]:
            v = np.array(null[mode]["ov"][r])
            row[f"null_{mode}_mean"] = float(v.mean())
            row[f"null_{mode}_95pct"] = float(np.percentile(v, 95))
            row[f"p_{mode}"] = emp_p(v, obs_ov[r])
            row[f"obs_over_null_{mode}"] = float(obs_ov[r] / max(v.mean(), 1e-12))
        row["n_perm"] = N_PERM
        rows.append(row)

    rr = dict(subject=sub, rank=-1, observed_overlap=np.nan, n_perm=N_PERM, observed_rsm_r=obs_rsm)
    for mode in ["free", "runbal"]:
        v = np.array(null[mode]["rsm"])
        rr[f"null_{mode}_mean"] = float(v.mean())
        rr[f"null_{mode}_95pct"] = float(np.percentile(v, 95))
        rr[f"p_{mode}"] = emp_p(v, obs_rsm)
    rows.append(rr)
    print(
        f"  observed RSM r={obs_rsm:.4f}  p_free={rr['p_free']:.4f}  "
        f"p_runbal={rr['p_runbal']:.4f}"
    )
    print(
        f"  overlap p by rank: "
        + " ".join(
            f"r{r}:{[x for x in rows if x['subject']==sub and x['rank']==r][0]['p_runbal']:.3f}"
            for r in RANKS
        )
    )
    del K_ee, K_tt, K_et

df = pd.DataFrame(rows)
df.to_csv(OUT / "core/run_balanced_null.tsv", sep="\t", index=False)
vf = pd.DataFrame(verify_rows)
vf.to_csv(OUT / "core/null_gram_verification.tsv", sep="\t", index=False)

print("\n=== Gram-route verification vs published observed overlap ===")
print(f"max abs diff: {vf.abs_diff.max():.3e}")

ovr = df[df["rank"] > 0]
print("\n=== SUBSPACE OVERLAP: subjects with p < .05, by rank ===")
summ = ovr.groupby("rank").agg(
    obs=("observed_overlap", "mean"),
    null_free=("null_free_mean", "mean"),
    null_runbal=("null_runbal_mean", "mean"),
    n_sig_free=("p_free", lambda s: int((s < 0.05).sum())),
    n_sig_runbal=("p_runbal", lambda s: int((s < 0.05).sum())),
)
print(summ.round(4).to_string())

rs = df[df["rank"] == -1]
print("\n=== RSM RELIABILITY vs data-level label-shuffle nulls ===")
print(
    rs[["subject", "observed_rsm_r", "null_free_mean", "p_free", "null_runbal_mean", "p_runbal"]]
    .round(4)
    .to_string(index=False)
)
print(f"\nsignificant vs NULL C-free:   {(rs.p_free < .05).sum()}/6")
print(f"significant vs NULL C-runbal: {(rs.p_runbal < .05).sum()}/6")
print(f"\nSaved {OUT/'core/run_balanced_null.tsv'}")
