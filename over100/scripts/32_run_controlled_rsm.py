"""RSM reliability after removing each block's own run structure (the main controlled analysis).

scripts/26_confounds.py and 28_loso_confounds.py residualise both blocks' RSMs on one combined
design containing both co-occurrence matrices. Here each block's RSM is residualised on its
own run structure only, and the residuals are then compared across blocks.

  2A  co-occurrence matrices C_TEST and C_TRAIN, and their correlation
  2B  per-participant within-block contamination corr(RSM_block, C_block)
  2C  within-block residualisation, then cross-block correspondence
  2D  run-balanced permutation null (mean, SD, 95th percentile, p)
  2E  cross-block LOSO with within-block run control -> run_controlled_loso.tsv
  2F  same-block LOSO as a negative control
  2G  summary of the cross-participant result

Co-occurrence: C_block(i, j) is the number of runs of a block in which both task i and task
j were acquired. Each task appears at most once per run, so C(i, j) is in 0..n_runs and
C(i, i) is the number of repetitions of task i. Only the strict upper triangle is used.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from mni_data import build_common_mask, load_mni_matrices  # noqa: E402

SEED = 20260909
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_PERM = 10000
OUT = ROOT / "results"
CACHE = ROOT / "data" / "interim" / "rsm_cache"
CACHE.mkdir(parents=True, exist_ok=True)


def emp_p(null, obs):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def rsm_of(M):
    M = M - M.mean(axis=1, keepdims=True)
    M = M - M.mean(axis=0, keepdims=True)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return Mn @ Mn.T


def resid(v, cols):
    if not cols:
        return v
    D = np.column_stack([np.ones(len(v))] + list(cols))
    beta, *_ = np.linalg.lstsq(D, v, rcond=None)
    return v - D @ beta


def mantel(A_full, b, n, iu, rng, n_perm=N_PERM):
    """A_full: symmetric matrix whose upper triangle is side A. b: vector."""
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = np.corrcoef(A_full[np.ix_(p, p)][iu], b)[0, 1]
    return null


# ------------------------------------------------------------------ setup
idx = load_repeat_index(ROOT)
task = idx[idx.is_task]
d1 = task[task.subject == "sub-01"]
conds = sorted(d1.condition.unique())
n = len(conds)
iu = np.triu_indices(n, k=1)

# --- 2A co-occurrence matrices (design is identical across subjects; verified)
runsets = {}
for split in ["test", "training"]:
    dd = d1[d1.split == split]
    runsets[split] = {c: set(dd.run[dd.condition == c]) for c in conds}
    for s in SUBJECTS[1:]:
        ds = task[(task.subject == s) & (task.split == split)]
        other = {c: set(ds.run[ds.condition == c]) for c in conds}
        assert other == runsets[split], f"run design differs for {s}/{split}"

C = {
    sp: np.array([[len(runsets[sp][a] & runsets[sp][b]) for b in conds] for a in conds], float)
    for sp in ["test", "training"]
}
co_cross = float(np.corrcoef(C["test"][iu], C["training"][iu])[0, 1])
print("=" * 72)
print("2A  RUN CO-OCCURRENCE MATRICES")
print("=" * 72)
for sp in ["test", "training"]:
    v = C[sp][iu]
    print(f"  C_{sp.upper():9s} values {sorted(set(v))[:9]}  mean {v.mean():.3f}")
print(f"  corr(upper(C_TEST), upper(C_TRAINING)) = {co_cross:+.4f}")
print("  (design verified bit-identical across all 6 subjects)")

# run-distance nuisance, for the sensitivity model
mean_run = {
    sp: np.array([np.mean(list(runsets[sp][c])) for c in conds]) for sp in ["test", "training"]
}
Dist = {sp: np.abs(mean_run[sp][:, None] - mean_run[sp][None, :]) for sp in ["test", "training"]}
nrep = {sp: np.array([len(runsets[sp][c]) for c in conds], float) for sp in ["test", "training"]}

ti = pd.read_csv(ROOT / "results/TASK_INVENTORY.tsv", sep="\t")
dur = np.nan_to_num(
    np.array([dict(zip(ti.task, ti.duration)).get(c, np.nan) for c in conds], float)
)
nev = np.nan_to_num(
    np.array([dict(zip(ti.task, ti.number_of_trials)).get(c, np.nan) for c in conds], float)
)


def pm(v, kind="absdiff"):
    return np.abs(v[:, None] - v[None, :]) if kind == "absdiff" else v[:, None] * v[None, :]


motion = {}
for s in SUBJECTS:
    mo = pd.read_csv(ROOT / f"results/qc/{s}_motion_summary.tsv", sep="\t")
    mo["blk"] = np.where(mo.run.str.startswith("test"), "test", "training")
    mo["rn"] = mo.run.str.extract(r"run-(\d+)").astype(int)
    fd = {(r.blk, r.rn): r.mean_fd_mm for r in mo.itertuples()}
    for sp in ["test", "training"]:
        v = np.array([np.mean([fd.get((sp, r), np.nan) for r in runsets[sp][c]]) for c in conds])
        motion[(s, sp)] = np.nan_to_num(v, nan=float(np.nanmean(v)))


def nuisance(sp, subject, model):
    """Block-specific nuisance columns."""
    if model == "run":
        return [C[sp][iu]]
    if model == "run+dist":
        return [C[sp][iu], Dist[sp][iu]]
    if model == "sensitivity":
        return [
            C[sp][iu],
            Dist[sp][iu],
            pm(nrep[sp])[iu],
            pm(nrep[sp], "prod")[iu],
            pm(dur)[iu],
            pm(nev)[iu],
            pm(motion[(subject, sp)])[iu],
            pm(motion[(subject, sp)], "prod")[iu],
        ]
    return []


# ============================================================ 2B / 2C / 2D
print()
print("=" * 72)
print("2B/2C/2D  WITHIN-SUBJECT: contamination, within-block residualisation")
print("=" * 72)
rows_w = []
nl = pd.read_csv(OUT / "core/run_balanced_null.tsv", sep="\t")
nl_rsm = nl[nl["rank"] == -1].set_index("subject")

for s in SUBJECTS:
    rng = np.random.default_rng(SEED)
    f = CACHE / f"{s}_rsm.npz"
    if f.exists():
        z = np.load(f)
        R = {"test": z["R_te"], "training": z["R_tr"]}
    else:
        data, meta = load_subject_matrix(ROOT, s, idx, native_gm_mask_path(ROOT, s))
        meta = meta.reset_index(drop=True)
        data = data.astype(np.float64)
        R = {}
        for sp in ["test", "training"]:
            sub = meta[meta.split == sp]
            M = np.zeros((n, data.shape[1]))
            for i, c in enumerate(conds):
                M[i] = data[sub.index[sub.condition == c].to_numpy()].mean(axis=0)
            R[sp] = rsm_of(M)
        np.savez(f, R_te=R["test"], R_tr=R["training"])
        del data

    # --- 2B contamination
    cont = {sp: float(np.corrcoef(R[sp][iu], C[sp][iu])[0, 1]) for sp in ["test", "training"]}

    # --- 2C within-block residualisation, then cross-block correspondence
    for model in ["raw", "run", "run+dist", "sensitivity"]:
        a = resid(R["test"][iu], nuisance("test", s, model))
        b = resid(R["training"][iu], nuisance("training", s, model))
        r = float(np.corrcoef(a, b)[0, 1])
        A = np.zeros((n, n))
        A[iu] = a
        A += A.T
        null = mantel(A, b, n, iu, rng)
        rows_w.append(
            dict(
                subject=s,
                model=model,
                rsm_r=r,
                contamination_test=cont["test"],
                contamination_training=cont["training"],
                null_mean=float(null.mean()),
                null_sd=float(null.std()),
                null_95pct=float(np.percentile(null, 95)),
                empirical_p=emp_p(null, r),
                n_perm=N_PERM,
            )
        )
    raw = [x for x in rows_w if x["subject"] == s and x["model"] == "raw"][0]
    run = [x for x in rows_w if x["subject"] == s and x["model"] == "run"][0]
    print(
        f"  {s}: contamination TEST {cont['test']:+.3f} / TRAIN "
        f"{cont['training']:+.3f} | raw r={raw['rsm_r']:.4f} "
        f"-> run-controlled r={run['rsm_r']:.4f} (p={run['empirical_p']:.4f})"
    )

W = pd.DataFrame(rows_w)
W.to_csv(OUT / "core/within_subject_run_controlled.tsv", sep="\t", index=False)

print("\n  --- summary across subjects ---")
for m in ["raw", "run", "run+dist", "sensitivity"]:
    d = W[W.model == m]
    print(
        f"  {m:12s} mean r={d.rsm_r.mean():.4f}  median={d.rsm_r.median():.4f}"
        f"  sig={int((d.empirical_p < .05).sum())}/6"
    )

print("\n  --- 2D: run-balanced data-level null (from scripts/25) ---")
print(
    f"  {'subject':9s} {'obs':>8s} {'null_mean':>10s} {'null_sd':>9s} " f"{'null_95':>9s} {'p':>8s}"
)
sd_map = {}
for s in SUBJECTS:
    r = nl_rsm.loc[s]
    sd = (r.null_runbal_95pct - r.null_runbal_mean) / 1.645
    sd_map[s] = sd
    print(
        f"  {s:9s} {r.observed_rsm_r:8.4f} {r.null_runbal_mean:10.4f} "
        f"{sd:9.4f} {r.null_runbal_95pct:9.4f} {r.p_runbal:8.4f}"
    )

# ============================================================ 2E / 2F
print()
print("=" * 72)
print("2E/2F  CROSS-SUBJECT LOSO with within-block run control")
print("=" * 72)
mask_path = build_common_mask(SUBJECTS)
mats, conds_mni = load_mni_matrices(SUBJECTS, mask_path)
assert list(conds_mni) == conds
Rs = {k: rsm_of(v.astype(np.float64)) for k, v in mats.items()}
del mats

rows_l = []
rng = np.random.default_rng(SEED)
for held in SUBJECTS:
    others = [s for s in SUBJECTS if s != held]
    assert held not in others
    for gblk in ["test", "training"]:
        for design in ["cross-block", "same-block"]:
            eblk = ("training" if gblk == "test" else "test") if design == "cross-block" else gblk
            Rg = np.mean([Rs[(s, gblk)] for s in others], axis=0)
            Rh = Rs[(held, eblk)]
            raw_r = float(np.corrcoef(Rg[iu], Rh[iu])[0, 1])
            for model in ["raw", "run"]:
                a = resid(Rg[iu], nuisance(gblk, others[0], model) if model != "raw" else [])
                b = resid(Rh[iu], nuisance(eblk, held, model) if model != "raw" else [])
                r = float(np.corrcoef(a, b)[0, 1])
                A = np.zeros((n, n))
                A[iu] = a
                A += A.T
                null = mantel(A, b, n, iu, rng, 5000)
                rows_l.append(
                    dict(
                        heldout_subject=held,
                        group_block=gblk,
                        heldout_block=eblk,
                        design=design,
                        model=model,
                        raw_r=raw_r,
                        run_controlled_r=r,
                        null_mean=float(null.mean()),
                        null_sd=float(null.std()),
                        null_95pct=float(np.percentile(null, 95)),
                        empirical_p=emp_p(null, r),
                        n_perm=5000,
                    )
                )
    print(f"  {held} done")

L = pd.DataFrame(rows_l)
X = L[(L.design == "cross-block") & (L.model == "run")].copy()
X = X[
    [
        "heldout_subject",
        "group_block",
        "heldout_block",
        "raw_r",
        "run_controlled_r",
        "null_mean",
        "null_sd",
        "null_95pct",
        "empirical_p",
        "n_perm",
    ]
]
X.to_csv(OUT / "cross_subject/run_controlled_loso.tsv", sep="\t", index=False)
L.to_csv(OUT / "cross_subject/loso_all_designs.tsv", sep="\t", index=False)

print("\n  --- PRIMARY: cross-block, run-controlled (12 folds) ---")
print(X.round(4).to_string(index=False))
print(f"\n  median run-controlled r = {X.run_controlled_r.median():.4f}")
print(f"  folds p<.05           = {int((X.empirical_p < .05).sum())}/12")
print(f"  folds positive        = {int((X.run_controlled_r > 0).sum())}/12")
bysub = X.groupby("heldout_subject").run_controlled_r.apply(lambda v: bool((v > 0).all()))
print(f"  held-out subjects positive in BOTH directions = {int(bysub.sum())}/6")

print("\n  --- NEGATIVE CONTROL: same-block (never positive evidence) ---")
for model in ["raw", "run"]:
    d = L[(L.design == "same-block") & (L.model == model)]
    print(
        f"  {model:5s}: median r = {d.run_controlled_r.median():.4f}  "
        f"({int((d.empirical_p<.05).sum())}/12 p<.05)"
    )

print("\n  --- cross-block, raw (for comparison) ---")
d = L[(L.design == "cross-block") & (L.model == "raw")]
print(
    f"  median r = {d.run_controlled_r.median():.4f}  "
    f"({int((d.empirical_p<.05).sum())}/12 p<.05)"
)

# ============================================================ 2G summary
print()
print("=" * 72)
print("2G  CROSS-PARTICIPANT SUMMARY")
print("=" * 72)
med = X.run_controlled_r.median()
nsig = int((X.empirical_p < 0.05).sum())
npos = int((X.run_controlled_r > 0).sum())
allsub = int(bysub.sum())
passed = (npos == 12) and (nsig >= 6) and (allsub == 6)
print(
    f"  cross-block run-controlled: median r={med:.4f}, {nsig}/12 p<.05, "
    f"{npos}/12 positive, {allsub}/6 subjects positive both directions"
)
print(
    f"  12/12 folds positive, at least 6/12 with p < .05 and 6/6 participants positive in "
    f"both directions: {'yes' if passed else 'no'}"
)
print(
    f"\nSaved:\n  {OUT/'core/within_subject_run_controlled.tsv'}"
    f"\n  {OUT/'cross_subject/run_controlled_loso.tsv'}"
    f"\n  {OUT/'cross_subject/loso_all_designs.tsv'}"
)
