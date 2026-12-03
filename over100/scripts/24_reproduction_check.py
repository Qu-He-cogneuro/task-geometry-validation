"""Recompute the reported statistics with separately written code.

Does not import src/reliability.py, src/core_periphery.py, src/dimensionality.py or
src/subspaces.py: every quantity is recomputed from the cached repetition-level matrices,
so agreement checks the analysis code instead of repeating it. Two differences from the
analysis scripts:
  * permutation p-values use p = (1 + #{null >= obs}) / (1 + n_perm); the analysis
    scripts used #{null >= obs} / n_perm, which is biased downwards and can return 0;
  * more permutations where the analysis scripts used few.

Writes results/reproduction_check.tsv (analysis-script value, recomputed value and their
difference for every statistic) and results/cross_subject/loso_reproduction.tsv.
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
from mni_data import build_common_mask, load_mni_matrices  # noqa: E402

SEED = 20260909
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_PERM = 10000  # RSM / identification permutations (cheap: 103x103)
OUT = ROOT / "results"


# ----------------------------------------------------------------- helpers
def emp_p(null, obs):
    """Unbiased empirical permutation p-value."""
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def vox_center(X):
    return X - X.mean(axis=1, keepdims=True)


def task_center(X):
    return X - X.mean(axis=0, keepdims=True)


def unit_rows(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def corr_rows(A, B):
    return unit_rows(vox_center(A)) @ unit_rows(vox_center(B)).T


def rsm_and_vec(X):
    R = corr_rows(X, X)
    return R, R[np.triu_indices(R.shape[0], k=1)]


def rsm_corr_perm(A, B, rng, n_perm=N_PERM):
    """Mantel-style: correlate upper triangles, permute A's task labels."""
    Ra, va = rsm_and_vec(A)
    Rb, vb = rsm_and_vec(B)
    r = float(np.corrcoef(va, vb)[0, 1])
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = np.corrcoef(Ra[np.ix_(p, p)][iu], vb)[0, 1]
    return r, emp_p(null, r), float(np.percentile(null, 95)), float(null.mean())


def top_right_basis(X, k):
    """Top-k right singular vectors as orthonormal rows, via the Gram trick."""
    G = X @ X.T
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1][:k]
    w, U = w[o], U[:, o]
    V = (U / np.sqrt(np.maximum(w, 1e-24))).T @ X
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-24)


def build_patterns(data, meta, split):
    """Average repetitions per condition within one split, then centre.
    Independent re-implementation using an explicit averaging matrix."""
    sub = meta[meta.split == split]
    conds = sorted(sub.condition.unique())
    rows_by_c = {c: sub.index[sub.condition == c].to_numpy() for c in conds}
    M = np.zeros((len(conds), data.shape[1]), dtype=np.float64)
    for i, c in enumerate(conds):
        M[i] = data[rows_by_c[c]].mean(axis=0)
    return conds, task_center(vox_center(M))


records = []


def add(stat, subject, original, recomputed, tol, note=""):
    if original is None or (isinstance(original, float) and np.isnan(original)):
        status, ad, rd = "NEW", np.nan, np.nan
    else:
        ad = abs(float(recomputed) - float(original))
        rd = ad / max(abs(float(original)), 1e-12)
        status = "PASS" if ad <= tol else "FAIL"
    records.append(
        dict(
            statistic=stat,
            subject=subject,
            original=original,
            recomputed=recomputed,
            abs_diff=ad,
            rel_diff=rd,
            tolerance=tol,
            status=status,
            note=note,
        )
    )


# ----------------------------------------------------------------- originals
rel_o = pd.read_csv(OUT / "RELIABILITY_SUMMARY.tsv", sep="\t").set_index("subject")
loso_o = pd.read_csv(OUT / "cross_subject/loso_tests.tsv", sep="\t")
pby_o = pd.read_csv(OUT / "core/periphery_by_rank.tsv", sep="\t")
ab_o = pd.read_csv(OUT / "core/pc_ablation_rsm.tsv", sep="\t")
rv_o = pd.read_csv(OUT / "core/reliability_vs_repetitions.tsv", sep="\t")
nul_o = pd.read_csv(OUT / "core/null_results.tsv", sep="\t")

idx = load_repeat_index(ROOT)

# ============================================================ NATIVE SPACE
print("=" * 70)
print("NATIVE-SPACE WITHIN-SUBJECT REPRODUCTION")
print("=" * 70)
runshare_rows, reps_rows = [], []

for sub in SUBJECTS:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
    meta = meta.reset_index(drop=True)
    data = data.astype(np.float64)

    ct, Pte = build_patterns(data, meta, "test")
    cr, Ptr = build_patterns(data, meta, "training")
    conds = sorted(set(ct) & set(cr))
    Pte = Pte[[ct.index(c) for c in conds]]
    Ptr = Ptr[[cr.index(c) for c in conds]]
    n = len(conds)

    # --- 1. same-task r, 2. identification
    R = corr_rows(Pte, Ptr)
    diag = np.diag(R)
    off = R[~np.eye(n, dtype=bool)]
    add(
        "same_task_r_median",
        sub,
        float(rel_o.loc[sub, "same_task_r_median"]),
        float(np.median(diag)),
        1e-6,
    )
    add("off_diag_mean", sub, float(rel_o.loc[sub, "off_diag_mean"]), float(off.mean()), 1e-6)
    pred = np.argmax(R, axis=1)
    top1 = float((pred == np.arange(n)).mean())
    add(
        "top1_identification_acc", sub, float(rel_o.loc[sub, "top1_identification_acc"]), top1, 1e-9
    )

    # --- 3/4. RSM reliability + permutation inference
    r_rsm, p_rsm, n95, nmean = rsm_corr_perm(Pte, Ptr, rng)
    add("rsm_pearson_r", sub, float(rel_o.loc[sub, "rsm_pearson_r"]), r_rsm, 1e-6)
    add(
        "rsm_null_95pct",
        sub,
        float(rel_o.loc[sub, "rsm_null_pearson_95pct"]),
        n95,
        5e-3,
        "MC noise; different n_perm",
    )
    add(
        "rsm_empirical_p",
        sub,
        float(rel_o.loc[sub, "rsm_empirical_p"]),
        p_rsm,
        5e-3,
        "recomputation uses (1+k)/(1+n) and 10000 perms",
    )

    # --- 7. cross-fitted rank-5 core fraction
    V_tr5 = top_right_basis(Ptr, 5)
    V_te5 = top_right_basis(Pte, 5)
    cf_test = float(np.sum((Pte @ V_tr5.T) ** 2) / np.sum(Pte**2))
    cf_train = float(np.sum((Ptr @ V_te5.T) ** 2) / np.sum(Ptr**2))
    o = pby_o[(pby_o.subject == sub) & (pby_o.core_rank == 5)]
    add(
        "core_fraction_crossfit_test_r5",
        sub,
        float(o.core_fraction_crossfit_test.iloc[0]),
        cf_test,
        1e-6,
    )
    add(
        "core_fraction_crossfit_train_r5",
        sub,
        float(o.core_fraction_crossfit_train.iloc[0]),
        cf_train,
        1e-6,
    )

    # --- 9/10. PC deflation and restriction (cross-fitted)
    V_te20 = top_right_basis(Pte, 20)
    V_tr20 = top_right_basis(Ptr, 20)
    for k in [0, 1, 2, 3, 5, 10]:
        if k == 0:
            A, B = Pte, Ptr
        else:
            A = Pte - (Pte @ V_tr20[:k].T) @ V_tr20[:k]
            B = Ptr - (Ptr @ V_te20[:k].T) @ V_te20[:k]
        rr, pp, _, _ = rsm_corr_perm(A, B, rng, 2000)
        oo = ab_o[(ab_o.subject == sub) & (ab_o.analysis == "deflate_top_k") & (ab_o.k == k)]
        add(f"deflate_top{k}_rsm_r", sub, float(oo.value.iloc[0]), rr, 1e-6)
        if k > 0:
            Ak = (Pte @ V_tr20[:k].T) @ V_tr20[:k]
            Bk = (Ptr @ V_te20[:k].T) @ V_te20[:k]
            rk, pk, _, _ = rsm_corr_perm(Ak, Bk, rng, 2000)
            ok = ab_o[(ab_o.subject == sub) & (ab_o.analysis == "keep_only_top_k") & (ab_o.k == k)]
            add(f"keeponly_top{k}_rsm_r", sub, float(ok.value.iloc[0]), rk, 1e-6)
            add(
                f"keeponly_top{k}_p",
                sub,
                float(ok.p.iloc[0]),
                pk,
                0.05,
                "recomputed p uses (1+k)/(1+n)",
            )

    # --- 11. periphery reliability after removing a cross-fitted rank-r core
    for r in [1, 5, 10, 20]:
        A = Pte - (Pte @ V_tr20[:r].T) @ V_tr20[:r]
        B = Ptr - (Ptr @ V_te20[:r].T) @ V_te20[:r]
        rr, pp, n95p, _ = rsm_corr_perm(A, B, rng, 2000)
        oo = pby_o[(pby_o.subject == sub) & (pby_o.core_rank == r)]
        add(f"periphery_rsm_r_rank{r}", sub, float(oo.periphery_rsm_r.iloc[0]), rr, 1e-6)

    # --- 12. repetition scaling (cross-block), independent re-implementation
    te = meta[meta.split == "test"]
    tr = meta[meta.split == "training"]
    rep_te = {c: te.index[te.condition == c].to_numpy() for c in conds}
    rep_tr = {c: tr.index[tr.condition == c].to_numpy() for c in conds}
    for nrep in [1, 2, 3, 4]:
        ds = []
        for _ in range(30):
            A = np.zeros((n, data.shape[1]))
            B = np.zeros_like(A)
            for i, c in enumerate(conds):
                A[i] = data[rng.permutation(rep_te[c])[:nrep]].mean(axis=0)
                B[i] = data[rng.permutation(rep_tr[c])[:nrep]].mean(axis=0)
            A = task_center(vox_center(A))
            B = task_center(vox_center(B))
            Rn = corr_rows(A, B)
            e = np.eye(n, dtype=bool)
            ds.append(float(np.diag(Rn).mean() - Rn[~e].mean()))
        oo = rv_o[(rv_o.subject == sub) & (rv_o.n_reps_per_side == nrep)]
        add(
            f"repetition_d_n{nrep}",
            sub,
            float(oo.discrimination.iloc[0]),
            float(np.mean(ds)),
            0.002,
            "stochastic subsampling; tolerance = MC sd",
        )
        reps_rows.append(
            dict(
                subject=sub,
                n_reps_per_side=nrep,
                d_recomputed=float(np.mean(ds)),
                d_sd=float(np.std(ds)),
            )
        )

    # --- 13. run-sharing artifact (within-TRAINING split-half, n=2/side)
    runs_tr = {c: tr.run[tr.condition == c].to_numpy() for c in conds}
    usable = [c for c in conds if len(rep_tr[c]) >= 4]
    A = np.zeros((len(usable), data.shape[1]))
    B = np.zeros_like(A)
    rA, rB = {}, {}
    for i, c in enumerate(usable):
        o_ = rng.permutation(len(rep_tr[c]))
        pick, prun = rep_tr[c][o_][:4], runs_tr[c][o_][:4]
        A[i] = data[pick[:2]].mean(axis=0)
        B[i] = data[pick[2:]].mean(axis=0)
        rA[i], rB[i] = set(prun[:2]), set(prun[2:])
    A = task_center(vox_center(A))
    B = task_center(vox_center(B))
    Rw = corr_rows(A, B)
    m = len(usable)
    e = np.eye(m, dtype=bool)
    shared = np.array([[len(rA[i] & rB[j]) for j in range(m)] for i in range(m)])
    cc = float(np.corrcoef(shared[~e].astype(float), Rw[~e])[0, 1])
    add(
        "run_sharing_corr",
        sub,
        None,
        cc,
        np.nan,
        "corr(shared-run count, pattern r) among different-task pairs",
    )
    for kk in sorted(set(shared[~e].tolist())):
        sel = (~e) & (shared == kk)
        runshare_rows.append(
            dict(
                subject=sub,
                shared_runs=int(kk),
                mean_r=float(Rw[sel].mean()),
                n_pairs=int(sel.sum()),
            )
        )
    runshare_rows.append(
        dict(subject=sub, shared_runs=-1, mean_r=float(Rw[e].mean()), n_pairs=int(e.sum()))
    )
    print(
        f"  {sub}: rsm_r={r_rsm:.4f} p={p_rsm:.4f} | top1={top1:.4f} | "
        f"cf5={cf_test:.4f} | runshare={cc:+.3f}  [{time.time()-t0:.0f}s]"
    )
    del data

# ============================================================ MNI / LOSO
print()
print("=" * 70)
print("CROSS-SUBJECT LOSO REPRODUCTION")
print("=" * 70)
mask_path = build_common_mask(SUBJECTS)
mats, conds_mni = load_mni_matrices(SUBJECTS, mask_path)
C = {k: task_center(vox_center(v.astype(np.float64))) for k, v in mats.items()}
n_mni = len(conds_mni)
loso_rows = []
rng = np.random.default_rng(SEED)

for held in SUBJECTS:
    others = [s for s in SUBJECTS if s != held]
    assert held not in others
    for gsplit in ["test", "training"]:
        esplit = "training" if gsplit == "test" else "test"
        G = np.mean([C[(s, gsplit)] for s in others], axis=0)
        Xh = C[(held, esplit)]
        r, p, n95, nmean = rsm_corr_perm(G, Xh, rng, N_PERM)
        Rc = corr_rows(Xh, G)
        e = np.eye(n_mni, dtype=bool)
        top1 = float((np.argmax(Rc, axis=1) == np.arange(n_mni)).mean())
        pred = np.argmax(Rc, axis=1)
        nt = np.array([float((pred == rng.permutation(n_mni)).mean()) for _ in range(N_PERM)])
        oo = loso_o[(loso_o.held_out == held) & (loso_o.group_split == gsplit)]
        add("loso_rsm_pearson", f"{held}/{gsplit}", float(oo.rsm_pearson.iloc[0]), r, 1e-6)
        add("loso_ident_top1", f"{held}/{gsplit}", float(oo.ident_top1_acc.iloc[0]), top1, 1e-9)
        add(
            "loso_rsm_p",
            f"{held}/{gsplit}",
            float(oo.rsm_empirical_p.iloc[0]),
            p,
            5e-3,
            "recomputation uses (1+k)/(1+n), 10000 perms",
        )
        loso_rows.append(
            dict(
                held_out=held,
                group_split=gsplit,
                eval_split=esplit,
                n_group_subjects=len(others),
                observed_rsm_r=r,
                null_mean=nmean,
                null_95pct=n95,
                empirical_p=p,
                n_perm=N_PERM,
                ident_top1_acc=top1,
                ident_null_95pct=float(np.percentile(nt, 95)),
                ident_p=emp_p(nt, top1),
                same_task_r_mean=float(np.diag(Rc).mean()),
                diff_task_r_mean=float(Rc[~e].mean()),
                diag_minus_offdiag=float(np.diag(Rc).mean() - Rc[~e].mean()),
                n_tasks=n_mni,
            )
        )
        print(f"  {held} {gsplit}->{esplit}: r={r:.4f} p={p:.4f} top1={top1:.4f}")

pd.DataFrame(loso_rows).to_csv(OUT / "cross_subject/loso_reproduction.tsv", sep="\t", index=False)
pd.DataFrame(runshare_rows).to_csv(
    OUT / "figure_source_data/run_sharing.tsv", sep="\t", index=False
)

df = pd.DataFrame(records)
df.to_csv(OUT / "reproduction_check.tsv", sep="\t", index=False)
nf = (df.status == "FAIL").sum()
print(
    f"\n{len(df)} comparisons: {(df.status=='PASS').sum()} PASS, "
    f"{nf} FAIL, {(df.status=='NEW').sum()} NEW"
)
if nf:
    print("\nFAILURES:")
    print(df[df.status == "FAIL"].to_string(index=False))
print(f"Saved {OUT/'reproduction_check.tsv'}")
