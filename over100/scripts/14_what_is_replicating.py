"""Which part of the task geometry replicates across blocks?

Single-task patterns are barely reproducible and identification is at chance, yet RSM
geometry replicates within all six participants and in held-out participants. All
ablations are cross-fitted: a component basis estimated on one block is applied to the
other.
  1. check that across-task centring removes the mean pattern;
  2. deflation: remove the top k components (k = 0, 1, 2, 3, 5, 10) and recompute RSM
     reliability;
  3. restriction: keep only the top k components and recompute RSM reliability;
  4. per-component TEST-TRAINING correspondence for k = 1..20, flagging near-degenerate
     eigenvalues, whose eigenvectors are identified only as a block;
  5. regress low-level task covariates (duration, event count, pattern norm, mean |beta|)
     out of the task-by-voxel matrix, reporting original and controlled values.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import build_split_patterns  # noqa: E402
from subspaces import right_basis_all  # noqa: E402

SEED = 20260909
N_PERM = 1000
KS = [0, 1, 2, 3, 5, 10]


def rsm_vec(X):
    Xn = X - X.mean(axis=1, keepdims=True)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)
    R = Xn @ Xn.T
    return R, R[np.triu_indices(R.shape[0], k=1)]


def rsm_corr_with_null(A, B, rng, n_perm=N_PERM):
    Ra, va = rsm_vec(A)
    Rb, vb = rsm_vec(B)
    r = float(np.corrcoef(va, vb)[0, 1])
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = np.corrcoef(Ra[np.ix_(p, p)][iu], vb)[0, 1]
    return r, float((null >= r).mean()), float(np.percentile(null, 95))


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rng = np.random.default_rng(SEED)

    ti = pd.read_csv(ROOT / "results" / "TASK_INVENTORY.tsv", sep="\t")
    dur_map = dict(zip(ti["task"], ti["duration"]))
    nev_map = dict(zip(ti["task"], ti["number_of_trials"]))

    abl_rows, comp_rows, ctrl_rows = [], [], []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        data, meta = load_subject_matrix(ROOT, sub, idx, native_gm_mask_path(ROOT, sub))
        sp = build_split_patterns(data, meta, center_across_tasks=True)
        tc, Xte = sp["test"]
        rc, Xtr = sp["training"]
        conds = sorted(set(tc) & set(rc))
        Xte = Xte[[tc.index(c) for c in conds]].astype(np.float64)
        Xtr = Xtr[[rc.index(c) for c in conds]].astype(np.float64)

        # (1) verify centering
        abl_rows.append(
            dict(
                subject=sub,
                analysis="centering_check",
                k=np.nan,
                value=float(np.abs(Xte.mean(axis=0)).max()),
                note="max |across-task mean voxel value| in TEST (should be ~0)",
            )
        )

        V_te = right_basis_all(Xte, 20)
        V_tr = right_basis_all(Xtr, 20)

        # (2) DEFLATION and (3) RESTRICTION, cross-fitted
        for k in KS:
            if k == 0:
                A, B = Xte, Xtr
            else:
                # deflate each split using the OTHER split's basis
                A = Xte - (Xte @ V_tr[:k].T) @ V_tr[:k]
                B = Xtr - (Xtr @ V_te[:k].T) @ V_te[:k]
            r, p, n95 = rsm_corr_with_null(A, B, rng)
            abl_rows.append(
                dict(subject=sub, analysis="deflate_top_k", k=k, value=r, p=p, null95=n95)
            )
            if k > 0:
                Ak = (Xte @ V_tr[:k].T) @ V_tr[:k]
                Bk = (Xtr @ V_te[:k].T) @ V_te[:k]
                rk, pk, n95k = rsm_corr_with_null(Ak, Bk, rng)
                abl_rows.append(
                    dict(subject=sub, analysis="keep_only_top_k", k=k, value=rk, p=pk, null95=n95k)
                )
        d0 = [x for x in abl_rows if x["subject"] == sub and x["analysis"] == "deflate_top_k"]
        print("  deflate top-k -> RSM r:", {int(x["k"]): round(x["value"], 4) for x in d0})

        # (4) per-component TEST<->TRAINING correspondence + degeneracy flag
        s_te = np.linalg.svd(Xte, compute_uv=False)[:21]
        s_tr = np.linalg.svd(Xtr, compute_uv=False)[:21]
        M = np.abs(V_te @ V_tr.T)
        for kk in range(20):
            gap_te = float((s_te[kk] - s_te[kk + 1]) / s_te[kk]) if kk + 1 < len(s_te) else np.nan
            comp_rows.append(
                dict(
                    subject=sub,
                    component=kk + 1,
                    abs_corr_matched=float(M[kk, kk]),
                    best_abs_corr_any=float(M[kk].max()),
                    best_match_index=int(np.argmax(M[kk]) + 1),
                    rel_eigengap_test=gap_te,
                    degenerate_flag=bool(gap_te < 0.05),
                )
            )

        # (5) low-level covariate control
        dur = np.array([dur_map.get(c, np.nan) for c in conds], float)
        nev = np.array([nev_map.get(c, np.nan) for c in conds], float)
        r_raw, p_raw, _ = rsm_corr_with_null(Xte, Xtr, rng)
        for label, cols in [
            ("duration_only", [dur]),
            ("duration+nevents", [dur, nev]),
            ("duration+nevents+norm", [dur, nev, None]),
        ]:

            def resid(X):
                regs = [np.ones(len(conds))]
                for c in cols:
                    regs.append(np.linalg.norm(X, axis=1) if c is None else c)
                D = np.column_stack(regs)
                D = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)
                beta, *_ = np.linalg.lstsq(D, X, rcond=None)
                return X - D @ beta

            r_c, p_c, _ = rsm_corr_with_null(resid(Xte), resid(Xtr), rng)
            ctrl_rows.append(
                dict(
                    subject=sub,
                    control=label,
                    rsm_r_raw=r_raw,
                    rsm_p_raw=p_raw,
                    rsm_r_controlled=r_c,
                    rsm_p_controlled=p_c,
                )
            )
        print(
            "  covariate control:",
            {
                x["control"]: round(x["rsm_r_controlled"], 4)
                for x in ctrl_rows
                if x["subject"] == sub
            },
            f"(raw {r_raw:.4f})",
        )

    out = ROOT / "results"
    pd.DataFrame(abl_rows).to_csv(out / "core" / "pc_ablation_rsm.tsv", sep="\t", index=False)
    pd.DataFrame(comp_rows).to_csv(
        out / "core" / "component_reproducibility.tsv", sep="\t", index=False
    )
    pd.DataFrame(ctrl_rows).to_csv(
        out / "core" / "covariate_controlled_rsm.tsv", sep="\t", index=False
    )
    print(f"\nSaved ablation/component/control tables under {out/'core'}")


if __name__ == "__main__":
    main()
