"""Sensitivity of the main statistics to 4 mm FWHM smoothing.

The first-level GLM is not rerun. The cached repetition-level task maps are smoothed in
volume space with mask-aware (normalised) convolution: data*mask and mask are smoothed
separately and divided, so voxels near the mask edge are not diluted towards zero. Because
smoothing is applied to repetitions, every statistic, including the label-shuffle null
(NULL C), is recomputed exactly as in the unsmoothed pipeline.

Questions: does smoothing increase reliability, does it lower the apparent dimensionality,
and does subspace alignment exceed its own smoothed NULL C?
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import build_split_patterns  # noqa: E402
from dimensionality import spectral_summary, cv_reconstruction_curve  # noqa: E402
from subspaces import right_basis_all, overlap_all_ranks  # noqa: E402

SEED = 20260909
FWHM_MM = 4.0
VOX_MM = 2.0
RANKS = [1, 2, 3, 5, 10, 20]
N_PERM_C = 100
CV_RANKS = [5, 10, 20, 50]


def smooth_rows(data, mask, fwhm_mm=FWHM_MM, vox_mm=VOX_MM):
    """Mask-aware Gaussian smoothing of each row (a masked pattern)."""
    sigma = fwhm_mm / (2 * np.sqrt(2 * np.log(2))) / vox_mm
    m = mask.astype(np.float32)
    m_s = gaussian_filter(m, sigma=sigma, mode="constant")
    out = np.empty_like(data)
    vol = np.zeros(mask.shape, dtype=np.float32)
    for i in range(data.shape[0]):
        vol[:] = 0
        vol[mask] = data[i]
        v_s = gaussian_filter(vol, sigma=sigma, mode="constant")
        with np.errstate(divide="ignore", invalid="ignore"):
            v_s = np.where(m_s > 1e-6, v_s / m_s, 0.0)  # normalized convolution
        out[i] = v_s[mask]
    return out


def rsm_pair_stats(A, B, rng, n_perm=1000):
    def rsm(X):
        Xn = X - X.mean(axis=1, keepdims=True)
        Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12
        return Xn @ Xn.T

    Ra, Rb = rsm(A), rsm(B)
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    va, vb = Ra[iu], Rb[iu]
    r = float(np.corrcoef(va, vb)[0, 1])
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = np.corrcoef(Ra[np.ix_(p, p)][iu], vb)[0, 1]
    # discrimination index on the cross-split pattern correlation matrix
    An = A - A.mean(axis=1, keepdims=True)
    An /= np.linalg.norm(An, axis=1, keepdims=True) + 1e-12
    Bn = B - B.mean(axis=1, keepdims=True)
    Bn /= np.linalg.norm(Bn, axis=1, keepdims=True) + 1e-12
    Rc = An @ Bn.T
    eye = np.eye(n, dtype=bool)
    d = float(np.diag(Rc).mean() - Rc[~eye].mean())
    dn = np.empty(500)
    for i in range(500):
        Rp = Rc[:, rng.permutation(n)]
        dn[i] = np.diag(Rp).mean() - Rp[~eye].mean()
    return r, float((null >= r).mean()), d, float((dn >= d).mean())


def analyse(data, meta, tag, rng, mask=None):
    sp = build_split_patterns(data, meta, center_across_tasks=True)
    tc, Xte = sp["test"]
    rc, Xtr = sp["training"]
    conds = sorted(set(tc) & set(rc))
    Xte = Xte[[tc.index(c) for c in conds]].astype(np.float64)
    Xtr = Xtr[[rc.index(c) for c in conds]].astype(np.float64)

    rsm_r, rsm_p, disc, disc_p = rsm_pair_stats(Xte, Xtr, rng)
    s_all = spectral_summary((Xte + Xtr) / 2)
    cv = cv_reconstruction_curve(Xtr, Xte, CV_RANKS)
    ov = overlap_all_ranks(
        right_basis_all(Xte, max(RANKS)), right_basis_all(Xtr, max(RANKS)), RANKS
    )

    out = dict(
        variant=tag,
        rsm_r=rsm_r,
        rsm_p=rsm_p,
        discrimination=disc,
        discrimination_p=disc_p,
        r80=s_all["r80"],
        r90=s_all["r90"],
        participation_ratio=s_all["participation_ratio"],
        entropy_rank=s_all["entropy_effective_rank"],
    )
    for i, r in enumerate(CV_RANKS):
        out[f"f_cv_r{r}"] = float(cv["f_cv"][i])
    for r in RANKS:
        out[f"overlap_r{r}"] = ov[r]
    return out, conds


def null_c(data, meta, conds, rng, n_perm=N_PERM_C):
    """Label-shuffle null (NULL C) on whatever data is passed in."""
    labels = meta["condition"].to_numpy()
    splits = meta["split"].to_numpy()
    vals = {r: [] for r in RANKS}
    for _ in range(n_perm):
        lab = labels.copy()
        for s in ["test", "training"]:
            m = splits == s
            lab[m] = rng.permutation(lab[m])
        mats = {}
        for s in ["test", "training"]:
            m = splits == s
            rows = np.where(m)[0]
            ls = lab[m]
            M = np.zeros((len(conds), data.shape[1]))
            for i, c in enumerate(conds):
                p = np.nanmean(data[rows[ls == c]], axis=0)
                M[i] = p - np.nanmean(p)
            mats[s] = M - M.mean(axis=0, keepdims=True)
        ov = overlap_all_ranks(
            right_basis_all(mats["test"], max(RANKS)),
            right_basis_all(mats["training"], max(RANKS)),
            RANKS,
        )
        for r in RANKS:
            vals[r].append(ov[r])
    return {r: np.array(v) for r, v in vals.items()}


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rng = np.random.default_rng(SEED)
    rows, null_rows = [], []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        mask_path = native_gm_mask_path(ROOT, sub)
        mask = nib.load(str(mask_path)).get_fdata().astype(bool)
        data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)
        meta = meta.reset_index(drop=True)

        res_u, conds = analyse(data, meta, "unsmoothed", rng)
        res_u["subject"] = sub
        rows.append(res_u)

        print("  smoothing repetition-level maps at 4 mm FWHM (mask-aware)...")
        data_s = smooth_rows(data, mask)
        res_s, _ = analyse(data_s, meta, "smoothed_4mm", rng)
        res_s["subject"] = sub
        rows.append(res_s)

        print(
            f"  unsmoothed: RSM r={res_u['rsm_r']:.4f} d={res_u['discrimination']:.4f} "
            f"r80={res_u['r80']} PR={res_u['participation_ratio']:.2f} ov_r5={res_u['overlap_r5']:.4f}"
        )
        print(
            f"  4mm       : RSM r={res_s['rsm_r']:.4f} d={res_s['discrimination']:.4f} "
            f"r80={res_s['r80']} PR={res_s['participation_ratio']:.2f} ov_r5={res_s['overlap_r5']:.4f}"
        )

        ncu = null_c(data, meta, conds, rng)
        ncs = null_c(data_s, meta, conds, rng)
        for r in RANKS:
            null_rows.append(
                dict(
                    subject=sub,
                    rank=r,
                    obs_unsmoothed=res_u[f"overlap_r{r}"],
                    nullC_unsmoothed_mean=float(ncu[r].mean()),
                    p_unsmoothed=float((ncu[r] >= res_u[f"overlap_r{r}"]).mean()),
                    obs_4mm=res_s[f"overlap_r{r}"],
                    nullC_4mm_mean=float(ncs[r].mean()),
                    p_4mm=float((ncs[r] >= res_s[f"overlap_r{r}"]).mean()),
                )
            )
        del data_s

    df = pd.DataFrame(rows)
    dfn = pd.DataFrame(null_rows)
    out = ROOT / "results"
    df.to_csv(out / "SMOOTHING_SENSITIVITY.tsv", sep="\t", index=False)
    dfn.to_csv(out / "core" / "smoothing_nullC.tsv", sep="\t", index=False)

    print("\n=== mean across subjects ===")
    cols = [
        "rsm_r",
        "discrimination",
        "r80",
        "r90",
        "participation_ratio",
        "entropy_rank",
        "f_cv_r5",
        "f_cv_r20",
        "f_cv_r50",
        "overlap_r1",
        "overlap_r5",
        "overlap_r20",
    ]
    print(df.groupby("variant")[cols].mean().round(4).to_string())
    print("\n=== NULL C comparison (mean across subjects) ===")
    print(
        dfn.groupby("rank")[
            [
                "obs_unsmoothed",
                "nullC_unsmoothed_mean",
                "p_unsmoothed",
                "obs_4mm",
                "nullC_4mm_mean",
                "p_4mm",
            ]
        ]
        .mean()
        .round(4)
        .to_string()
    )
    print(f"\nSaved SMOOTHING_SENSITIVITY.tsv and core/smoothing_nullC.tsv")


if __name__ == "__main__":
    main()
