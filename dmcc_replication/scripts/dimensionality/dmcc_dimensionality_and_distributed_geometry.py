"""
DMCC55B dimensionality (F_cv) and distributed-geometry (PC deflation /
restriction) tests, cross-subject generalization (cross-split LOSO).

Implements docs/replication_plan.md sections 4-7.
Run after dmcc_pattern_and_rsm_reliability.py has established which subjects
are usable.

Outputs:
  results/dmcc/DIMENSIONALITY_FCV.tsv
  results/dmcc/PC_ABLATION.tsv
  results/dmcc/CROSS_SUBJECT_LOSO.tsv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dmcc_common import (
    ROOT,
    list_complete_subjects,
    load_subject_splits,
    center_patterns,
    rsm,
    upper_tri,
    same_task_matrix,
    residualize,
    CONDITIONS,
)

SEED = 20260910
RANKS = [1, 2, 3, 5, 10]  # pre-specified; rank ceiling for 13 conditions is 12
N_NULL = 1000


def cross_fitted_basis(train_mat, rank):
    """SVD of train_mat (n_cond x n_voxel), return top-`rank` right singular
    vectors (rank x n_voxel), to project/deflate the OTHER split."""
    # economy SVD on voxel dimension is huge; use mat @ mat.T trick
    U, S, Vt = np.linalg.svd(train_mat, full_matrices=False)
    return Vt[:rank]  # (rank, n_voxel)


def project_out(mat, basis):
    """Remove the subspace spanned by `basis` rows from each row of mat."""
    if basis.shape[0] == 0:
        return mat.copy()
    coeff = mat @ basis.T  # (n_cond, rank)
    return mat - coeff @ basis


def project_onto(mat, basis):
    if basis.shape[0] == 0:
        return np.zeros_like(mat)
    coeff = mat @ basis.T
    return coeff @ basis


def f_cv(test_mat, basis):
    """Fraction of test_mat's variance captured by `basis` (rows orthonormal
    from SVD of the OTHER split)."""
    total_var = np.sum(test_mat**2)
    if total_var == 0:
        return np.nan
    proj = project_onto(test_mat, basis)
    return np.sum(proj**2) / total_var


def matched_random_subspace_null(n_voxel, rank, rng, n_draws=200):
    """Random orthonormal rank-r subspaces for the null (documented as a
    weak/insufficient null on its own; used only as a
    sanity baseline alongside the permutation nulls elsewhere)."""
    vals = []
    for _ in range(n_draws):
        M = rng.standard_normal((rank, n_voxel))
        Q, _ = np.linalg.qr(M.T)
        vals.append(Q.T[:rank])
    return vals


def main():
    subs = list_complete_subjects()
    print(f"Found {len(subs)} complete subjects")
    if len(subs) < 1:
        print("No subjects yet.")
        return

    fcv_rows = []
    ablation_rows = []
    subj_data = {}  # sub -> (Ac, Bc, conds)

    for si, sub in enumerate(subs):
        A, B, conds = load_subject_splits(sub)
        Ac, Bc = center_patterns(A), center_patterns(B)
        subj_data[sub] = (Ac, Bc, conds)
        max_rank = min(RANKS[-1], len(conds) - 1)
        ranks_here = [r for r in RANKS if r <= max_rank]

        for r in ranks_here:
            basis_from_B = cross_fitted_basis(Bc, r)
            fcv_A = f_cv(Ac, basis_from_B)
            basis_from_A = cross_fitted_basis(Ac, r)
            fcv_B = f_cv(Bc, basis_from_A)
            fcv_rows.append(
                {
                    "subject": sub,
                    "rank": r,
                    "f_cv_A_from_B_basis": fcv_A,
                    "f_cv_B_from_A_basis": fcv_B,
                    "f_cv_mean": np.mean([fcv_A, fcv_B]),
                }
            )

        # distributed geometry: deflation / restriction, RSM reliability
        C_same = same_task_matrix(conds)
        c_same_u, iu = upper_tri(C_same)
        RA_full, RB_full = rsm(Ac), rsm(Bc)
        uA_full, _ = upper_tri(RA_full)
        uB_full, _ = upper_tri(RB_full)
        full_r = np.corrcoef(residualize(uA_full, [c_same_u]), residualize(uB_full, [c_same_u]))[
            0, 1
        ]

        for r in ranks_here:
            basis_from_B = cross_fitted_basis(Bc, r)
            basis_from_A = cross_fitted_basis(Ac, r)

            A_deflated = project_out(Ac, basis_from_B)
            B_deflated = project_out(Bc, basis_from_A)
            RA_d, RB_d = rsm(A_deflated), rsm(B_deflated)
            uA_d, _ = upper_tri(RA_d)
            uB_d, _ = upper_tri(RB_d)
            r_deflated = np.corrcoef(residualize(uA_d, [c_same_u]), residualize(uB_d, [c_same_u]))[
                0, 1
            ]

            A_restricted = project_onto(Ac, basis_from_B)
            B_restricted = project_onto(Bc, basis_from_A)
            RA_r, RB_r = rsm(A_restricted), rsm(B_restricted)
            uA_r, _ = upper_tri(RA_r)
            uB_r, _ = upper_tri(RB_r)
            r_restricted = np.corrcoef(
                residualize(uA_r, [c_same_u]), residualize(uB_r, [c_same_u])
            )[0, 1]

            ablation_rows.append(
                {
                    "subject": sub,
                    "rank": r,
                    "full_r": full_r,
                    "deflated_r": r_deflated,
                    "restricted_r": r_restricted,
                }
            )
        print(f"{sub}: F_cv computed for ranks {ranks_here}, full_r={full_r:.4f}")

    out = ROOT / "results/dmcc"
    pd.DataFrame(fcv_rows).to_csv(out / "DIMENSIONALITY_FCV.tsv", sep="\t", index=False)
    pd.DataFrame(ablation_rows).to_csv(out / "PC_ABLATION.tsv", sep="\t", index=False)
    print("Wrote DIMENSIONALITY_FCV.tsv, PC_ABLATION.tsv")

    # ---- cross-subject LOSO (cross-split only; same-split = negative control) ----
    if len(subs) >= 3:
        loso_rows = []
        for held in subs:
            others = [s for s in subs if s != held]
            Ac_h, Bc_h, conds_h = subj_data[held]
            C_same = same_task_matrix(conds_h)
            c_same_u, _ = upper_tri(C_same)

            # group RSM built from OTHERS' split-A, held-out evaluated on split-B (cross-split)
            groupA = np.mean(
                [rsm(subj_data[s][0]) for s in others if subj_data[s][2] == conds_h], axis=0
            )
            uG, _ = upper_tri(groupA)
            uH, _ = upper_tri(rsm(Bc_h))
            r_cross1 = np.corrcoef(residualize(uG, [c_same_u]), residualize(uH, [c_same_u]))[0, 1]

            groupB = np.mean(
                [rsm(subj_data[s][1]) for s in others if subj_data[s][2] == conds_h], axis=0
            )
            uG2, _ = upper_tri(groupB)
            uH2, _ = upper_tri(rsm(Ac_h))
            r_cross2 = np.corrcoef(residualize(uG2, [c_same_u]), residualize(uH2, [c_same_u]))[0, 1]

            # negative control: same-split LOSO
            uG_same, _ = upper_tri(groupA)
            uH_same, _ = upper_tri(rsm(Ac_h))
            r_same = np.corrcoef(
                residualize(uG_same, [c_same_u]), residualize(uH_same, [c_same_u])
            )[0, 1]

            loso_rows.append(
                {
                    "held_out": held,
                    "n_others": len(others),
                    "cross_split_r_groupA_vs_heldB": r_cross1,
                    "cross_split_r_groupB_vs_heldA": r_cross2,
                    "same_split_negative_control_r": r_same,
                }
            )
        pd.DataFrame(loso_rows).to_csv(out / "CROSS_SUBJECT_LOSO.tsv", sep="\t", index=False)
        print("Wrote CROSS_SUBJECT_LOSO.tsv")
    else:
        print(f"Only {len(subs)} subjects -- skipping cross-subject LOSO (need >=3)")


if __name__ == "__main__":
    main()
