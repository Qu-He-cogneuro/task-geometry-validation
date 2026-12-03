"""Stability of a leading (core) subspace across blocks.

Distinct from total dimensionality (src/dimensionality.py): asks whether
a small leading subspace CONVERGES/replicates even as total effective
dimensionality keeps growing.

Core primitives:
  projector_overlap(U_A, U_B) = tr(P_A P_B) / r   in [0, 1]
  principal_angles(U_A, U_B)  = arccos(singular values of U_A' U_B)
"""

from __future__ import annotations

import numpy as np


def projector_overlap(U_A: np.ndarray, U_B: np.ndarray) -> float:
    """U_A, U_B: (r, n_voxels) orthonormal row-bases (as returned by
    dimensionality.basis_from). tr(P_A P_B)/r, P = U'U (n_voxels x
    n_voxels) is never formed explicitly (too large) -- computed via the
    equivalent, much cheaper trace identity tr(U_A' U_A U_B' U_B) =
    ||U_A U_B'||_F^2.
    """
    r = U_A.shape[0]
    assert U_B.shape[0] == r, "projector_overlap requires equal rank for both subspaces"
    M = U_A @ U_B.T  # (r, r)
    return float(np.sum(M**2) / r)


def principal_angles(U_A: np.ndarray, U_B: np.ndarray) -> np.ndarray:
    """Returns principal angles in radians, ascending. U_A, U_B: (r, n_voxels)."""
    M = U_A @ U_B.T  # (r_A, r_B)
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.arccos(s)


def stability_curve(U_A_full: np.ndarray, U_B_full: np.ndarray, ranks: list[int]) -> dict:
    """U_*_full: (r_max, n_voxels) top-r_max right singular vectors from
    two independently-estimated bases (e.g. TEST vs TRAINING SVD). Computes
    projector overlap and mean principal angle at each candidate rank
    (using the top-r rows of each, i.e. nested subspaces)."""
    overlaps = []
    mean_angles = []
    for r in ranks:
        r_eff = min(r, U_A_full.shape[0], U_B_full.shape[0])
        UA = U_A_full[:r_eff]
        UB = U_B_full[:r_eff]
        overlaps.append(projector_overlap(UA, UB))
        mean_angles.append(float(np.degrees(principal_angles(UA, UB).mean())))
    return {
        "ranks": np.array(ranks),
        "overlap": np.array(overlaps),
        "mean_principal_angle_deg": np.array(mean_angles),
    }


def right_basis_all(X: np.ndarray, k_max: int) -> np.ndarray:
    """Top-k_max right singular vectors (k_max, n_voxels), orthonormal rows,
    computed ONCE via the Gram trick (X X^T is k x k with k = n_tasks << n_vox).

    Equivalent to np.linalg.svd(X)[2][:k_max] up to sign, but avoids forming
    the full (n_tasks x n_voxels) Vt repeatedly. Sign is irrelevant for every
    subspace statistic used here (projector overlap, principal angles).
    """
    G = X @ X.T  # (k, k)
    w, U = np.linalg.eigh(G)  # ascending
    order = np.argsort(w)[::-1]
    w = w[order][:k_max]
    U = U[:, order][:, :k_max]
    s = np.sqrt(np.maximum(w, 1e-24))
    V = (U / s).T @ X  # (k_max, n_vox), orthonormal rows
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-24
    return V


def overlap_all_ranks(V_A: np.ndarray, V_B: np.ndarray, ranks) -> dict:
    """Projector overlap at MANY ranks from a single cross-product.

    With M = V_A V_B^T (k x k), the rank-r overlap is
        tr(P_Ar P_Br)/r = ||M[:r,:r]||_F^2 / r
    so one k x k product yields every rank -- a large saving over
    recomputing an SVD per rank.
    """
    M = V_A @ V_B.T
    M2 = M**2
    csum = np.cumsum(np.cumsum(M2, axis=0), axis=1)  # integral image
    return {r: float(csum[r - 1, r - 1] / r) for r in ranks}
