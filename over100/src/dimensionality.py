"""Spectral dimensionality (in-sample) and cross-validated reconstruction
dimensionality.

In-sample (descriptive only, not an estimate of the true rank):
  - singular value spectrum
  - cumulative explained variance, r50/r80/r90
  - participation ratio PR = (sum(lambda))^2 / sum(lambda^2)
  - entropy effective rank r_entropy = exp(H), H = -sum(p_i log p_i)

Cross-validated (the more informative number):
  - fit rank-r basis on one independent split (e.g. TRAINING), project
    the OTHER split (TEST) onto it, measure held-out reconstruction
    fraction of variance; symmetrize across both directions.
"""

from __future__ import annotations

import numpy as np


def spectral_summary(X: np.ndarray) -> dict:
    """X: (n_tasks, n_voxels), rows assumed already appropriately centered
    by the caller (this function does not re-center)."""
    # SVD on the smaller dimension for efficiency (n_tasks << n_voxels)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    lam = s**2
    total = lam.sum()
    cum = np.cumsum(lam) / total

    def r_at(frac):
        idx = np.searchsorted(cum, frac)
        return int(idx + 1)

    p = lam / total
    p_nz = p[p > 1e-15]
    H = -np.sum(p_nz * np.log(p_nz))
    r_entropy = float(np.exp(H))
    pr = float((lam.sum() ** 2) / (lam**2).sum())

    return {
        "singular_values": s,
        "eigenvalues": lam,
        "cumvar": cum,
        "r50": r_at(0.50),
        "r80": r_at(0.80),
        "r90": r_at(0.90),
        "participation_ratio": pr,
        "entropy_effective_rank": r_entropy,
        "n_tasks": X.shape[0],
        "n_voxels": X.shape[1],
        "U": U,
        "Vt": Vt,
    }


def basis_from(X: np.ndarray, r: int) -> np.ndarray:
    """Top-r right singular vectors (voxel-space basis), shape (r, n_voxels).
    X: (n_tasks, n_voxels)."""
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    r = min(r, Vt.shape[0])
    return Vt[:r]  # (r, n_voxels)


def reconstruction_fraction(X_target: np.ndarray, basis: np.ndarray) -> float:
    """Fraction of X_target's variance reconstructed by projecting onto
    `basis` rows (orthonormal, shape (r, n_voxels)). X_target rows should
    correspond to the SAME tasks in the SAME order as whatever basis was
    fit on (caller's responsibility -- see cv_reconstruction_curve)."""
    proj = X_target @ basis.T @ basis  # (n_tasks, n_voxels)
    resid = X_target - proj
    ss_total = np.sum(X_target**2)
    ss_resid = np.sum(resid**2)
    if ss_total <= 0:
        return np.nan
    return 1.0 - ss_resid / ss_total


def cv_reconstruction_curve(X_train: np.ndarray, X_test: np.ndarray, ranks: list[int]) -> dict:
    """Symmetric cross-validated reconstruction: fit basis on TRAIN,
    evaluate on TEST, and vice versa, average. X_train/X_test must have
    matching task rows (same order, same task identity) -- caller must
    align them (common tasks only) before calling this.
    """
    assert X_train.shape[0] == X_test.shape[0], "task rows must be aligned"
    f_train_to_test = []
    f_test_to_train = []
    for r in ranks:
        basis_tr = basis_from(X_train, r)
        f_train_to_test.append(reconstruction_fraction(X_test, basis_tr))
        basis_te = basis_from(X_test, r)
        f_test_to_train.append(reconstruction_fraction(X_train, basis_te))
    f_train_to_test = np.array(f_train_to_test)
    f_test_to_train = np.array(f_test_to_train)
    f_cv = (f_train_to_test + f_test_to_train) / 2
    return {
        "ranks": np.array(ranks),
        "f_cv": f_cv,
        "f_train_to_test": f_train_to_test,
        "f_test_to_train": f_test_to_train,
    }
