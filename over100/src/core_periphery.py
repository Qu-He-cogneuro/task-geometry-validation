"""Core/periphery decomposition. Meaningful only if the leading core is
stable across blocks (src/subspaces.py); this module does not check that
itself, it computes the quantities needed to evaluate it.

For a candidate core projector (given as an orthonormal basis U_core,
shape (r, n_voxels)):
  x_core = P_core x        (projection onto the core subspace)
  x_periphery = x - x_core (residual)
  core_fraction = ||x_core||^2 / ||x||^2  per task pattern

Periphery reliability is the critical check: is (I - P_core) x
reproducible across independent splits, or is it noise?
"""

from __future__ import annotations

import numpy as np


def core_periphery_fractions(X: np.ndarray, U_core: np.ndarray) -> dict:
    """X: (n_tasks, n_voxels) patterns (already appropriately centered).
    U_core: (r, n_voxels) orthonormal core basis.
    Returns per-task core/periphery squared-norm fractions."""
    proj = X @ U_core.T @ U_core  # (n_tasks, n_voxels), = x_core
    core_norm2 = np.sum(proj**2, axis=1)
    total_norm2 = np.sum(X**2, axis=1)
    periphery = X - proj
    periphery_norm2 = np.sum(periphery**2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        core_frac = np.where(total_norm2 > 0, core_norm2 / total_norm2, np.nan)
        periph_frac = np.where(total_norm2 > 0, periphery_norm2 / total_norm2, np.nan)
    return {
        "core_norm2": core_norm2,
        "periphery_norm2": periphery_norm2,
        "total_norm2": total_norm2,
        "core_fraction": core_frac,
        "periphery_fraction": periph_frac,
        "periphery_patterns": periphery,  # (n_tasks, n_voxels) -- for reliability checks
    }


def periphery_reliability(periphery_test: np.ndarray, periphery_train: np.ndarray) -> np.ndarray:
    """Per-task correlation between TEST and TRAINING periphery residuals
    (rows must correspond to the same tasks in the same order)."""
    assert periphery_test.shape == periphery_train.shape
    n = periphery_test.shape[0]
    r = np.empty(n)
    for i in range(n):
        a = periphery_test[i] - periphery_test[i].mean()
        b = periphery_train[i] - periphery_train[i].mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        r[i] = (a @ b) / denom if denom > 0 else np.nan
    return r
