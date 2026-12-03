"""Null models for dimensionality/subspace-stability statistics.

1. random_orthonormal_overlap: chance-level projector overlap between two
   INDEPENDENT random r-dim subspaces of the same ambient voxel space --
   the baseline any real "stability" must beat.
2. spectrum_matched_surrogate: random data sharing the real data's
   eigenvalue spectrum but a random orientation (via random orthogonal
   rotation of the right singular vectors), used to ask whether observed
   subspace stability across splits exceeds what a dataset with the same
   variance-explained profile but no real shared structure would show.
3. task_label_shuffle_null: already implemented inline in
   reliability.py's identification_matrix/rsm_reliability (permuting
   task correspondence between splits) -- re-exported here for a single
   import surface.
4. task_subset_resampling_null: bootstrap over which tasks are included,
   for uncertainty on any rank-growth or stability statistic.
"""

from __future__ import annotations

import numpy as np

from subspaces import projector_overlap


def random_orthonormal_overlap(
    n_voxels: int, r: int, n_reps: int = 500, seed: int = 20260909
) -> np.ndarray:
    """Distribution of projector_overlap between two independent random
    r-dim subspaces of R^n_voxels. For r << n_voxels this concentrates
    near r/n_voxels (chance level)."""
    rng = np.random.default_rng(seed)
    overlaps = np.empty(n_reps)
    for i in range(n_reps):
        A = rng.standard_normal((r, n_voxels))
        B = rng.standard_normal((r, n_voxels))
        UA, _ = np.linalg.qr(A.T)
        UB, _ = np.linalg.qr(B.T)
        overlaps[i] = projector_overlap(UA.T[:r], UB.T[:r])
    return overlaps


def spectrum_matched_surrogate(
    eigenvalues: np.ndarray, n_voxels: int, seed: int = 20260909
) -> np.ndarray:
    """Right singular vectors (n_tasks, n_voxels) for a surrogate dataset
    with the given eigenvalue spectrum but a uniformly random orientation
    in voxel space (random orthonormal rotation). Returns V (n_tasks x
    n_voxels) such that X_surrogate = U diag(sqrt(lambda)) V has the same
    singular spectrum as the real data, no real spatial structure."""
    rng = np.random.default_rng(seed)
    n_tasks = len(eigenvalues)
    # random orthonormal frame in voxel space, project down to n_tasks rows
    A = rng.standard_normal((n_voxels, n_tasks))
    Q, _ = np.linalg.qr(A)
    return Q.T  # (n_tasks, n_voxels), orthonormal rows


def task_subset_resampling_null(
    compute_stat_fn, n_tasks: int, n_boot: int = 500, seed: int = 20260909
) -> np.ndarray:
    """Generic bootstrap: resample task indices with replacement, call
    compute_stat_fn(indices) -> float, return the bootstrap distribution."""
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_tasks, size=n_tasks, replace=True)
        stats[b] = compute_stat_fn(idx)
    return stats


def empirical_p_greater(observed: float, null_dist: np.ndarray) -> float:
    return float((null_dist >= observed).mean())
