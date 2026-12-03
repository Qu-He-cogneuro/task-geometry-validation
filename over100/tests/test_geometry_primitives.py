"""Synthetic-data checks of the geometry primitives (no imaging data needed)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dimensionality import basis_from, reconstruction_fraction  # noqa: E402
from reliability import pearson_rowwise, rsm_reliability, spearman_brown_ceiling  # noqa: E402
from subspaces import overlap_all_ranks, projector_overlap, right_basis_all  # noqa: E402


def test_projector_overlap_is_one_for_same_subspace_and_zero_for_orthogonal():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 400))
    U = basis_from(X, 5)
    assert projector_overlap(U, U) == pytest.approx(1.0)
    Y = rng.standard_normal((20, 400))
    Y -= Y @ U.T @ U  # remove the span of U
    assert projector_overlap(U, basis_from(Y, 5)) == pytest.approx(0.0, abs=1e-10)


def test_projector_overlap_cannot_see_task_labels():
    """Shuffling task rows leaves the voxel-space subspace unchanged, so
    subspace overlap alone can never show a task-specific core."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30, 300))
    Xp = X[rng.permutation(30)]
    for r in (1, 3, 5, 10):
        assert projector_overlap(basis_from(X, r), basis_from(Xp, r)) == pytest.approx(1.0)


def test_gram_trick_overlaps_match_direct_svd():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((25, 300))
    Y = X + 0.7 * rng.standard_normal((25, 300))
    fast = overlap_all_ranks(right_basis_all(X, 10), right_basis_all(Y, 10), [1, 2, 5, 10])
    for r, value in fast.items():
        assert value == pytest.approx(
            projector_overlap(basis_from(X, r), basis_from(Y, r)), abs=1e-8
        )


def test_reconstruction_fraction_limits():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((10, 200))
    assert reconstruction_fraction(X, basis_from(X, 10)) == pytest.approx(1.0)
    Y = rng.standard_normal((10, 200))
    B = basis_from(X, 3)
    Y -= Y @ B.T @ B
    assert reconstruction_fraction(Y, B) == pytest.approx(0.0, abs=1e-10)


def test_pearson_rowwise_matches_numpy():
    rng = np.random.default_rng(4)
    A, B = rng.standard_normal((6, 50)), rng.standard_normal((4, 50))
    np.testing.assert_allclose(
        pearson_rowwise(A, B), np.corrcoef(np.vstack([A, B]))[:6, 6:], atol=1e-10
    )


def test_spearman_brown():
    assert spearman_brown_ceiling(0.5) == pytest.approx(2 / 3)
    assert np.isnan(spearman_brown_ceiling(-1.0))


def _two_split_subject(rng, shared, n_tasks=12, n_vox=300, reps=4, noise=1.0):
    """Repetition-level patterns for a TEST and a TRAINING split. With
    shared=True both splits sample the same task patterns; otherwise each
    split has its own independent task patterns."""
    t_test = rng.standard_normal((n_tasks, n_vox))
    t_train = t_test if shared else rng.standard_normal((n_tasks, n_vox))
    rows, meta = [], []
    for split, tasks in (("test", t_test), ("training", t_train)):
        for k in range(n_tasks):
            for _ in range(reps):
                rows.append(tasks[k] + noise * rng.standard_normal(n_vox))
                meta.append({"split": split, "condition": f"task{k:02d}"})
    return np.vstack(rows), pd.DataFrame(meta)


def test_rsm_reliability_detects_shared_geometry_only_when_present():
    rng = np.random.default_rng(5)
    shared = rsm_reliability(*_two_split_subject(rng, shared=True))
    independent = rsm_reliability(*_two_split_subject(rng, shared=False))
    assert shared["pearson_r"] > 0.5
    assert shared["empirical_p"] < 0.01
    assert abs(independent["pearson_r"]) < shared["pearson_r"] - 0.3
