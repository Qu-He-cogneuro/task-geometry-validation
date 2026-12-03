"""Synthetic-data checks of the DMCC helpers and the primary null (no imaging data needed)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dmcc_common import (  # noqa: E402
    CONDITIONS,
    center_patterns,
    residualize,
    rsm,
    same_task_matrix,
    upper_tri,
)

_spec = importlib.util.spec_from_file_location(
    "dmcc_reliability", ROOT / "scripts/reliability/dmcc_pattern_and_rsm_reliability.py"
)
rel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)


def test_center_patterns_removes_row_and_column_means():
    m = center_patterns(np.random.default_rng(0).standard_normal((13, 200)) + 5.0)
    np.testing.assert_allclose(m.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(m.mean(axis=0), 0, atol=1e-12)


def test_same_task_matrix_for_conditions():
    C = same_task_matrix(CONDITIONS)
    upper, _ = upper_tri(C)
    # Stroop 2, Cuedts 2, Axcpt 6, Stern 3 conditions -> 1 + 1 + 15 + 3 same-task pairs
    assert upper.size == 78 and upper.sum() == 20


def test_residualize_is_orthogonal_to_intercept_and_nuisance():
    rng = np.random.default_rng(1)
    nuisance = rng.integers(0, 2, 78).astype(float)
    y = 3.0 + 2.0 * nuisance + rng.standard_normal(78)
    res = residualize(y, [nuisance])
    assert abs(res.sum()) < 1e-9 and abs(res @ nuisance) < 1e-9


def _controlled_r(A, B, c_same_u):
    uA, _ = upper_tri(rsm(A))
    uB, _ = upper_tri(rsm(B))
    return np.corrcoef(residualize(uA, [c_same_u]), residualize(uB, [c_same_u]))[0, 1]


def _p_within(rng, condition_specific, noise_sd=0.5, n_vox=200, n_perm=300):
    """Split A/B patterns that share either condition-specific structure or
    only task-level templates; returns the within-task-permutation p-value."""
    conds = CONDITIONS
    tasks = sorted({c.split("_")[0] for c in conds})
    template = {t: rng.standard_normal(n_vox) for t in tasks}
    own = rng.standard_normal((len(conds), n_vox))

    def split():
        cond_part = own if condition_specific else rng.standard_normal((len(conds), n_vox))
        return np.vstack(
            [
                template[c.split("_")[0]] + cond_part[i] + noise_sd * rng.standard_normal(n_vox)
                for i, c in enumerate(conds)
            ]
        )

    A, B = center_patterns(split()), center_patterns(split())
    C = same_task_matrix(conds)
    c_u, _ = upper_tri(C)
    obs = _controlled_r(A, B, c_u)
    null = rel.within_task_permutation_null(conds, A, B, C, n_perm, rng)
    return (1 + (null >= obs).sum()) / (1 + n_perm)


def test_within_task_null_separates_condition_geometry_from_task_structure():
    """Task-level structure alone must not pass the strict null; reproducible
    condition-specific geometry should pass it in nearly every subject when
    noise is moderate. (With noise as large as the condition signal, about 70%
    of synthetic subjects pass: the null is deliberately strict.)"""
    rng = np.random.default_rng(2)
    p_signal = [_p_within(rng, condition_specific=True) for _ in range(20)]
    p_task_only = [_p_within(rng, condition_specific=False) for _ in range(20)]
    assert np.mean(np.array(p_signal) < 0.05) >= 0.9
    assert np.mean(np.array(p_task_only) < 0.05) <= 0.2
