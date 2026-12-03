"""Shared utilities for DMCC55B RSM/reliability/dimensionality analysis.

Implements the representation and centring rules specified in
docs/replication_plan.md. Import-only module, no side effects.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIV = ROOT / "data/derivatives/dmcc"

CONDITIONS = [
    "Stroop_Con",
    "Stroop_InCon",
    "Cuedts_Congruent",
    "Cuedts_Incongruent",
    "Axcpt_AX",
    "Axcpt_AY",
    "Axcpt_BX",
    "Axcpt_BY",
    "Axcpt_Ang",
    "Axcpt_Bng",
    "Stern_NN",
    "Stern_NP",
    "Stern_RN",
]
TASK_OF = {c: c.split("_")[0] for c in CONDITIONS}


def list_complete_subjects():
    subs = []
    for d in sorted(DERIV.iterdir()):
        if d.is_dir() and (d / "betas_complete.flag").exists():
            subs.append(d.name)
    return subs


def load_subject_splits(sub, conditions=CONDITIONS):
    """Returns (A, B, conds_common) where A,B are (n_cond, n_voxel) float32
    arrays restricted to conditions present in BOTH splits for this subject,
    in a fixed, sorted (per `conditions` order) sequence."""
    sub_dir = DERIV / sub
    condsA = json.loads((sub_dir / "splitA_conditions.json").read_text())
    condsB = json.loads((sub_dir / "splitB_conditions.json").read_text())
    common = [c for c in conditions if c in condsA and c in condsB]
    A_full = np.load(sub_dir / "splitA_betas.npy")
    B_full = np.load(sub_dir / "splitB_betas.npy")
    idxA = {c: i for i, c in enumerate(condsA)}
    idxB = {c: i for i, c in enumerate(condsB)}
    A = np.stack([A_full[idxA[c]] for c in common], axis=0)
    B = np.stack([B_full[idxB[c]] for c in common], axis=0)
    return A, B, common


def center_patterns(mat):
    """Centring order (docs/replication_plan.md, section 2):
    1) per-pattern (row) voxel-mean centring
    2) across-condition (per-voxel/column) centring, within this split
    mat: (n_cond, n_voxel)"""
    m = mat - mat.mean(axis=1, keepdims=True)
    m = m - m.mean(axis=0, keepdims=True)
    return m


def rsm(mat):
    """Pearson correlation RSM among rows of mat (n_cond, n_voxel)."""
    m = mat - mat.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    mn = m / norm
    return mn @ mn.T


def upper_tri(mat):
    n = mat.shape[0]
    iu = np.triu_indices(n, k=1)
    return mat[iu], iu


def same_task_matrix(conds):
    n = len(conds)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if TASK_OF[conds[i]] == TASK_OF[conds[j]]:
                C[i, j] = 1.0
    return C


def residualize(vec, nuisance_vecs):
    """OLS-residualize vec (1D) on one or more nuisance vectors (list of 1D
    arrays of same length), returns residuals. Adds intercept."""
    X = np.column_stack([np.ones_like(vec)] + list(nuisance_vecs))
    beta, *_ = np.linalg.lstsq(X, vec, rcond=None)
    return vec - X @ beta
