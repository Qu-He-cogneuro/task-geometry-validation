"""Task-diversity (repertoire) growth curves.

As increasingly diverse tasks are added (random order, family-wise order,
or diversity-maximizing order derived from an INDEPENDENT split to avoid
circularity), track how dimensionality metrics evolve with n_tasks:
  - effective rank (participation ratio, entropy rank)
  - r80/r90
  - CV reconstruction summary (mean F_cv over a fixed rank range)
  - leading-subspace stability (projector overlap of the growing-subset
    basis against the full-repertoire basis, or against an independent
    split's basis)
"""

from __future__ import annotations

import numpy as np

from dimensionality import spectral_summary, basis_from
from subspaces import projector_overlap


def random_orders(n_tasks: int, n_orders: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(n_tasks) for _ in range(n_orders)]


def family_wise_orders(task_families: list[str], n_orders: int, seed: int) -> list[np.ndarray]:
    """Randomly order whole families, then randomly order tasks within
    each family, repeated n_orders times."""
    rng = np.random.default_rng(seed)
    families = sorted(set(task_families))
    fam_to_idx = {f: np.where(np.array(task_families) == f)[0] for f in families}
    orders = []
    for _ in range(n_orders):
        fam_order = rng.permutation(families)
        order = []
        for f in fam_order:
            idx = fam_to_idx[f].copy()
            rng.shuffle(idx)
            order.extend(idx.tolist())
        orders.append(np.array(order))
    return orders


def growth_curve_for_order(
    X: np.ndarray,
    order: np.ndarray,
    n_grid: list[int],
    core_rank: int = 5,
    reference_basis: np.ndarray | None = None,
) -> dict:
    """X: (n_tasks, n_voxels) full-repertoire pattern matrix (one split or
    combined, caller decides). order: permutation of task indices.
    n_grid: list of n (number of tasks included) at which to evaluate.

    reference_basis: optional (core_rank, n_voxels) orthonormal basis from
    an INDEPENDENT source (e.g. the other split's full-repertoire SVD) --
    used to measure whether the growing-subset's leading subspace
    converges toward a fixed, independently-defined target rather than
    just self-consistency.
    """
    results = {
        "n": [],
        "participation_ratio": [],
        "entropy_rank": [],
        "r80": [],
        "r90": [],
        "core_overlap_vs_reference": [],
    }
    for n in n_grid:
        if n > len(order):
            continue
        subset = order[:n]
        Xs = X[subset]
        Xs_c = Xs - Xs.mean(axis=1, keepdims=True)
        summ = spectral_summary(Xs_c)
        results["n"].append(n)
        results["participation_ratio"].append(summ["participation_ratio"])
        results["entropy_rank"].append(summ["entropy_effective_rank"])
        results["r80"].append(summ["r80"])
        results["r90"].append(summ["r90"])
        if reference_basis is not None and n >= core_rank:
            Ub = basis_from(Xs_c, core_rank)
            results["core_overlap_vs_reference"].append(
                projector_overlap(Ub, reference_basis[:core_rank])
            )
        else:
            results["core_overlap_vs_reference"].append(np.nan)
    return {k: np.array(v) for k, v in results.items()}
