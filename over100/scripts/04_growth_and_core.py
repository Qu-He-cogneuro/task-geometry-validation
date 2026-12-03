"""Task-diversity growth, stability of a leading core, and core/periphery fractions.

For each participant:
  - growth curves in random and family-wise task order (effective rank, r80/r90, overlap of
    the core with an independent reference, as a function of the number of tasks);
  - stability of the core: projector overlap between TEST- and TRAINING-derived bases at
    ranks 1..20, against a random-subspace null;
  - core and periphery fractions at a representative rank, with periphery reliability
    across blocks.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import build_native_gm_mask, load_subject_matrix, native_gm_mask_path  # noqa: E402
from reliability import build_split_patterns  # noqa: E402
from dimensionality import basis_from  # noqa: E402
from subspaces import stability_curve, projector_overlap  # noqa: E402
from nulls import random_orthonormal_overlap  # noqa: E402
from growth_curves import random_orders, family_wise_orders, growth_curve_for_order  # noqa: E402
from core_periphery import core_periphery_fractions, periphery_reliability  # noqa: E402
from plotting import savefig  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SEED = 20260909
CORE_RANKS = list(range(1, 21))
N_GRID = [10, 20, 30, 40, 50, 60, 70, 80, 90, 103]
N_RANDOM_ORDERS = 200
N_FAMILY_ORDERS = 200


def ensure_mask(subject: str, idx: pd.DataFrame) -> Path:
    mask_path = native_gm_mask_path(ROOT, subject)
    if not mask_path.exists():
        ref = idx[idx["subject"] == subject].iloc[0]["beta_path"]
        mask_path = build_native_gm_mask(ROOT, subject, beta_ref_path=ref)
    return mask_path


def aligned_test_train(sub, idx):
    mask_path = ensure_mask(sub, idx)
    data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)
    splits = build_split_patterns(data, meta, center_across_tasks=True)
    test_conds, X_test = splits["test"]
    train_conds, X_train = splits["training"]
    common = sorted(set(test_conds) & set(train_conds))
    ti = [test_conds.index(c) for c in common]
    tj = [train_conds.index(c) for c in common]
    return X_test[ti], X_train[tj], common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()

    idx = load_repeat_index(ROOT)
    subjects = args.subjects or sorted(idx["subject"].unique())
    task_inv = pd.read_csv(ROOT / "results" / "TASK_INVENTORY.tsv", sep="\t")
    family_map = dict(zip(task_inv["task"], task_inv["provisional_category"]))

    fig_dir = ROOT / "figures"
    (fig_dir / "growth").mkdir(parents=True, exist_ok=True)
    (fig_dir / "core").mkdir(parents=True, exist_ok=True)
    results_dir = ROOT / "results"
    (results_dir / "dimensionality").mkdir(parents=True, exist_ok=True)
    (results_dir / "core").mkdir(parents=True, exist_ok=True)

    growth_rows = []
    stability_rows = []
    core_periphery_rows = []

    for sub in subjects:
        print(f"\n=== {sub} ===")
        X_test, X_train, common = aligned_test_train(sub, idx)
        n_tasks, n_voxels = X_test.shape
        families = [family_map.get(c, "unclassified") for c in common]

        # ---- stability of the core: TEST basis vs TRAINING basis ----
        U_test_full = basis_from(X_test, max(CORE_RANKS))
        U_train_full = basis_from(X_train, max(CORE_RANKS))
        stab = stability_curve(U_test_full, U_train_full, CORE_RANKS)
        null_means, null_95 = [], []
        for r in CORE_RANKS:
            null_dist = random_orthonormal_overlap(n_voxels, r, n_reps=100, seed=SEED)
            null_means.append(null_dist.mean())
            null_95.append(np.percentile(null_dist, 95))
        for i, r in enumerate(CORE_RANKS):
            stability_rows.append(
                {
                    "subject": sub,
                    "rank": r,
                    "overlap_test_vs_train": stab["overlap"][i],
                    "mean_principal_angle_deg": stab["mean_principal_angle_deg"][i],
                    "null_overlap_mean": null_means[i],
                    "null_overlap_95pct": null_95[i],
                    "above_null": stab["overlap"][i] > null_95[i],
                }
            )

        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.plot(
            CORE_RANKS,
            stab["overlap"],
            "o-",
            color="darkblue",
            label="observed (TEST vs TRAINING basis)",
        )
        ax.plot(CORE_RANKS, null_means, "--", color="gray", label="null mean")
        ax.fill_between(
            CORE_RANKS, null_means, null_95, color="gray", alpha=0.3, label="null 95th pct"
        )
        ax.set_xlabel("candidate core rank r")
        ax.set_ylabel("projector overlap")
        ax.set_title(f"{sub}: leading-subspace stability vs null")
        ax.legend(fontsize=8)
        savefig(fig, fig_dir / "core" / f"11_core_rank_stability_{sub}.png")

        # ---- task-diversity growth curves (random order) ----
        # Use X_test (fewer reps but independent per-task estimate) fit against
        # an independent reference basis derived from X_train's FULL-repertoire SVD,
        # to check whether growing subsets of TEST tasks converge toward the
        # TRAINING-defined core (avoids circularity: order/subset selection uses
        # no neural information here (random), and the reference target comes
        # from the OTHER split).
        core_rank_ref = 5  # representative small core rank for the growth-curve reference check
        ref_basis = basis_from(X_train, core_rank_ref)
        orders = random_orders(n_tasks, N_RANDOM_ORDERS, seed=SEED)
        curves = [
            growth_curve_for_order(
                X_test, order, N_GRID, core_rank=core_rank_ref, reference_basis=ref_basis
            )
            for order in orders
        ]
        for n_i, n in enumerate(N_GRID):
            vals = {
                k: np.array([c[k][n_i] for c in curves if n_i < len(c["n"])])
                for k in [
                    "participation_ratio",
                    "entropy_rank",
                    "r80",
                    "r90",
                    "core_overlap_vs_reference",
                ]
            }
            growth_rows.append(
                {
                    "subject": sub,
                    "order_type": "random",
                    "n": n,
                    **{f"{k}_mean": np.nanmean(v) for k, v in vals.items()},
                    **{f"{k}_std": np.nanstd(v) for k, v in vals.items()},
                }
            )

        fam_orders = family_wise_orders(families, N_FAMILY_ORDERS, seed=SEED)
        fam_curves = [
            growth_curve_for_order(
                X_test, order, N_GRID, core_rank=core_rank_ref, reference_basis=ref_basis
            )
            for order in fam_orders
        ]
        for n_i, n in enumerate(N_GRID):
            vals = {
                k: np.array([c[k][n_i] for c in fam_curves if n_i < len(c["n"])])
                for k in [
                    "participation_ratio",
                    "entropy_rank",
                    "r80",
                    "r90",
                    "core_overlap_vs_reference",
                ]
            }
            growth_rows.append(
                {
                    "subject": sub,
                    "order_type": "family_wise",
                    "n": n,
                    **{f"{k}_mean": np.nanmean(v) for k, v in vals.items()},
                    **{f"{k}_std": np.nanstd(v) for k, v in vals.items()},
                }
            )

        # ---- core/periphery (same representative core rank) ----
        U_core = basis_from((X_test + X_train) / 2, core_rank_ref)
        cp_test = core_periphery_fractions(X_test, U_core)
        cp_train = core_periphery_fractions(X_train, U_core)
        periph_rel = periphery_reliability(
            cp_test["periphery_patterns"], cp_train["periphery_patterns"]
        )
        for i, cond in enumerate(common):
            core_periphery_rows.append(
                {
                    "subject": sub,
                    "condition": cond,
                    "core_rank": core_rank_ref,
                    "core_fraction_test": cp_test["core_fraction"][i],
                    "core_fraction_train": cp_train["core_fraction"][i],
                    "periphery_fraction_test": cp_test["periphery_fraction"][i],
                    "periphery_fraction_train": cp_train["periphery_fraction"][i],
                    "periphery_reliability_r": periph_rel[i],
                }
            )

    growth_df = pd.DataFrame(growth_rows)
    growth_df.to_csv(
        results_dir / "dimensionality" / "task_growth_curves.tsv", sep="\t", index=False
    )

    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(results_dir / "core" / "core_stability.tsv", sep="\t", index=False)

    cp_df = pd.DataFrame(core_periphery_rows)
    cp_df.to_csv(results_dir / "core" / "core_periphery.tsv", sep="\t", index=False)

    # combined growth-curve figure (random order, entropy rank, all subjects)
    fig, ax = plt.subplots(figsize=(9, 6))
    for sub in subjects:
        sub_df = growth_df[(growth_df.subject == sub) & (growth_df.order_type == "random")]
        ax.errorbar(
            sub_df["n"],
            sub_df["entropy_rank_mean"],
            yerr=sub_df["entropy_rank_std"],
            marker="o",
            ms=3,
            capsize=2,
            label=sub,
        )
    ax.set_xlabel("number of tasks (n)")
    ax.set_ylabel("entropy effective rank")
    ax.set_title("Task-diversity growth curve (random order)")
    ax.legend(fontsize=8)
    savefig(fig, fig_dir / "growth" / "07_rank_growth_random_tasks.png")

    fig2, ax2 = plt.subplots(figsize=(9, 6))
    for sub in subjects:
        sub_df = growth_df[(growth_df.subject == sub) & (growth_df.order_type == "family_wise")]
        ax2.errorbar(
            sub_df["n"],
            sub_df["entropy_rank_mean"],
            yerr=sub_df["entropy_rank_std"],
            marker="o",
            ms=3,
            capsize=2,
            label=sub,
        )
    ax2.set_xlabel("number of tasks (n)")
    ax2.set_ylabel("entropy effective rank")
    ax2.set_title("Task-diversity growth curve (family-wise order)")
    ax2.legend(fontsize=8)
    savefig(fig2, fig_dir / "growth" / "08_rank_growth_families.png")

    fig3, ax3 = plt.subplots(figsize=(9, 6))
    for sub in subjects:
        sub_df = growth_df[(growth_df.subject == sub) & (growth_df.order_type == "random")]
        ax3.errorbar(
            sub_df["n"],
            sub_df["core_overlap_vs_reference_mean"],
            yerr=sub_df["core_overlap_vs_reference_std"],
            marker="o",
            ms=3,
            capsize=2,
            label=sub,
        )
    ax3.set_xlabel("number of tasks (n, from TEST split)")
    ax3.set_ylabel(f"overlap with TRAINING-defined rank-{5} reference core")
    ax3.set_title("Core convergence as task diversity grows")
    ax3.legend(fontsize=8)
    savefig(fig3, fig_dir / "core" / "09_core_convergence.png")

    print(f"\nSaved task_growth_curves.tsv, core_stability.tsv, core_periphery.tsv")
    return growth_df, stability_df, cp_df


if __name__ == "__main__":
    main()
