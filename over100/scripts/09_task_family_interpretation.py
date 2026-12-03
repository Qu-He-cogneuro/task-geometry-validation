"""Descriptive task-family interpretation of the geometry.

Uses heuristic, keyword-based task-family labels from results/TASK_INVENTORY.tsv (not the
dataset authors' labels). Clustering is descriptive and is not used as evidence about rank.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import native_gm_mask_path, load_subject_matrix  # noqa: E402
from reliability import build_split_patterns  # noqa: E402
from dimensionality import basis_from  # noqa: E402


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    task_inv = pd.read_csv(ROOT / "results" / "TASK_INVENTORY.tsv", sep="\t")
    family_map = dict(zip(task_inv["task"], task_inv["provisional_category"]))

    core_rank = 5
    rows = []
    for sub in subjects:
        mask_path = native_gm_mask_path(ROOT, sub)
        data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)
        splits = build_split_patterns(data, meta, center_across_tasks=True)
        test_conds, X_test = splits["test"]
        train_conds, X_train = splits["training"]
        common = sorted(set(test_conds) & set(train_conds))
        ti = [test_conds.index(c) for c in common]
        tj = [train_conds.index(c) for c in common]
        X_all = (X_test[ti] + X_train[tj]) / 2

        U_core = basis_from(X_all, core_rank)
        proj = X_all @ U_core.T  # (n_tasks, core_rank) coordinates in the core
        for i, cond in enumerate(common):
            rows.append(
                {
                    "subject": sub,
                    "condition": cond,
                    "task_family_provisional": family_map.get(cond, "unclassified"),
                    **{f"core_dim_{d+1}": proj[i, d] for d in range(core_rank)},
                }
            )

    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "core" / "task_family_core_coordinates.tsv"
    df.to_csv(out_path, sep="\t", index=False)

    # descriptive: mean core-dimension profile per family (secondary interpretation only)
    fam_means = df.groupby("task_family_provisional")[
        [f"core_dim_{d+1}" for d in range(core_rank)]
    ].mean()
    fam_means["n_task_instances"] = df.groupby("task_family_provisional").size()
    print(fam_means.round(3).to_string())
    fam_means.to_csv(ROOT / "results" / "core" / "task_family_core_means.tsv", sep="\t")
    print(f"\nSaved {out_path} and task_family_core_means.tsv")
    print(
        "\nNOTE: task_family_provisional labels are heuristic/keyword-based (see "
        "results/TASK_INVENTORY.tsv notes), NOT author-provided categories. Treat this as "
        "secondary/exploratory interpretation only, not evidence for rank."
    )


if __name__ == "__main__":
    main()
