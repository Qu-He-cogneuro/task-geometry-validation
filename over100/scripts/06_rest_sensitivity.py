"""Sensitivity to the rest conditions: the main reliability and dimensionality statistics
without RestOpen and RestClose (101 active tasks), compared with all 103 tasks, from the
cached per-participant matrices.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import native_gm_mask_path, load_subject_matrix  # noqa: E402
from reliability import identification_matrix, rsm_reliability, build_split_patterns  # noqa: E402
from dimensionality import spectral_summary, cv_reconstruction_curve  # noqa: E402

BASELINE = {"RestOpen", "RestClose"}


def main():
    idx = load_repeat_index(ROOT)
    subjects = sorted(idx["subject"].unique())
    rows = []
    for sub in subjects:
        mask_path = native_gm_mask_path(ROOT, sub)
        data, meta = load_subject_matrix(ROOT, sub, idx, mask_path)

        for label, meta_use, data_use in [
            ("all_103", meta, data),
            (
                "101_active_only",
                meta[~meta["condition"].isin(BASELINE)].reset_index(drop=False),
                None,
            ),
        ]:
            if label == "101_active_only":
                keep_idx = meta_use["index"].to_numpy()
                meta_use = meta_use.drop(columns=["index"]).reset_index(drop=True)
                data_use = data[keep_idx]

            id_res = identification_matrix(data_use, meta_use, center_across_tasks=True)
            rsm_res = rsm_reliability(data_use, meta_use, center_across_tasks=True)

            splits = build_split_patterns(data_use, meta_use, center_across_tasks=True)
            test_conds, X_test = splits["test"]
            train_conds, X_train = splits["training"]
            common = sorted(set(test_conds) & set(train_conds))
            ti = [test_conds.index(c) for c in common]
            tj = [train_conds.index(c) for c in common]
            X_test_a = X_test[ti]
            X_train_a = X_train[tj]
            cv = cv_reconstruction_curve(X_train_a, X_test_a, [5, 10, 20, 30, 50])

            rows.append(
                {
                    "subject": sub,
                    "task_set": label,
                    "n_tasks": id_res["n_tasks"],
                    "top1_acc": id_res["top1_acc"],
                    "null_top1_95pct": id_res["null_top1_95pct"],
                    "diag_minus_offdiag": id_res["diag"].mean() - id_res["off_diag_mean"],
                    "rsm_pearson_r": rsm_res["pearson_r"],
                    "rsm_empirical_p": rsm_res["empirical_p"],
                    "f_cv_at_20": cv["f_cv"][2],
                    "f_cv_at_50": cv["f_cv"][4],
                }
            )
        print(f"{sub} done")

    df = pd.DataFrame(rows)
    out_path = ROOT / "results" / "REST_SENSITIVITY.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    print(df.to_string())
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
