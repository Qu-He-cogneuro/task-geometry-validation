"""Convert BIDS events.tsv files into SPM12 'multiple conditions' .mat files.

One .mat per run, with cell arrays `names`, `onsets`, `durations` (units =
seconds, matching how the SPM batch's `timing.units` will be set). All
trial_types present in that run become conditions, INCLUDING FeedbackPos
(it is modeled as a regressor for variance control, but is excluded
downstream from the task-activation matrix X_subject and from
task-vs-baseline contrasts -- see docs/analysis_units.md).

Also writes results/dimensionality-independent bookkeeping:
  data/interim/spm_conditions/condition_index.tsv
    subject, run, split, n_conditions, conditions (semicolon-joined)
"""

import re
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ds002306"
OUT = ROOT / "data" / "interim" / "spm_conditions"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    events_files = sorted(RAW.glob("sub-*/func/*_events.tsv"))
    if len(events_files) != 108:
        print(
            f"WARNING: expected 108 events.tsv (full dataset), found {len(events_files)} "
            f"(download likely still in progress) -- processing what's available."
        )

    index_rows = []
    for ef in events_files:
        m = re.match(r"(sub-\d+)_task-(\w+)_run-(\d+)_events\.tsv", ef.name)
        sub, split, run = m.groups()
        df = pd.read_csv(ef, sep="\t")
        df.columns = [c.strip() for c in df.columns]

        conditions = {}
        for tt, g in df.groupby("trial_type"):
            conditions[tt] = (g["onset"].to_numpy(dtype=float), g["duration"].to_numpy(dtype=float))

        names = sorted(conditions.keys())
        onsets = [conditions[n][0] for n in names]
        durations = [conditions[n][1] for n in names]

        # MATLAB cell arrays: use object arrays of shape (1, n)
        names_arr = np.empty((1, len(names)), dtype=object)
        onsets_arr = np.empty((1, len(names)), dtype=object)
        durations_arr = np.empty((1, len(names)), dtype=object)
        for i, n in enumerate(names):
            names_arr[0, i] = n
            onsets_arr[0, i] = onsets[i].reshape(1, -1)
            durations_arr[0, i] = durations[i].reshape(1, -1)

        sub_dir = OUT / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        out_path = sub_dir / f"{sub}_task-{split}_run-{run}_conditions.mat"
        savemat(out_path, {"names": names_arr, "onsets": onsets_arr, "durations": durations_arr})

        index_rows.append(
            {
                "subject": sub,
                "split": split,
                "run": run,
                "n_conditions": len(names),
                "conditions": ";".join(names),
                "mat_path": str(out_path.relative_to(ROOT)),
            }
        )

    idx_path = OUT / "condition_index.tsv"
    with open(idx_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["subject", "split", "run", "n_conditions", "conditions", "mat_path"]
        )
        w.writeheader()
        for r in index_rows:
            w.writerow(r)
    print(f"Wrote {len(index_rows)} condition files to {OUT}")
    print(f"Index: {idx_path}")


if __name__ == "__main__":
    main()
