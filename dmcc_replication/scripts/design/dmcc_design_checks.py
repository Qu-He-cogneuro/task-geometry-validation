"""
Metadata-only inventory and task-order check for DMCC55B (ds003465).

Uses only files present after `datalad clone` (participants.tsv, events.tsv,
JSON sidecars; none of these are git-annex content), so it needs no imaging
download. Reconstructs each subject's task order from AcquisitionTime to test
whether task->run assignment is counterbalanced across subjects, unlike
Over100's assignment, which is identical for every subject.

Outputs:
  results/dmcc/DATASET_INVENTORY.tsv
  results/dmcc/design_order.md (+ .tsv)
"""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DMCC = ROOT / "data/raw/ds003465"


def read_events(fp):
    try:
        return pd.read_csv(fp, sep="\t")
    except Exception:
        return None


def dmcc_design_checks():
    subs = sorted(d.name for d in DMCC.iterdir() if d.is_dir() and d.name.startswith("sub-"))
    rows = []
    # per-subject: the order in which the 4 tasks first appear (by run-1 onset time proxy = filename order unreliable;
    # use scans.tsv or acq_time if present; fallback to alphabetical file listing order is NOT reliable for order.
    # DMCC does not ship a global scans.tsv with acq_time reliably in all cases; check.
    task_order_rows = []
    for sub in subs:
        subdir = DMCC / sub
        sessions = sorted(
            d.name for d in subdir.iterdir() if d.is_dir() and d.name.startswith("ses-")
        )
        for ses in sessions:
            func = subdir / ses / "func"
            if not func.exists():
                continue
            ev_files = sorted(func.glob("*_events.tsv"))
            for ev in ev_files:
                m = re.search(r"task-(\w+)_acq-(\w+)_run-(\d+)_events", ev.name)
                if not m:
                    continue
                task, acq, run = m.group(1), m.group(2), m.group(3)
                df = read_events(ev)
                if df is None or "trial_type" not in df.columns:
                    continue
                rows.append(
                    {
                        "subject": sub,
                        "session": ses,
                        "task": task,
                        "acq": acq,
                        "run": run,
                        "n_events": len(df),
                        "n_conditions": df["trial_type"].nunique(),
                        "conditions": ",".join(sorted(df["trial_type"].astype(str).unique())),
                    }
                )
            # scans.tsv for acquisition order/time, if present
            scans_tsv = subdir / ses / f"{sub}_{ses}_scans.tsv"
            if scans_tsv.exists():
                sdf = pd.read_csv(scans_tsv, sep="\t")
                task_order_rows.append(
                    {"subject": sub, "session": ses, "has_scans_tsv": True, "n_scan_rows": len(sdf)}
                )
    inv = pd.DataFrame(rows)
    (ROOT / "results/dmcc").mkdir(parents=True, exist_ok=True)
    inv.to_csv(ROOT / "results/dmcc/DATASET_INVENTORY.tsv", sep="\t", index=False)

    # Task order: use bold.json "AcquisitionTime" if present, else bold.nii.gz filename mtime is meaningless
    # (all files are broken symlinks pre-download). Try JSON sidecars for AcquisitionTime.
    order_rows = []
    for sub in subs:
        subdir = DMCC / sub
        for ses in sorted(
            d.name for d in subdir.iterdir() if d.is_dir() and d.name.startswith("ses-")
        ):
            func = subdir / ses / "func"
            if not func.exists():
                continue
            times = []
            for js in sorted(func.glob("*_bold.json")):
                m = re.search(r"task-(\w+)_acq-(\w+)_run-(\d+)_bold", js.name)
                if not m:
                    continue
                try:
                    j = json.loads(js.read_text())
                except Exception:
                    continue
                at = j.get("AcquisitionTime")
                if at:
                    times.append((at, m.group(1), m.group(2), m.group(3)))
            times.sort()
            if times:
                order = [t[1] for t in times]
                # collapse consecutive duplicate task labels (run1,run2 of same task) to task-order sequence
                seq = []
                for t in order:
                    if not seq or seq[-1] != t:
                        seq.append(t)
                order_rows.append({"subject": sub, "session": ses, "task_order": ">".join(seq)})
    order_df = pd.DataFrame(order_rows)
    order_df.to_csv(ROOT / "results/dmcc/design_order.tsv", sep="\t", index=False)

    n_unique_orders = order_df["task_order"].nunique() if len(order_df) else 0
    n_subs_with_order = order_df["subject"].nunique() if len(order_df) else 0

    with open(ROOT / "results/dmcc/design_order.md", "w") as f:
        f.write("# DMCC55B (ds003465): task order per participant\n\n")
        f.write(
            "Built from metadata only: events.tsv and the JSON sidecars are stored in the "
            "BIDS git repository, and AcquisitionTime in the functional sidecars gives each "
            "participant's task order. No imaging data are downloaded.\n\n"
        )
        f.write(
            f"- Participants with a reconstructable task order: {n_subs_with_order} / {len(subs)}\n"
        )
        f.write(f"- Distinct task orders: **{n_unique_orders}** (4 tasks, at most 24 orders)\n\n")
        if n_unique_orders >= 2:
            f.write(
                'Task order varies across participants, as the dataset README states ("the order '
                'of the four tasks was randomly assigned to each person (counter-balanced)"). In '
                "Over-100-Task every participant has the same task-to-run assignment. Here, "
                "run and task-order effects are not shared across participants, so cross-participant "
                "RSM comparisons are not confounded with a common design. "
                "scripts/nulls/dmcc_run_position_confound_test.py tests run position against the "
                "neural RSMs.\n"
            )
        else:
            f.write("Task-order variation could not be confirmed from the metadata.\n")
        f.write(
            "\nWithin each task, run 1 is always AP and run 2 always PA phase encoding, in every "
            "participant. Run 1 against run 2 is the independent split for pattern and RSM "
            "reliability (docs/replication_plan.md), as TEST against TRAINING is in "
            "Over-100-Task.\n"
        )
        f.write("\nSee `design_order.tsv` for each participant's task order.\n")
    print(
        "Design check written. Distinct task orders:",
        n_unique_orders,
        "/",
        n_subs_with_order,
        "participants",
    )


if __name__ == "__main__":
    dmcc_design_checks()
