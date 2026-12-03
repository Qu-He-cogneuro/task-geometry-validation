"""
DMCC55B run-position confound test on the neural RSMs
(docs/replication_plan.md section 4): does per-subject run-position (the ordinal slot, 1-8, that a condition's
run occupied, driven by that subject's randomized task order) predict the
neural RSM, the way Over100's shared run co-occurrence matrix did (r=0.65
TEST / 0.33 TRAINING)?

Because task order is genuinely randomized per subject (docs/dataset.md),
there is no single shared nuisance matrix the way Over100 had -- so this is
tested per-subject, and the *distribution* across subjects is reported.

Outputs: results/dmcc/run_position_confound.tsv (+ appends a section
to design_order.md).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dmcc_common import (
    ROOT,
    list_complete_subjects,
    load_subject_splits,
    center_patterns,
    rsm,
    upper_tri,
    same_task_matrix,
    CONDITIONS,
    TASK_OF,
)

DMCC_RAW = ROOT / "data/raw/ds003465"
TASK_RUN_ORDER = {"mb4AP": 1, "mb4PA": 2}  # run-1=AP, run-2=PA, fixed


def subject_task_order(sub):
    """Reconstruct this subject's task presentation order from BOLD JSON
    AcquisitionTime (same method as scripts/design/dmcc_design_checks.py), returns
    {task: rank} where rank 0 = first task presented."""
    func = DMCC_RAW / sub / "ses-wave1bas" / "func"
    times = []
    for js in sorted(func.glob("*_bold.json")):
        import re

        m = re.search(r"task-(\w+)_acq-(\w+)_run-(\d+)_bold", js.name)
        if not m:
            continue
        try:
            j = json.loads(js.read_text())
        except Exception:
            continue
        at = j.get("AcquisitionTime")
        if at:
            times.append((at, m.group(1)))
    times.sort()
    order = []
    for _, t in times:
        if not order or order[-1] != t:
            order.append(t)
    return {t: i for i, t in enumerate(order)}


def run_position_distance_matrix(conds, task_rank):
    """For conditions i,j: |task_rank(task_i) - task_rank(task_j)|, i.e. how
    far apart in this subject's OWN randomized presentation order the two
    conditions' tasks were. 0 for same-task pairs (always adjacent)."""
    n = len(conds)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ti, tj = TASK_OF[conds[i]], TASK_OF[conds[j]]
            D[i, j] = abs(task_rank.get(ti, 0) - task_rank.get(tj, 0))
    return D


def main():
    subs = list_complete_subjects()
    print(f"Testing run-position confound on {len(subs)} subjects")
    rows = []
    for sub in subs:
        A, B, conds = load_subject_splits(sub)
        Ac, Bc = center_patterns(A), center_patterns(B)
        RA, RB = rsm(Ac), rsm(Bc)
        uA, iu = upper_tri(RA)
        uB, _ = upper_tri(RB)
        avg_rsm_u = (uA + uB) / 2

        task_rank = subject_task_order(sub)
        D = run_position_distance_matrix(conds, task_rank)
        d_u, _ = upper_tri(D)
        C_same = same_task_matrix(conds)
        c_same_u, _ = upper_tri(C_same)

        if np.std(d_u) > 0:
            r_runpos = np.corrcoef(d_u, avg_rsm_u)[0, 1]
        else:
            r_runpos = np.nan
        r_sametask = np.corrcoef(c_same_u, avg_rsm_u)[0, 1]

        rows.append(
            {
                "subject": sub,
                "task_order": ">".join(sorted(task_rank, key=task_rank.get)),
                "corr_run_position_distance_vs_RSM": r_runpos,
                "corr_same_task_vs_RSM": r_sametask,
            }
        )

    df = pd.DataFrame(rows)
    out = ROOT / "results/dmcc/run_position_confound.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(df[["subject", "corr_run_position_distance_vs_RSM", "corr_same_task_vs_RSM"]])
    print(
        "\nMean |corr(run-position-distance, RSM)| =",
        df["corr_run_position_distance_vs_RSM"].abs().mean(),
    )
    print("Mean |corr(same-task, RSM)| =", df["corr_same_task_vs_RSM"].abs().mean())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
