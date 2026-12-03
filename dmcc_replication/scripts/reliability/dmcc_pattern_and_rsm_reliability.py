"""
DMCC55B primary within-subject tests: pattern reliability, task identification,
RSM reliability with same-task residualization + within-task permutation null.

Implements docs/replication_plan.md sections 2-4.
Run only after scripts/representations/build_dmcc_betas.py has produced
beta maps for >=1 subject.

Outputs:
  results/dmcc/PATTERN_RELIABILITY.tsv
  results/dmcc/TASK_IDENTIFICATION.tsv
  results/dmcc/RSM_RELIABILITY_WITHIN_SUBJECT.tsv
"""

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
    residualize,
    CONDITIONS,
)

SEED = 20260910
N_PERM_PRIMARY = 2000
N_PERM_MANTEL = 10000


def pattern_reliability(sub):
    A, B, conds = load_subject_splits(sub)
    Ac, Bc = center_patterns(A), center_patterns(B)
    rows = []
    for i, c in enumerate(conds):
        a, b = Ac[i], Bc[i]
        r = np.corrcoef(a, b)[0, 1]
        rows.append({"subject": sub, "condition": c, "same_condition_r": r})
    return rows, conds, Ac, Bc


def task_identification(Ac, Bc, conds, rng):
    """Split-A pattern used to identify the matching split-B condition by
    max correlation. top-1 accuracy + permutation null (shuffle B labels)."""
    n = len(conds)
    sim = np.corrcoef(np.vstack([Ac, Bc]))[:n, n:]  # rows=A, cols=B
    pred = sim.argmax(axis=1)
    acc = (pred == np.arange(n)).mean()
    null_accs = []
    for _ in range(1000):
        perm = rng.permutation(n)
        null_accs.append((sim[:, perm].argmax(axis=1) == np.arange(n)).mean())
    null_accs = np.array(null_accs)
    p = (1 + (null_accs >= acc).sum()) / (1 + len(null_accs))
    return acc, null_accs.mean(), p


def within_task_permutation_null(conds, Ac, Bc, C_same_task, n_perm, rng):
    """Permute condition labels only within task groups (preserves task
    membership exactly), recompute residualized RSM-upper-tri correlation."""
    task_groups = {}
    for i, c in enumerate(conds):
        task_groups.setdefault(c.split("_")[0], []).append(i)

    RA, RB = rsm(Ac), rsm(Bc)
    uA0, iu = upper_tri(RA)
    uB0, _ = upper_tri(RB)
    c_same0, _ = upper_tri(C_same_task)

    null_r = np.zeros(n_perm)
    for p in range(n_perm):
        perm = np.arange(len(conds))
        for grp in task_groups.values():
            g = np.array(grp)
            perm[g] = rng.permutation(g)
        RB_p = RB[np.ix_(perm, perm)]
        uB_p = RB_p[iu]
        rA_res = residualize(uA0, [c_same0])
        rB_res = residualize(uB_p, [c_same0])
        null_r[p] = np.corrcoef(rA_res, rB_res)[0, 1]
    return null_r


def mantel_null(conds, Ac, Bc, C_same_task, n_perm, rng):
    RA, RB = rsm(Ac), rsm(Bc)
    n = len(conds)
    uA0, iu = upper_tri(RA)
    c_same0, _ = upper_tri(C_same_task)
    rA_res = residualize(uA0, [c_same0])
    null_r = np.zeros(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(n)
        RB_p = RB[np.ix_(perm, perm)]
        uB_p = RB_p[iu]
        rB_res = residualize(uB_p, [c_same0])
        null_r[p] = np.corrcoef(rA_res, rB_res)[0, 1]
    return null_r


def main():
    subs = list_complete_subjects()
    print(f"Found {len(subs)} complete subjects: {subs}")
    if not subs:
        print("No complete subjects yet -- nothing to do.")
        return

    all_pattern_rows = []
    id_rows = []
    rsm_rows = []

    for si, sub in enumerate(subs):
        rng = np.random.default_rng(SEED + si)
        rows, conds, Ac, Bc = pattern_reliability(sub)
        all_pattern_rows.extend(rows)

        acc, null_mean, p_id = task_identification(Ac, Bc, conds, rng)
        id_rows.append(
            {
                "subject": sub,
                "n_conditions": len(conds),
                "top1_acc": acc,
                "chance": 1 / len(conds),
                "null_mean_acc": null_mean,
                "p_perm": p_id,
            }
        )

        C_same = same_task_matrix(conds)
        RA, RB = rsm(Ac), rsm(Bc)
        uA, iu = upper_tri(RA)
        uB, _ = upper_tri(RB)
        raw_r = np.corrcoef(uA, uB)[0, 1]
        c_same_u, _ = upper_tri(C_same)
        uA_res = residualize(uA, [c_same_u])
        uB_res = residualize(uB, [c_same_u])
        controlled_r = np.corrcoef(uA_res, uB_res)[0, 1]

        null_within = within_task_permutation_null(conds, Ac, Bc, C_same, N_PERM_PRIMARY, rng)
        p_within = (1 + (null_within >= controlled_r).sum()) / (1 + len(null_within))

        null_mantel = mantel_null(conds, Ac, Bc, C_same, N_PERM_MANTEL, rng)
        p_mantel = (1 + (null_mantel >= controlled_r).sum()) / (1 + len(null_mantel))

        rsm_rows.append(
            {
                "subject": sub,
                "n_conditions": len(conds),
                "raw_r": raw_r,
                "run_controlled_r": controlled_r,
                "null_within_task_perm_mean": null_within.mean(),
                "null_within_task_perm_95pct": np.percentile(null_within, 95),
                "p_within_task_perm": p_within,
                "null_mantel_mean": null_mantel.mean(),
                "null_mantel_95pct": np.percentile(null_mantel, 95),
                "p_mantel": p_mantel,
            }
        )
        print(
            f"{sub}: raw_r={raw_r:.4f} controlled_r={controlled_r:.4f} "
            f"p_within={p_within:.4f} p_mantel={p_mantel:.4f} id_acc={acc:.3f}"
        )

    out = ROOT / "results/dmcc"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_pattern_rows).to_csv(out / "PATTERN_RELIABILITY.tsv", sep="\t", index=False)
    pd.DataFrame(id_rows).to_csv(out / "TASK_IDENTIFICATION.tsv", sep="\t", index=False)
    pd.DataFrame(rsm_rows).to_csv(out / "RSM_RELIABILITY_WITHIN_SUBJECT.tsv", sep="\t", index=False)
    print(
        "Wrote PATTERN_RELIABILITY.tsv, TASK_IDENTIFICATION.tsv, RSM_RELIABILITY_WITHIN_SUBJECT.tsv"
    )


if __name__ == "__main__":
    main()
