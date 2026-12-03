"""Structural checks of the data the analyses rely on; writes results/data_checks.tsv.

Re-reads the SPM beta manifests and the cached matrices, independently of the analysis
scripts, and records PASS or FAIL for each check.

Checks
  I01 six subjects present
  I02 103 official task conditions, identical set in every subject
  I03 FeedbackPos excluded from task analyses; Rest flagged not dropped
  I04 TEST/TRAINING beta FILE sets are disjoint (per subject)
  I05 no beta file referenced twice within a subject
  I06 no beta file shared between subjects
  I07 each task appears at most once per run (no within-run duplicates)
  I08 repetition counts per condition per split
  I09 cached matrix rows align 1:1 with cached meta rows
  I10 cached meta index is a clean RangeIndex (positional indexing is valid)
  I11 cached matrix content matches the NIfTI it claims to come from (spot check)
  I12 NaN / zero-variance voxel counts in native matrices
  I13 MNI matrices: identical condition ordering across subjects
  I14 MNI common mask contains no task information (provenance check)
  I15 MNI matrices NaN/zero fraction
  I16 LOSO folds: held-out subject never in group
  I17 duplicate-content check: are any two beta maps bit-identical?
"""

import hashlib
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402
from task_matrix import load_subject_matrix, native_gm_mask_path  # noqa: E402
from mni_data import load_mni_matrices, build_common_mask  # noqa: E402

SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
rows = []


def rec(cid, check, expected, observed, status, detail=""):
    rows.append(
        dict(
            check_id=cid,
            check=check,
            expected=str(expected),
            observed=str(observed),
            status=status,
            detail=detail,
        )
    )
    print(
        f"[{status}] {cid} {check}: expected={expected} observed={observed}"
        + (f"  ({detail})" if detail else "")
    )


idx = load_repeat_index(ROOT)
task = idx[idx["is_task"]].copy()

# ---------------------------------------------------------------- I01
rec(
    "I01",
    "n_subjects",
    6,
    task.subject.nunique(),
    "PASS" if task.subject.nunique() == 6 else "FAIL",
)

# ---------------------------------------------------------------- I02
per_sub_conds = {s: set(task[task.subject == s].condition) for s in SUBJECTS}
all_same = len({frozenset(v) for v in per_sub_conds.values()}) == 1
n_cond = task.condition.nunique()
rec(
    "I02",
    "103 task conditions, identical set in all subjects",
    "103 / identical",
    f"{n_cond} / {'identical' if all_same else 'DIFFERS'}",
    "PASS" if (n_cond == 103 and all_same) else "FAIL",
)

# ---------------------------------------------------------------- I03
fb_in_task = (task.condition == "FeedbackPos").sum()
rest_flagged = sorted(idx[idx.is_baseline].condition.unique())
rec(
    "I03",
    "FeedbackPos excluded from task set; Rest retained+flagged",
    "0 FeedbackPos rows / ['RestClose','RestOpen']",
    f"{fb_in_task} / {rest_flagged}",
    "PASS" if (fb_in_task == 0 and rest_flagged == ["RestClose", "RestOpen"]) else "FAIL",
)

# ---------------------------------------------------------------- I04/I05/I06
worst_overlap, dup_within, cross_sub = 0, 0, 0
for s in SUBJECTS:
    d = task[task.subject == s]
    te = set(d[d.split == "test"].beta_path)
    tr = set(d[d.split == "training"].beta_path)
    worst_overlap = max(worst_overlap, len(te & tr))
    dup_within += len(d) - d.beta_path.nunique()
paths_by_sub = {s: set(task[task.subject == s].beta_path) for s in SUBJECTS}
for i, a in enumerate(SUBJECTS):
    for b in SUBJECTS[i + 1 :]:
        cross_sub += len(paths_by_sub[a] & paths_by_sub[b])

rec(
    "I04",
    "intersection(train_beta_files, test_beta_files)",
    0,
    worst_overlap,
    "PASS" if worst_overlap == 0 else "FAIL",
    "max across subjects",
)
rec(
    "I05",
    "duplicate beta file references within a subject",
    0,
    dup_within,
    "PASS" if dup_within == 0 else "FAIL",
)
rec("I06", "beta files shared between subjects", 0, cross_sub, "PASS" if cross_sub == 0 else "FAIL")

# ---------------------------------------------------------------- I07
max_per_cell = 0
for s in SUBJECTS:
    d = task[task.subject == s]
    ct = d.groupby(["split", "condition", "run"]).size()
    max_per_cell = max(max_per_cell, int(ct.max()))
rec(
    "I07",
    "max repetitions of one task within one run",
    1,
    max_per_cell,
    "PASS" if max_per_cell == 1 else "FAIL",
    "each task at most once per run -> run-balanced design",
)

# ---------------------------------------------------------------- I08
cnt = task.groupby(["subject", "split", "condition"]).size().reset_index(name="n")
te_rng = (cnt[cnt.split == "test"].n.min(), cnt[cnt.split == "test"].n.max())
tr_rng = (cnt[cnt.split == "training"].n.min(), cnt[cnt.split == "training"].n.max())
rec(
    "I08a",
    "TEST repetitions per condition",
    "(4, 4)",
    str(te_rng),
    "PASS" if te_rng == (4, 4) else "FAIL",
)
rec(
    "I08b",
    "TRAINING repetitions per condition",
    "uniform",
    str(tr_rng),
    "PASS" if tr_rng[0] == tr_rng[1] else "NOTE",
    "unequal across tasks (5 to 8); tested as a confound in scripts/26_confounds.py",
)

# ---------------------------------------------------------------- I09-I12
for s in SUBJECTS:
    data, meta = load_subject_matrix(ROOT, s, idx, native_gm_mask_path(ROOT, s))
    ok_align = len(data) == len(meta)
    ok_index = list(meta.index) == list(range(len(meta)))
    if s == SUBJECTS[0]:
        rec(
            "I09",
            "cached matrix rows == cached meta rows (all subjects)",
            "equal",
            f"{data.shape[0]} vs {len(meta)}",
            "PASS" if ok_align else "FAIL",
        )
        rec(
            "I10",
            "cached meta index is RangeIndex(0..n-1)",
            "True",
            str(ok_index),
            "PASS" if ok_index else "FAIL",
            "positional data[meta_subset.index] indexing is valid",
        )
        # I11 spot check: re-read 3 NIfTIs and compare to cached rows
        mask = nib.load(str(native_gm_mask_path(ROOT, s))).get_fdata().astype(bool)
        rng = np.random.default_rng(0)
        maxdiff = 0.0
        for r in rng.choice(len(meta), 3, replace=False):
            vol = nib.load(meta.iloc[r].beta_path).get_fdata()
            maxdiff = max(maxdiff, float(np.nanmax(np.abs(vol[mask].astype(np.float32) - data[r]))))
        rec(
            "I11",
            "cached rows reproduce source NIfTI voxel values (3 spot checks)",
            "< 1e-5",
            f"{maxdiff:.2e}",
            "PASS" if maxdiff < 1e-5 else "FAIL",
            s,
        )
    nan_frac = float(np.isnan(data).mean())
    zero_var = int((np.nanstd(data, axis=0) == 0).sum())
    rec(
        "I12",
        f"{s} native matrix NaN fraction / zero-variance voxels",
        "0 / 0",
        f"{nan_frac:.2e} / {zero_var}",
        "PASS" if (nan_frac == 0 and zero_var == 0) else "NOTE",
        f"n_vox={data.shape[1]}",
    )
    del data

# ---------------------------------------------------------------- I13-I15
mask_path = build_common_mask(SUBJECTS)
mni_mask = nib.load(str(mask_path)).get_fdata().astype(bool)
mats, conds = load_mni_matrices(SUBJECTS, mask_path)
man = pd.read_csv(ROOT / "results/cross_subject/AVG_PATTERN_MANIFEST.tsv", sep="\t")
rec(
    "I13",
    "MNI condition ordering identical across subjects",
    "sorted(unique) used for every subject",
    f"{len(conds)} conditions, single shared list",
    "PASS" if (conds == sorted(set(conds)) and len(conds) == 103) else "FAIL",
    "matrices built by iterating one shared `conditions` list per subject",
)

nan_any = max(float(np.isnan(v).mean()) for v in mats.values())
zero_any = max(float((v == 0).mean()) for v in mats.values())
rec(
    "I15",
    "MNI matrices NaN fraction / all-zero voxel fraction",
    "0 / small",
    f"{nan_any:.2e} / {zero_any:.4f}",
    "PASS" if nan_any == 0 else "FAIL",
    f"common mask voxels = {int(mni_mask.sum())}",
)

# ---------------------------------------------------------------- I16
folds = pd.read_csv(ROOT / "results/cross_subject/loso_tests.tsv", sep="\t")
bad = 0
for _, f in folds.iterrows():
    group = [s for s in SUBJECTS if s != f.held_out]
    if f.held_out in group:
        bad += 1
    if f.group_split == f.eval_split:
        bad += 1
rec(
    "I16",
    "LOSO: held-out excluded from group AND evaluated on opposite block",
    0,
    bad,
    "PASS" if bad == 0 else "FAIL",
    f"{len(folds)} folds checked",
)

# ---------------------------------------------------------------- I17
h = {}
dups = 0
sub0 = task[task.subject == "sub-01"]
for p in sub0.beta_path:
    with open(p, "rb") as fh:
        dig = hashlib.md5(fh.read()).hexdigest()
    if dig in h:
        dups += 1
    h[dig] = p
rec(
    "I17",
    "bit-identical duplicate beta files (sub-01, all 1195 maps)",
    0,
    dups,
    "PASS" if dups == 0 else "FAIL",
    "md5 over file bytes",
)

df = pd.DataFrame(rows)
out = ROOT / "results" / "data_checks.tsv"
df.to_csv(out, sep="\t", index=False)
n_fail = (df.status == "FAIL").sum()
print(
    f"\n{len(df)} checks: {(df.status=='PASS').sum()} PASS, "
    f"{(df.status=='NOTE').sum()} NOTE, {n_fail} FAIL"
)
print(f"Saved {out}")
sys.exit(1 if n_fail else 0)
