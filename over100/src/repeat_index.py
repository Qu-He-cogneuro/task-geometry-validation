"""Consolidated repetition-level index across all processed subjects.

Combines each subject's results/<SUB>_BETA_MANIFEST.tsv (built directly
from SPM.mat regressor/contrast names -- the strongest available
provenance, not inferred from filenames) into one master table, attaches
provisional task-family labels from results/TASK_INVENTORY.tsv, and
resolves absolute (possibly gzipped) file paths for each beta/spmT image.

FeedbackPos rows are retained (is_task=False) but excluded from all
downstream task-level analyses by default. RestOpen/RestClose are kept
and explicitly flagged via is_baseline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONDITIONS = {"RestOpen", "RestClose"}


def _manifest_path(root: Path, subject: str) -> Path:
    name = "SUB01_BETA_MANIFEST.tsv" if subject == "sub-01" else f"{subject}_BETA_MANIFEST.tsv"
    return root / "results" / name


def resolve_image_path(root: Path, subject: str, filename: str) -> str | None:
    if not filename:
        return None
    base = root / "data" / "derivatives" / "spm25" / subject / "firstlevel" / "native" / filename
    gz = base.with_suffix(base.suffix + ".gz")
    if gz.exists():
        return str(gz)
    if base.exists():
        return str(base)
    return None


def load_repeat_index(root: Path = ROOT, subjects: list[str] | None = None) -> pd.DataFrame:
    if subjects is None:
        subjects = [f"sub-0{i}" for i in range(1, 7)]

    task_inv = pd.read_csv(root / "results" / "TASK_INVENTORY.tsv", sep="\t")
    family_map = dict(zip(task_inv["task"], task_inv["provisional_category"]))

    frames = []
    for sub in subjects:
        p = _manifest_path(root, sub)
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t")
        df["subject"] = sub  # ensure consistent even if manifest stored oddly
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "No subject beta manifests found -- run build_beta_manifest.py first"
        )

    idx = pd.concat(frames, ignore_index=True)
    idx["task_family"] = idx["condition"].map(family_map)
    idx["is_baseline"] = idx["condition"].isin(BASELINE_CONDITIONS)
    idx["beta_path"] = idx.apply(
        lambda r: resolve_image_path(root, r["subject"], r["beta_file"]), axis=1
    )
    idx["spmT_path"] = idx.apply(
        lambda r: (
            resolve_image_path(root, r["subject"], r["spmT_file"])
            if isinstance(r["spmT_file"], str) and r["spmT_file"]
            else None
        ),
        axis=1,
    )

    missing_beta = idx["beta_path"].isna().sum()
    if missing_beta:
        raise RuntimeError(
            f"{missing_beta} rows have unresolvable beta_path -- check derivatives on disk"
        )

    return idx


def summarize(idx: pd.DataFrame) -> None:
    subs = sorted(idx["subject"].unique())
    print(f"Subjects present: {subs}")
    task_idx = idx[idx["is_task"]]
    print(f"Total task-condition-repetition rows: {len(task_idx)}")
    print(f"Unique task conditions: {task_idx['condition'].nunique()}")
    counts = task_idx.groupby(["subject", "split"]).size().unstack(fill_value=0)
    print(counts)


if __name__ == "__main__":
    idx = load_repeat_index()
    summarize(idx)
    out = ROOT / "data" / "interim" / "repeat_index.parquet"
    idx.to_parquet(out)
    print(f"Saved consolidated repeat index to {out} ({len(idx)} rows)")
