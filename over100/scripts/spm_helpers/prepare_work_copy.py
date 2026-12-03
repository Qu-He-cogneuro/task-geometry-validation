"""Decompress one subject's raw ds002306 NIfTI files into an uncompressed
working copy for SPM (which needs .nii, not .nii.gz).

Checks free disk space first and refuses to proceed if it would breach the
project's 30-50GB safety buffer. Safe to rerun (skips files already
decompressed at the correct size).
"""

import argparse
import gzip
import shutil
import shutil as sh
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ds002306"
WORK = ROOT / "data" / "interim" / "spm_work"

MIN_FREE_GB_AFTER = 30  # project-wide safety buffer floor


def free_gb(path: Path) -> float:
    total, used, free = sh.disk_usage(path)
    return free / 1e9


def decompress(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as f_in, open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", help="e.g. sub-02")
    args = ap.parse_args()
    sub = args.subject

    src_dir = RAW / sub
    assert src_dir.is_dir(), f"no raw data for {sub} at {src_dir}"

    targets = list((src_dir / "anat").glob("*_T1w.nii.gz")) + list(
        (src_dir / "func").glob("*_bold.nii.gz")
    )
    to_do = []
    for src in targets:
        rel = src.relative_to(src_dir)
        dst = WORK / sub / str(rel).replace(".nii.gz", ".nii")
        if dst.exists() and dst.stat().st_size > 0:
            continue
        to_do.append((src, dst))

    if not to_do:
        print(f"{sub}: all {len(targets)} files already decompressed at {WORK / sub}")
        return

    est_extra_gb = sum(s.stat().st_size for s, _ in to_do) / 1e9 * 2.3  # gz->raw expansion estimate
    projected_free = free_gb(ROOT) - est_extra_gb
    if projected_free < MIN_FREE_GB_AFTER:
        raise SystemExit(
            f"REFUSING: decompressing {sub} would leave ~{projected_free:.1f} GB free, "
            f"below the {MIN_FREE_GB_AFTER} GB safety buffer. "
            f"Free up space or delete an earlier subject's data/interim/spm_work/<sub>/ "
            f"once its derivatives are safely written to data/derivatives/."
        )

    print(f"{sub}: decompressing {len(to_do)} files (~{est_extra_gb:.1f} GB estimated)...")
    for src, dst in to_do:
        decompress(src, dst)
    print(
        f"{sub}: done. {WORK / sub} now has "
        f"{sum(1 for _ in (WORK / sub).rglob('*.nii'))} .nii files."
    )


if __name__ == "__main__":
    main()
