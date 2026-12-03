"""Load and cache per-subject repeat-level task-pattern matrices.

For a subject and a boolean voxel mask (native space), builds:
  data: (n_rows, n_voxels) float32 array, one row per task-condition
        repetition (beta image), values = raw beta (parameter estimate),
        NOT smoothed, NOT z-scored (magnitude-preserving primary stream).
  meta: DataFrame aligned with data's rows (condition, split, run,
        repetition, subject, task_family, is_baseline).

Caches to data/interim/task_matrices/<sub>_native_repeats.npz +
.meta.parquet so repeated analyses (reliability, dimensionality, core
stability) don't re-read hundreds of NIfTI files each time.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "interim" / "task_matrices"


def native_gm_mask_path(root: Path, subject: str) -> Path:
    return (
        root
        / "data"
        / "derivatives"
        / "spm25"
        / subject
        / "anatomical"
        / f"gm_mask_{subject}.nii.gz"
    )


def build_native_gm_mask(
    root: Path, subject: str, prob_thresh: float = 0.5, beta_ref_path: str | None = None
) -> Path:
    """Build a native-space gray-matter mask from SPM segmentation (c1),
    resampled onto the beta image grid (which may differ trivially from
    the T1 grid due to the coregistration header update), and save it.
    """
    from nilearn.image import resample_to_img

    anat_dir = root / "data" / "derivatives" / "spm25" / subject / "anatomical"
    c1_path = anat_dir / f"c1{subject}_T1w.nii"
    if not c1_path.exists():
        c1_path = c1_path.with_suffix(c1_path.suffix + ".gz")
    c1 = nib.load(str(c1_path))
    gm_prob = c1.get_fdata()
    mask_img = nib.Nifti1Image((gm_prob > prob_thresh).astype(np.uint8), c1.affine, c1.header)

    if beta_ref_path is not None:
        ref_img = nib.load(beta_ref_path)
        mask_img = resample_to_img(mask_img, ref_img, interpolation="nearest")
        gm_mask = mask_img.get_fdata().astype(bool)

        # Intersect with the subject's own functional analysis-mask coverage
        # (SPM's mask.nii.gz from model estimation, i.e. voxels with valid,
        # non-NaN data in every beta) -- avoids edge voxels where GM
        # probability > thresh but the functional data itself has no valid
        # signal there (partial T1<->EPI grid mismatch at brain boundary).
        func_mask_path = (
            root
            / "data"
            / "derivatives"
            / "spm25"
            / subject
            / "firstlevel"
            / "native"
            / "mask.nii.gz"
        )
        if func_mask_path.exists():
            func_mask_img = nib.load(str(func_mask_path))
            func_mask = func_mask_img.get_fdata().astype(bool)
            gm_mask = gm_mask & func_mask
        mask_img = nib.Nifti1Image(gm_mask.astype(np.uint8), ref_img.affine, ref_img.header)

    out_path = native_gm_mask_path(root, subject)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(mask_img, str(out_path))
    return out_path


def load_subject_matrix(
    root: Path,
    subject: str,
    idx: pd.DataFrame,
    mask_path: Path,
    force: bool = False,
    tasks_only: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data_cache = CACHE_DIR / f"{subject}_native_repeats.npz"
    meta_cache = CACHE_DIR / f"{subject}_native_repeats.meta.parquet"

    if not force and data_cache.exists() and meta_cache.exists():
        arr = np.load(data_cache)["data"]
        meta = pd.read_parquet(meta_cache)
        return arr, meta

    mask_img = nib.load(str(mask_path))
    mask = mask_img.get_fdata().astype(bool)
    n_vox = mask.sum()

    sub_rows = idx[idx["subject"] == subject].copy()
    if tasks_only:
        sub_rows = sub_rows[sub_rows["is_task"]]
    sub_rows = sub_rows.sort_values(["condition", "split", "run"]).reset_index(drop=True)

    data = np.empty((len(sub_rows), n_vox), dtype=np.float32)
    for i, row in enumerate(sub_rows.itertuples()):
        img = nib.load(row.beta_path)
        vol = img.get_fdata()
        assert (
            vol.shape == mask.shape
        ), f"shape mismatch for {row.beta_path}: {vol.shape} vs mask {mask.shape}"
        data[i] = vol[mask].astype(np.float32)

    np.savez_compressed(data_cache, data=data)
    sub_rows.to_parquet(meta_cache)
    return data, sub_rows


if __name__ == "__main__":
    import argparse
    from repeat_index import load_repeat_index

    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--build-mask", action="store_true")
    args = ap.parse_args()

    idx = load_repeat_index()
    mask_path = native_gm_mask_path(ROOT, args.subject)
    if args.build_mask or not mask_path.exists():
        sub_row0 = idx[idx["subject"] == args.subject].iloc[0]
        mask_path = build_native_gm_mask(ROOT, args.subject, beta_ref_path=sub_row0["beta_path"])
        print(f"Built mask: {mask_path}")

    data, meta = load_subject_matrix(ROOT, args.subject, idx, mask_path, force=True)
    print(f"{args.subject}: data shape {data.shape}, meta rows {len(meta)}")
    print(f"NaN fraction in data: {np.isnan(data).mean():.4f}")
