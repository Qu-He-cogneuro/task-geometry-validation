"""Load the MNI-normalized averaged task patterns into common-space matrices.

Common mask construction (deliberately NON-CIRCULAR -- uses no task
information whatsoever):
  1. an MNI152 gray-matter mask (nilearn template-derived), AND
  2. the intersection of all 6 subjects' normalized EPI brain masks, so
     every retained voxel has real functional coverage in EVERY subject.

Step 2 matters here because ds002306 has no susceptibility-distortion
correction: OFC and inferior-temporal coverage is poor (~0.36-0.48 of a
16mm cube at OFC), so an intersection mask automatically removes voxels
that are missing in some subjects rather than silently filling them with
resampled edge values.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MNI_WORK = ROOT / "data" / "interim" / "mni_work"
CACHE = ROOT / "data" / "interim" / "mni_matrices"


def build_common_mask(subjects: list[str], gm_thresh: float = 0.25, force: bool = False) -> Path:
    out = ROOT / "data" / "derivatives" / "spm25" / "common_mni_mask.nii.gz"
    if out.exists() and not force:
        return out
    from nilearn import datasets, image

    ref = nib.load(str(MNI_WORK / subjects[0] / "qc" / f"wepimask_{subjects[0]}.nii"))

    gm = datasets.load_mni152_gm_mask(threshold=gm_thresh, resolution=2)
    gm = image.resample_to_img(gm, ref, interpolation="nearest")
    mask = gm.get_fdata().astype(bool)

    for sub in subjects:
        p = MNI_WORK / sub / "qc" / f"wepimask_{sub}.nii"
        cov = nib.load(str(p)).get_fdata()
        mask &= cov > 0.5

    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine, ref.header), str(out))
    return out


def load_mni_matrices(
    subjects: list[str], mask_path: Path, force: bool = False
) -> tuple[dict, list[str]]:
    """Returns ({(subject, split): (n_tasks, n_vox) array}, condition_list).

    Values are RAW averaged betas in MNI space (no centering) -- callers
    apply whatever centering scheme they are testing.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    mask = nib.load(str(mask_path)).get_fdata().astype(bool)
    n_vox = int(mask.sum())

    man = pd.read_csv(ROOT / "results" / "cross_subject" / "AVG_PATTERN_MANIFEST.tsv", sep="\t")
    conditions = sorted(man["condition"].unique())

    out = {}
    for sub in subjects:
        for split in ["test", "training"]:
            cache_f = CACHE / f"{sub}_{split}_mni.npy"
            if cache_f.exists() and not force:
                out[(sub, split)] = np.load(cache_f)
                continue
            M = np.zeros((len(conditions), n_vox), dtype=np.float32)
            for i, cond in enumerate(conditions):
                p = MNI_WORK / sub / "native" / f"w{split}_{cond}.nii"
                d = nib.load(str(p)).get_fdata()
                M[i] = np.nan_to_num(d[mask], nan=0.0).astype(np.float32)
            np.save(cache_f, M)
            out[(sub, split)] = M
        print(f"  loaded {sub}: {out[(sub,'test')].shape}")
    return out, conditions


def center(X: np.ndarray, across_tasks: bool = True) -> np.ndarray:
    """Per-pattern voxel-mean centering, then (optionally) across-task
    per-voxel centering -- identical convention to the native-space
    analysis in src/reliability.py."""
    Xc = X - X.mean(axis=1, keepdims=True)
    if across_tasks:
        Xc = Xc - Xc.mean(axis=0, keepdims=True)
    return Xc
