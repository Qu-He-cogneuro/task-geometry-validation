"""
DMCC55B (ds003465) per-subject first-level GLM -> condition beta maps.

Implements the representation specified in docs/replication_plan.md
section 2, BEFORE any RSM/dimensionality result is computed.

Pipeline per subject:
  1. Download (via openneuro-py, direct HTTPS -- the git-annex S3-PUBLIC
     special remote for this dataset did not carry the actual file
     content) 8 BOLD runs
     (MNI152NLin2009cAsym preproc) + subject brain mask into
     data/interim/dmcc_dl/ (a plain scratch tree, separate from the
     datalad clone at data/raw/ds003465 which keeps its git-annex pointer
     structure intact). events.tsv / confounds_regressors.tsv / JSON
     sidecars are already present in data/raw/ds003465 (plain git content,
     not annexed) and are read from there directly.
  2. Per run: build a design matrix (one regressor per trial_type present,
     canonical/glover HRF, no separate drift model -- fMRIPrep's own cosine
     basis + motion + top-6 aCompCor as nuisance regressors) and fit a
     FirstLevelModel (mask = subject anat brain mask in MNI space).
  3. Extract effect-size (beta) maps for each of the 13 pre-specified conditions
     present in that run.
  4. Save as compressed float32 .npy stacks: split A (run-1/AP) and split B
     (run-2/PA), shape (n_conditions_present, n_voxels_in_mask), plus the
     condition-name list and the flat mask indices, so downstream RSM code
     never touches nifti again.
  5. Delete the downloaded BOLD content for this subject (re-fetchable from
     OpenNeuro at any time; frees disk immediately).

Idempotent / resumable: skips a subject if
  data/derivatives/dmcc/<sub>/betas_complete.flag exists.

Usage:
  .venv/bin/python scripts/representations/build_dmcc_betas.py sub-f1027ao [sub-... ...]
  .venv/bin/python scripts/representations/build_dmcc_betas.py --all [--limit N]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import openneuro

ROOT = Path(__file__).resolve().parents[2]
DMCC = ROOT / "data/raw/ds003465"  # datalad clone: events/json/confounds (plain git content)
DL = ROOT / "data/interim/dmcc_dl"  # openneuro-py scratch download tree (BOLD + masks only)
OUT = ROOT / "data/derivatives/dmcc"
LOG = ROOT / "logs/dmcc_glm.log"
DATASET_TAG = "1.0.8"

TASKS = ["Axcpt", "Cuedts", "Stern", "Stroop"]
CONDITIONS = [
    "Stroop_Con",
    "Stroop_InCon",
    "Cuedts_Congruent",
    "Cuedts_Incongruent",
    "Axcpt_AX",
    "Axcpt_AY",
    "Axcpt_BX",
    "Axcpt_BY",
    "Axcpt_Ang",
    "Axcpt_Bng",
    "Stern_NN",
    "Stern_NP",
    "Stern_RN",
]
CONFOUND_COLS = [
    "trans_x",
    "trans_y",
    "trans_z",
    "rot_x",
    "rot_y",
    "rot_z",
    "a_comp_cor_00",
    "a_comp_cor_01",
    "a_comp_cor_02",
    "a_comp_cor_03",
    "a_comp_cor_04",
    "a_comp_cor_05",
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def on_download_download_relpath(relpath):
    """Download one file (relative to dataset root) via openneuro-py into DL."""
    for attempt in range(3):
        try:
            openneuro.download(
                dataset="ds003465", tag=DATASET_TAG, target_dir=str(DL), include=[relpath]
            )
            return True
        except Exception as e:
            log(f"openneuro download attempt {attempt+1} failed for {relpath}: {e}")
            time.sleep(5)
    return False


def run_paths(sub, task, acq, run):
    """Paths for events/confounds/json (in the datalad clone, DMCC) and the
    BOLD/mask relpath + local path once downloaded (in DL)."""
    base = (
        DMCC / sub / "ses-wave1bas" / "func" / f"{sub}_ses-wave1bas_task-{task}_acq-{acq}_run-{run}"
    )
    fmp_rel = f"derivatives/fmriprep-1.3.2/{sub}/ses-wave1bas/func/{sub}_ses-wave1bas_task-{task}_acq-{acq}_run-{run}"
    fmp = DMCC / fmp_rel
    bold_json = Path(str(fmp) + "_space-MNI152NLin2009cAsym_desc-preproc_bold.json")
    confounds = Path(str(fmp) + "_desc-confounds_regressors.tsv")
    events = Path(str(base) + "_events.tsv")
    bold_rel = fmp_rel + "_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
    bold_local = DL / bold_rel
    mask_rel = fmp_rel + "_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz"
    mask_local = DL / mask_rel
    return bold_rel, bold_local, mask_rel, mask_local, bold_json, confounds, events


ALL_RUNS = [
    (t, acq, run, split)
    for t in TASKS
    for acq, run, split in [("mb4AP", "1", "A"), ("mb4PA", "2", "B")]
]


def build_design_and_fit(bold_path, bold_json_path, confounds_path, events_path, task, mask_img):
    from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix

    with open(bold_json_path) as f:
        tr = json.load(f)["RepetitionTime"]

    img = nib.load(str(bold_path))
    n_scans = img.shape[3]
    frame_times = np.arange(n_scans) * tr

    ev = pd.read_csv(events_path, sep="\t")
    ev = ev[ev["trial_type"].notna()].copy()
    ev["trial_type"] = f"{task}_" + ev["trial_type"].astype(str)
    ev = ev[["onset", "duration", "trial_type"]]

    conf = pd.read_csv(confounds_path, sep="\t")
    conf_use = conf[CONFOUND_COLS].fillna(0.0)
    cosine_cols = [c for c in conf.columns if c.startswith("cosine")]
    conf_use = pd.concat([conf_use, conf[cosine_cols].fillna(0.0)], axis=1)

    design = make_first_level_design_matrix(
        frame_times,
        events=ev,
        hrf_model="spm",
        drift_model=None,
        add_regs=conf_use.values,
        add_reg_names=list(conf_use.columns),
    )

    # noise_model="ols", not "ar1": change recorded in
    # docs/replication_plan.md (2026-09-10, before any beta map was used
    # in an RSM) -- AR(1) whitening was prohibitively slow for whole-brain
    # fits (>20 min/run, stalled) on this hardware. We only use the beta
    # (effect-size) point estimates for RSM, never GLM standard errors or
    # t-stats, and OLS beta estimates are unbiased regardless of residual
    # autocorrelation -- AR(1) only affects efficiency/SE, not the beta
    # point estimate we actually consume. Nuisance regressors (motion,
    # aCompCor, cosine high-pass) are unchanged.
    flm = FirstLevelModel(
        t_r=tr,
        mask_img=str(mask_img),
        smoothing_fwhm=None,
        standardize=False,
        signal_scaling=0,
        noise_model="ols",
        minimize_memory=True,
        n_jobs=1,
    )
    flm.fit(str(bold_path), design_matrices=design)

    conditions_here = sorted(set(ev["trial_type"]))
    betas = {}
    for cond in conditions_here:
        if cond not in design.columns:
            continue
        contrast = np.zeros(design.shape[1])
        contrast[design.columns.get_loc(cond)] = 1.0
        eff = flm.compute_contrast(contrast, output_type="effect_size")
        betas[cond] = eff
    return betas


def process_subject(sub):
    sub_out = OUT / sub
    flag = sub_out / "betas_complete.flag"
    if flag.exists():
        log(f"{sub}: already complete, skipping")
        return True
    sub_out.mkdir(parents=True, exist_ok=True)

    # Build the subject-level analysis mask as the INTERSECTION of all 8
    # run-level functional-space brain masks (same grid/affine as the BOLD
    # itself -- confirmed identical across runs/tasks for a subject, so no
    # resampling is ever needed inside FirstLevelModel; using the anat-space
    # 1mm mask instead required nilearn to resample every fit and was the
    # cause of a >20min-per-run stall in the first benchmark attempt, logged
    # as a change in docs/replication_plan.md).
    run_mask_arrays = []
    ref_affine = None
    for task, acq, run, split in ALL_RUNS:
        _, _, mask_rel, mask_local, bold_json, confounds, events = run_paths(sub, task, acq, run)
        if not mask_local.exists():
            if not on_download_download_relpath(mask_rel):
                log(f"{sub}/{task}/run-{run}: FAILED to download run mask")
                continue
        m_img = nib.load(str(mask_local))
        if ref_affine is None:
            ref_affine = m_img.affine
        elif not np.allclose(m_img.affine, ref_affine):
            log(
                f"{sub}/{task}/run-{run}: WARNING affine mismatch, excluding from mask intersection"
            )
            continue
        run_mask_arrays.append(m_img.get_fdata() > 0.5)
    if not run_mask_arrays:
        log(f"{sub}: FAILED to build any run mask, aborting")
        return False
    mask_data = np.logical_and.reduce(run_mask_arrays)
    flat_idx = np.flatnonzero(mask_data)
    log(f"{sub}: intersection mask from {len(run_mask_arrays)} runs, {mask_data.sum()} voxels")

    split_betas = {"A": {}, "B": {}}  # split -> {condition: 1D array in mask}
    ok = True
    for task, acq, run, split in ALL_RUNS:
        bold_rel, bold_local, mask_rel, mask_local, bold_json, confounds, events = run_paths(
            sub, task, acq, run
        )
        if not (bold_json.exists() and confounds.exists() and events.exists()):
            log(f"{sub}/{task}/run-{run}: missing sidecar/confounds/events, skipping run")
            continue
        if not bold_local.exists():
            if not on_download_download_relpath(bold_rel):
                log(f"{sub}/{task}/run-{run}: FAILED to download BOLD, skipping run")
                ok = False
                continue
        try:
            t0 = time.time()
            # use this run's own functional mask for the GLM fit itself
            # (guarantees affine match, no resampling); betas are then
            # subset to the subject-level INTERSECTION mask below, so all
            # conditions/splits end up on one common, fixed voxel set.
            betas = build_design_and_fit(bold_local, bold_json, confounds, events, task, mask_local)
            log(
                f"{sub}/{task}/run-{run}: GLM fit in {time.time()-t0:.1f}s, "
                f"{len(betas)} conditions"
            )
        except Exception as e:
            log(f"{sub}/{task}/run-{run}: GLM FAILED: {e}")
            ok = False
            continue
        finally:
            # free disk immediately regardless of GLM success (storage rule)
            bold_local.unlink(missing_ok=True)
        for cond, eff in betas.items():
            full = eff.get_fdata()
            arr = full[mask_data].astype(np.float32)
            split_betas[split][cond] = arr

    # clean up this subject's scratch download dir entirely
    sub_dl_dir = DL / "derivatives/fmriprep-1.3.2" / sub
    if sub_dl_dir.exists():
        shutil.rmtree(sub_dl_dir, ignore_errors=True)

    if not ok:
        log(f"{sub}: incomplete due to errors above, NOT marking complete")
        return False

    for split in ["A", "B"]:
        conds_present = [c for c in CONDITIONS if c in split_betas[split]]
        missing = [c for c in CONDITIONS if c not in split_betas[split]]
        if missing:
            log(f"{sub} split {split}: missing conditions (not fatal, recorded): {missing}")
        mat = np.stack([split_betas[split][c] for c in conds_present], axis=0)
        np.save(sub_out / f"split{split}_betas.npy", mat)
        with open(sub_out / f"split{split}_conditions.json", "w") as f:
            json.dump(conds_present, f)

    np.save(sub_out / "mask_flat_indices.npy", flat_idx)
    with open(sub_out / "mask_shape.json", "w") as f:
        json.dump(list(mask_data.shape), f)
    flag.write_text(f"complete {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    log(f"{sub}: COMPLETE")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    DL.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)

    if args.all:
        subs = sorted(d.name for d in DMCC.iterdir() if d.is_dir() and d.name.startswith("sub-"))
        if args.limit:
            subs = subs[: args.limit]
    else:
        subs = args.subjects

    log(f"=== Starting batch: {len(subs)} subjects ===")
    n_ok, n_fail = 0, 0
    for sub in subs:
        try:
            success = process_subject(sub)
        except Exception as e:
            log(f"{sub}: UNCAUGHT EXCEPTION: {e}")
            success = False
        n_ok += success
        n_fail += not success
    log(f"=== Batch done: {n_ok} ok, {n_fail} failed ===")


if __name__ == "__main__":
    main()
