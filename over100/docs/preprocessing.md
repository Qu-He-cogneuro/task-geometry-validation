# SPM preprocessing of ds002306

Preprocessing and first-level modelling use **SPM25** (MATLAB R2024a),
not fMRIPrep/ANTsPyX. `scripts/spm/spm25_sanity_check.m` verifies the
installation before any preprocessing.

## 1. Acquisition metadata (from all 108 `*_bold.json` sidecars, fully
   aggregated, not sampled; and 6 `*_T1w.json` sidecars)

All 108 functional runs (6 subjects × 18 runs) share **identical**
acquisition parameters:

| Field | Value |
|---|---|
| RepetitionTime (TR) | 2.0 s |
| EchoTime | 0.03 s |
| PhaseEncodingDirection | `j-` (single direction, no variation across any run) |
| MultibandAccelerationFactor | 3 |
| Matrix / slices | 96 × 96 × 72 (2 mm isotropic) |
| SliceTiming | present for all 72 slices, every run; multiband-3 pattern (24 unique timing groups × 3, non-sequential/non-interleaved: a genuine simultaneous-multi-slice schedule, not a simple ascending/descending order) |
| EffectiveEchoSpacing / TotalReadoutTime | 0.00079999 s / 0.075999 s (constant) |

T1w (all 6 subjects): 1 mm isotropic MPRAGE-type, TR=2.53 s, 3 T.

**No reversed phase-encoding runs exist anywhere in the dataset** (single
`PhaseEncodingDirection` value across all 108 runs), confirmed by
exhaustively checking every sidecar, not assumed from the `README`. This
forecloses any pseudo-fieldmap (`topup`-style) distortion correction using
opposite-PE volume pairs. **No susceptibility-distortion correction (SDC)
will be applied or claimed.** SPM realignment (rigid-body motion) and
coregistration/normalization (structural, driven by intensity/MI matching)
do **not** correct for susceptibility-induced geometric distortion; this
is stated explicitly here and will be repeated in QC outputs. Regions most
susceptible to signal dropout/distortion at 3T EPI (orbitofrontal cortex,
inferior/anterior temporal cortex, ventral frontal cortex) will be
specifically checked in QC for
poor normalization/registration and flagged, not silently included as
equally reliable.

- All runs across all subjects share acquisition parameters, so a single
  preprocessing recipe applies uniformly; no per-subject or per-run
  branching is needed for slice timing / TR / geometry reasons.

## 2. Slice-timing correction (STC) decision

**STC will be applied.** Justification: `SliceTiming` metadata are present,
complete (72/72 slices), and internally consistent across every run
(verified, not assumed); this satisfies the "valid SliceTiming metadata
available" condition. It is applied using SPM25's **custom slice-timing
values** input (actual per-slice acquisition times, converted from BIDS
seconds to milliseconds), not a simple ascending/interleaved order integer
vector, because the multiband-3 acquisition pattern is not a simple
monotonic order (confirmed: 72 SliceTiming values form 24 distinct times
each repeated 3×, consistent with 3 simultaneously-excited slices per shot
at MB=3). Reference slice/time: the temporal midpoint of the TR
(t_ref = TR/2 = 1.0 s), a standard choice that does not
privilege either acquisition extreme.

Note for interpretation: several task blocks
are as short as 2 s (= 1 TR), so STC's benefit for very short blocks is
smaller than for long blocks (STC corrects sub-TR timing offsets, which
matter most when the HRF model must resolve onsets finer than the TR;
first-level modeling still convolves at the block/onset level per SPM's
standard canonical-HRF GLM regardless of STC). STC is included because it
is the metadata-justified default, not because it is expected to be the
dominant factor in the results; this will be checked, not assumed, if a
smoothing/STC sensitivity pass is run later.

## 3. Pipeline overview (per subject)

1. **Realign: Estimate & Reslice** (SPM25 `spm.spatial.realign.estwrite`),
   all 18 runs entered as separate **sessions** in one batch (preserves run
   identity; SPM aligns within-session to that session's mean, then
   registers session means to each other). Outputs: resliced `r*.nii` BOLD
   per run, one mean functional image, 6 realignment parameters
   (`rp_*.txt`) per run.
2. **Slice-timing correction** applied to the realigned series (custom
   timing, see Section 2); the order was chosen as realign-then-STC (standard
   recommendation for SPM: STC operates on already-motion-corrected data
   to avoid conflating slice-acquisition offsets with head-motion-induced
   ones frame-to-frame; the alternative order, STC-then-realign, is also
   used, but SPM's own documentation and the FIL group's stated
   preference favor realign-first for this reason, so that is used here).
3. **Coregistration** (`spm.spatial.coreg.estimate`): mean functional
   (from step 1) to subject's T1w, normalized mutual information, estimate
   only (no reslicing/interpolation of the functional series at this
   stage; the estimated transform is composed with the normalization
   deformation later, so the functional data are resampled only once,
   to minimize interpolation).
4. **Segmentation** (`spm.spatial.preproc`) of the T1w image to gray/white/
   CSF tissue probability maps + forward deformation field (native to MNI).
5. **First-level GLM in native functional space** (Section 4 below), using
   the realigned+slice-time-corrected (but not yet normalized) BOLD, with
   the coregistration transform folded in only implicitly (GLM runs in the
   functional's own native grid; no resampling to T1/MNI grid at this
   stage).
6. **Normalize: Write**, applied once to the resulting per-run beta/
   contrast images (not to the raw BOLD series), using the deformation
   field from step 4 composed with the coregistration transform from step
   3, target voxel size 2×2×2 mm (matching native EPI resolution, avoiding
   upsampling artifacts), bounding box = SPM's default MNI bounding box.
   This yields the "MNI-space" beta maps; the native-space betas from step
   5 are kept as the parallel "native-space" analysis stream (both are
   preserved).

## 4. First-level GLM specification

- One design matrix per run (18 sessions per subject in one
  `spm.stats.fmri_spec` + `fmri_est` batch, matching the realignment
  session structure), **not** one pooled design across runs; run/session
  constants are included automatically by SPM's multi-session design.
- Conditions per run: taken directly from that run's `events.tsv`
  `trial_type` column (whichever subset of the 103 tasks + `FeedbackPos`
  actually occurs in that run, confirmed in `docs/analysis_units.md`
  that this varies run-to-run; **no run is assumed to contain all 103
  tasks**). Built via `scripts/spm_helpers/make_condition_files.py`, which
  writes one SPM "multiple conditions" `.mat` file per run
  (`names`/`onsets`/`durations` cell arrays, units = seconds) into
  `data/interim/spm_conditions/`.
- `FeedbackPos` is included as its own regressor (so its variance is
  properly modeled and does not leak into neighboring task-block
  estimates) but is **excluded from the task-activation matrix
  `X_subject`** and from all task-vs-baseline contrasts; it is a nuisance
  event, not one of the 103 tasks (see `docs/analysis_units.md` Q3).
- HRF: SPM canonical HRF, no temporal/dispersion derivatives by default
  (kept simple; revisited only if residual diagnostics
  motivate it, not assumed necessary a priori).
- Nuisance regressors: the 6 realignment parameters (`rp_*.txt`) per
  session.
- High-pass filter: SPM default 128 s cutoff (appropriate given the
  longest task-relevant timescale here is single blocks ≤12 s; 128 s is
  the standard SPM default and is far above any task frequency of
  interest here, so it is used without further tuning).
- Temporal autocorrelation: SPM's default `AR(1)` model.
- **Primary task representation: beta (parameter estimate) images per
  condition per run**, not t-maps (t-maps conflate
  effect size with voxelwise standard error, which is undesirable for a
  representational-geometry analysis). Repetitions (each task occurs in
  multiple runs, up to 12×/subject, see `analysis_units.md`) are
  kept **separate** at this stage (`sub-XX_task-YYY_run-ZZ_beta.nii`
  naming), not averaged, so that later reliability/cross-validation
  analyses have genuinely independent repeat estimates. A
  task-vs-implicit-baseline contrast image is also saved per condition per
  run for convenience, but betas are the primary representation carried
  forward.

## 5. Smoothing policy

Primary stream: **0 mm additional smoothing** (beyond whatever the
realignment reslice / STC / normalization resampling implicitly performs).
Sensitivity streams: 4 mm and 6 mm FWHM Gaussian smoothing applied to the
same beta maps as a separate branch, for the explicit smoothing-dependence
check required later (does apparent low-dimensional structure survive in
the unsmoothed data, or does it only appear after smoothing?).

## 6. Native vs. MNI

Both are retained (Section 3, step 5/6): native-space betas (minimal
interpolation, subject-specific dimensionality estimates) and MNI-space
betas (cross-subject comparison, group analyses, later cross-dataset
comparison). A common gray-matter/cortical mask (derived from the group
of subjects' Segment outputs, or a standard MNI mask if that proves more
robust, decided empirically, not pre-committed) will be applied for the
feature space used in the dimensionality analyses on the MNI stream.

## 7. Derivative naming / provenance

All outputs under `data/derivatives/spm/sub-XX/...`, raw data under
`data/raw/ds002306/` never modified. Every derivative's provenance
(SPM/MATLAB version, preprocessing steps applied, spatial transforms,
smoothing kernel, GLM spec, contrast definition) is recorded in an
accompanying JSON sidecar written alongside each derivative
(`data/derivatives/spm/sub-XX/preprocessing.json` /
`firstlevel.json`); see the implementation in `scripts/spm/`.

## 8. Benchmark-first execution order

The complete pipeline (steps 1–6 above) was first run for **sub-01
only**, recording wall-clock time per stage, peak RAM, disk growth and
derivative size, and checked, before subjects 2–6 were processed.
Implemented in `scripts/spm/run_sub01_benchmark.m`, then
`scripts/spm/run_all_subjects.m`.
