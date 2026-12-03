# DMCC55B replication plan

Written on 2026-09-10, after the metadata-only check of the dataset (`dataset.md`, from
`scripts/design/dmcc_design_checks.py`) and before any imaging data were processed. Changes
made during the analysis are recorded below with their date and reason.

The statistics follow the Over-100-Task analysis (`../over100/results/results.md`, Methods);
this document adapts
it to DMCC's design, which differs from Over100's in two important ways:
(1) hierarchical task > condition structure (13 conditions nested in 4 tasks,
not 103 flat conditions), and (2) genuinely counterbalanced task order across
subjects (see `dataset.md`), which changes what "run confound" means.

The plan for DMCC55B (ds003465) follows.

---

## 1. Data / scope

- Dataset: DMCC55B (ds003465), fMRIPrep 1.3.2 derivatives, MNI152NLin2009cAsym
  space, 55 subjects.
- Subjects are processed **in subject ID sort order, not by any property of
  the data itself**, to avoid cherry-picking. (All 55 subjects were
  eventually processed; interim refreshes at N = 15, 26 and 37 are reported
  in `results/dmcc/results.md`.)
- Conditions (13, fixed in advance): `Stroop_Con`, `Stroop_InCon`, `Cuedts_Congruent`,
  `Cuedts_Incongruent`, `Axcpt_AX`, `Axcpt_AY`, `Axcpt_BX`, `Axcpt_BY`,
  `Axcpt_Ang`, `Axcpt_Bng`, `Stern_NN`, `Stern_NP`, `Stern_RN`. (`Stern_RP`
  excluded: absent/too rare in the events to estimate reliably; verified
  by count, not by how it affects any result, before this plan was written.)
- Independent split (fixed in advance, not chosen post hoc): **split A = run-1 (AP
  phase-encode), split B = run-2 (PA phase-encode)**. This is the dataset's
  own pre-existing acquisition structure (README: "run 1 is the first run of
  each task each session and is AP; the second (run 2) is always PA... The
  two runs of each task were performed together"), not an analysis choice.

## 2. Representations

- First-level GLM per subject, per run, using nilearn `FirstLevelModel` on
  the fMRIPrep `desc-preproc_bold.nii.gz` (MNI152NLin2009cAsym), masked by
  the fMRIPrep brain mask.
- Design matrix: one regressor per trial_type present in that run
  (canonical HRF, SPM-style, via nilearn's `glover` model), plus fMRIPrep
  confound regressors: 6 motion parameters, top-6 `a_comp_cor` components,
  and the full `cosine` high-pass basis fMRIPrep already computed (no
  separate high-pass filter applied on top; `drift_model=None` in nilearn).
- **Change (2026-09-10, recorded before any beta map was used in an RSM):**
  noise model is **OLS**, not AR(1). AR(1) whitening in nilearn stalled
  (>20 minutes, not converging) on whole-brain fits at this resolution on
  this hardware. This analysis only ever consumes GLM **beta (effect-size)
  point estimates**, never standard errors or t-statistics; OLS beta
  estimates are unbiased regardless of residual autocorrelation; AR(1)
  only changes estimation efficiency/SE, which is irrelevant to a pattern
  used for RSM. This substitution was made for computational feasibility,
  before running any subject that fed into a reported result, and applies
  uniformly to every subject and run.
- One pattern = the beta (effect-size) map for one condition in one run
  (run-1 = split A pattern, run-2 = split B pattern). No averaging across
  runs before the split comparison; this mirrors Over100's rule that
  patterns are built **within one block/split only**.
- Centring, identical order to Over100: (1) per-pattern voxel-mean centring;
  (2) across-condition (per-voxel) centring **within the split** (i.e.
  within run-1's 13 condition maps, and separately within run-2's).
  Centring is never computed across splits.
- Mask: intersection of all processed subjects' fMRIPrep brain masks in
  MNI152NLin2009cAsym space (computed once and kept fixed; voxel count recorded).

## 3. Primary within-subject test

- RSM = 13×13 Pearson correlation matrix among centred condition patterns of
  one split. Strict upper triangle only (78 pairs); diagonal never used.
- Statistic: Pearson r between split-A and split-B RSM upper triangles.
- **Run/design-structure control (primary).** Because DMCC conditions are
  nested in 4 tasks (not 103 independent conditions), the dominant nuisance
  structure is **same-task membership**, not run co-occurrence (each task's
  conditions always co-occur within that task's own two runs; there is no
  varying task-subset-per-run structure the way Over100 had). The RSM upper
  triangle is linearly residualised on a same-task indicator matrix
  (`C(i,j) = 1` if conditions i,j belong to the same task, else 0) before
  computing the split-half correlation. This is the DMCC analogue of
  Over100's run-co-occurrence residualisation, chosen because it is the
  nuisance factor that is actually shared and fixed across subjects here
  (same-task grouping is identical for everyone; task **order/run-index**
  is not, according to the task-order check).
- **Null (primary).** Condition-label permutation **within task** (labels
  shuffled only among the conditions belonging to the same task, preserving
  task membership, trial count per condition, and run structure exactly),
  2000 permutations, full GLM-pattern pipeline not re-run (permutation
  applied at the RSM-label level, consistent with Over100's protocol of
  preserving nuisance load exactly).
- **Secondary null.** Mantel permutation of one RSM's condition labels
  (rows/cols jointly), 10,000 permutations.
- p-value: `p = (1 + #{null >= obs}) / (1 + n_perm)`, never averaged across
  subjects; report counts of subjects at p<.05.

## 4. Primary cross-subject test

- Group RSM = mean of split-A (or split-B) RSMs of all *other* processed
  subjects; held-out subject evaluated in the *other* split (cross-split
  LOSO), both directions -> 2×N folds.
- **Same-split LOSO is a negative control**, exactly as in Over100; it is
  never reported as positive evidence, because same-split-across-subjects
  shares acquisition timing structure even when task *order* differs.
- Additional DMCC-specific control exploiting the counterbalancing (the
  central replication test): for each
  condition pair (i,j), build a **per-subject run-position nuisance vector**
  (the ordinal position, 1-8, at which each condition's run was acquired)
  and a resulting `run_position_distance(i,j)` matrix; because task order is
  genuinely randomized across subjects (confirmed: 25 distinct orders/55
  subjects), this matrix is **not** shared across subjects the way Over100's
  `C_block` was. Test explicitly whether cross-subject-averaged RSM
  reliability depends on the degree of run-position overlap between the
  held-out subject and the group; if reliability is uniform regardless of
  how different the held-out subject's task order was from the group's, that
  is strong evidence the effect is not a design artifact, in a way Over100
  could never test directly.
- Unit of inference: the set of held-out subjects, not folds (folds are not
  independent when group membership overlaps).

## 5. Dimensionality

- F_cv(r): fraction of one split's variance captured by the cross-fitted
  rank-r basis of the other split (0 shared beta files between splits,
  verified programmatically). Null = matched random subspace, ≥1000 draws.
  Ranks tested: 1 through min(12, n_conditions − 1) = 1–12 (13 conditions ->
  rank ceiling 12; smaller than Over100's 103-condition/rank-50 ceiling by
  construction; this is a scale difference to report, not a discrepancy to
  explain away).
- Effective-rank / participation-ratio curves reported alongside F_cv, with
  the same caveat as Over100: saturation of these estimators at high rank is
  a noise-floor property, not evidence of a repertoire limit.

## 6. Distributed-geometry test

- Cross-fitted PCA (components estimated on the *other* split).
- Deflation: remove top-k components, k ∈ {1,2,3,5,10} (k=20 not applicable;
  rank ceiling is 12), recompute RSM reliability.
- Restriction: keep only top-k components, same k set, recompute.
- Null: Mantel permutation ≥1000 draws per subject.
- Candidate k values are fixed above, before any result is seen, so that k
  is never chosen post hoc.

## 7. Subspace stability

- Projector overlap `tr(P_A P_B)/r` between rank-r right-singular bases of
  the two splits, r ∈ {1,2,3,5,10}, against the same-task-balanced null
  (condition labels permuted within task). Flagged, as in Over100, as
  invariant to permuting condition labels and therefore never sufficient
  alone to demonstrate a cognitive core.

## 8. Seeds / software

- Seed **20260910** (date-matched to this project's start); stability
  additionally checked at 12345 if time allows.
- `.venv` (this project's own, not Over100's): numpy, scipy, pandas,
  nibabel, nilearn, scikit-learn, matplotlib.

## 9. Model classification and replication criteria

Candidate models, as defined for Over100:

- **A**: compact low-dimensional core: a small privileged subspace carries
  the representation.
- **B**: stable core plus a reliable, expanding periphery.
- **C**: broadly distributed reproducible geometry with no uniquely
  privileged tiny core.
- **D**: partially identifiable structure, limited by measurement
  reliability.

Possible outcomes: strong replication, partial replication, non-replication or contradiction. A
STRONG replication of Over100 requires that independent RSM reliability
exceeds the matched null, that the geometry survives removal of the leading
PCs, and that there is no compelling evidence for concentration in a tiny
core. Any change to these criteria would have to be recorded, with its date, before the
relevant result is computed.
