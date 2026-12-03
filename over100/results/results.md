# Over-100-Task: methods and results

## Data

| Item | Value |
|---|---|
| Dataset | OpenNeuro ds002306 (Nakai & Nishimoto, Over-100-Task), 6 participants, all retained |
| Conditions | 103 tasks, the same set in every participant. `FeedbackPos` is not a task and is excluded; `RestOpen` and `RestClose` are kept and tested in a sensitivity analysis |
| TEST block | 6 runs, 4 repetitions per task (412 maps) |
| TRAINING block | 12 runs, 5 to 8 repetitions per task, mean 7.6 (783 maps) |
| Design | Each task appears at most once per run; the task-to-run assignment is identical in all six participants |
| Exclusions | None. Two of 108 runs exceed the motion flags (both sub-05) and were kept |

Preprocessing (SPM25 25.01.02, MATLAB R2024a; `docs/preprocessing.md`): realignment, per-run slice timing, coregistration, unified segmentation, and a first-level GLM per participant (18 sessions, canonical HRF, AR(1), 128 s high-pass, 6 motion regressors). Analyses use beta maps, not t-maps.
- **Native space and no smoothing are primary.** The native-space mask is grey matter (`c1 > 0.5`) within the SPM analysis mask, giving 67k to 85k voxels per participant. Smoothing at 4 mm FWHM is a sensitivity analysis.
- **MNI space is used for cross-participant analyses only.** These use the averaged per-condition maps, and the common mask has 134,364 voxels.

## Methods

**Patterns.** A pattern is the mean beta map of a task over all of its repetitions within one block. It is centred over voxels, then across tasks (per voxel) within the block. Centring never crosses blocks (`src/reliability.py`).

**Within-participant test.**
- The representational similarity matrix (RSM) of a block holds the Pearson correlations between its 103 task patterns. Only the strict upper triangle (5,253 pairs) is used.
- The statistic is the correlation between the TEST and TRAINING upper triangles.
- **Run-structure control.** Each block's RSM is residualised on its own run co-occurrence matrix: C(i, j) is the number of runs of the block containing both task i and task j.
- **Main null.** Task labels are permuted within each run at the repetition level (2000 permutations), and the whole averaging and centring pipeline is reapplied. This keeps each pseudo-task's run occupancy, repetition count and run-nuisance load.
- **Secondary null.** A Mantel permutation of the RSM (10,000 permutations).
- **p-values.** Computed as p = (1 + #{null ≥ observed}) / (1 + n). They are not averaged across participants; results are reported as the number of participants with p < .05.

**Cross-participant test.**
- The group RSM is the mean of the five other participants' RSMs in one block. The held-out participant is evaluated in the other block, in both directions, which gives 12 folds.
- The unit of inference is the six held-out participants, because the folds share participants.
- Same-block comparisons serve only as a negative control.

**Dimensionality.**
- **F_cv(r):** the fraction of one block's variance captured by a rank-r basis estimated on the other block (ranks 1 to 50), against random subspaces of matched rank. No beta file is shared between the blocks.
- **Deflation and restriction:** the top k components (k = 1, 2, 3, 5, 10), estimated on the other block, are removed or kept alone, and RSM reliability is recomputed.
- **Subspace stability:** the projector overlap tr(P_A P_B)/r between the blocks' rank-r bases, against the run-balanced label shuffle. This overlap is unchanged by permuting task labels, so on its own it cannot show a cognitive core.

## Results

**Single-task patterns are not identifiable.**
- The median same-task correlation between TEST and TRAINING is 0.017.
- Top-1 identification is 1.9%, against a null 95th percentile of 2.9%. No participant is above the null, and only 1 of 12 folds across participants.

**The relational geometry replicates within participants.**
- Raw RSM reliability is r = 0.051, with p < .05 in 6/6 participants against the Mantel null.
- **The run structure inflates it.** Run co-occurrence predicts the within-block RSM (r = 0.65 in TEST, 0.33 in TRAINING; 0.63–0.67 and 0.29–0.37 across participants). The task-to-run assignment is identical in every participant.
- **The two blocks' designs are nearly independent** (correlation of their co-occurrence matrices +0.031), which protects the cross-block comparison.
- **After run control,** r = 0.028: positive in 6/6 participants and p < .05 in 4/6 (sub-01 p = .052, sub-03 p = .091).
- **Against the run-balanced label shuffle,** the null mean rises from about 0 to 0.014, so about a quarter of the raw correspondence can be produced by run structure alone. The observed value exceeds the null in 5/6 participants (sub-03 p = .050–.059 across seeds).

![RSM reliability before and after run-structure control, within participants and for held-out participants](../figures/rsm_reliability_run_control.png)

**It generalises to held-out participants.**
- Raw median r = 0.048 (12/12 folds p < .05). After run control: median r = 0.026, all 12 folds positive, 8/12 with p < .05, and all 6 held-out participants positive in both directions.
- Comparing participants within the same block gives r = 0.92, which barely changes under run control. All participants share the same run design within a block, so this near-perfect correspondence reflects the design, and same-block results serve only as a negative control.

**The effect is pairwise.** Removing all additive task effects (RSM_ij ≈ μ + a_i + a_j) leaves 104% of the raw correspondence (6/6 participants). The replicating structure is therefore which tasks resemble which, not a per-task amplitude or reliability gradient.

**Other explanations tested** (`scripts/26_confounds.py`, `28_loso_confounds.py`, `33_repetition_imbalance.py`):

| Candidate | Test | Result |
|---|---|---|
| Run or temporal distance | Run-distance regressors added | r = 0.031, 5/6 |
| Head motion | Per-task framewise displacement, products and differences | r = 0.039, 5/6 |
| Duration, event count, pattern norm | Pairwise regressors | r = 0.051, 6/6 |
| Unequal TRAINING repetitions (5–8) | Not related to task family (F = 0.82) or same-task reliability (r = +0.004); TRAINING rebuilt with 5 repetitions per task | r = 0.026, 4/6, all positive, rank order preserved |
| Coarse task families | Correlation of the RSM with same-family membership | 0.002 and 0.021 |
| Rest conditions | Both excluded | r = 0.054 |
| Spatial smoothness | 4 mm smoothing with a matched null | Signal and null rise together; p-values unchanged |

Run assignment is unrelated to cognitive content (correlation with same-family membership +0.009), so removing it removes nuisance rather than task similarity.

**No low-dimensional core.**
- **Subspace overlap.** With the run-balanced null, participants with p < .05 by rank are 1/6, 1/6, 2/6, 3/6, 2/6 and 6/6 at ranks 1, 2, 3, 5, 10 and 20.
- **Run-balanced versus free shuffle.** A free within-block label shuffle produces pseudo-tasks that are not balanced across runs. It gives a different picture at intermediate ranks: at rank 10, for example, 5/6 participants exceed the free null but only 2/6 the run-balanced one.
- **Deflation.** Removing the top 1 to 10 cross-fitted components leaves RSM reliability unchanged (0.0509 to 0.0497, 6/6 at every k). The top k components alone reach significance in at most 3/6 participants, at about half the full effect.
- **Remaining structure.** Reliable structure remains above the matched null after removing a core of any rank from 1 to 20. These ranks are nested, not independent tests.
- **Reconstruction.** Cross-validated reconstruction is still rising at r = 50 (F_cv = 0.214, null 95th percentile 0.00068). Effective-rank curves flatten over the same range, a noise-floor property of the estimator rather than a limit of the task repertoire.

**Reliability grows with averaging.** The cross-block discrimination index d rises from 0.0037 to 0.0126 from 1 to 4 repetitions per side. It is monotonic in 5/6 participants, at 500 bootstrap draws and three seeds. No saturation point can be inferred.

## Reproduction check

`scripts/23_data_checks.py` runs 22 structural checks of the data (for example, disjoint beta files between blocks, no task twice in a run, aligned matrix rows). All pass (`data_checks.tsv`).

`scripts/24_reproduction_check.py` recomputes 234 reported statistics with separately written code that does not import the analysis modules (`reproduction_check.tsv`):
- 221 agree within tolerance, and every deterministic statistic agrees to better than 1e-6.
- The other 13 are resampling estimates that differ because the analysis scripts used fewer draws.
- A Gram-matrix formulation of the subspace statistics reproduces the overlaps to 6.1e-10.

## Interpretation

Across 103 tasks in six densely sampled participants, single-task activation patterns are close to unidentifiable. The pairwise relational structure among tasks, however, is weakly but reproducibly preserved:
- within most participants, and in every held-out participant, after controlling the shared run design;
- it survives the removal of the top 10 components;
- no rank below 20 exceeds a matched null in most participants.

About 45% of the raw correspondence comes from shared acquisition structure. What remains is pairwise, and its dimensionality is not identifiable with 4 to 8 repetitions per task.

## Limitations

1. Six participants.
2. All six share one task-to-run assignment. At the group level, shared design cannot be fully separated from shared cognitive geometry, which is why the DMCC55B replication uses a counterbalanced design.
3. The dataset has no fieldmaps, and orbitofrontal coverage is poor (0.36).
4. The analyses require across-task centring (0/6 significant on raw patterns), applied identically to observed data and nulls.
5. The controlled effects are small (r ≈ 0.03).

A stimulation study testing whether tasks with similar cognitive geometry produce similar perturbation responses would need three things:
- counterbalanced task-to-run assignment;
- geometry defined within participants;
- about 25 or more repetitions per task and block, to detect r = 0.10.
