# Is cognitive task geometry low-dimensional? Tests in two fMRI datasets

A common idea is that many cognitive tasks share a small set of "core" neural dimensions. This repository tests that idea in two public fMRI datasets, with controls for design confounds and a replication whose analysis was specified before its data were processed:

- **Over-100-Task** ([ds002306](https://openneuro.org/datasets/ds002306)): 103 tasks in 6 deeply sampled participants.
- **DMCC55B** ([ds003465](https://openneuro.org/datasets/ds003465)): 13 conditions from four cognitive-control tasks in 55 participants. It was chosen for the replication because its task order is counterbalanced across participants; in Over-100-Task it is identical for everyone.

## Main findings

**Individual task patterns are not identifiable; the relational geometry is.** A task's activation pattern in one half of the data does not pick out the same task in the other half (Over-100-Task: 0/6 participants above a permutation null; DMCC55B: median accuracy at chance, 1/13). Which tasks resemble which does replicate:

| | Over-100-Task | DMCC55B |
|---|---|---|
| Within-participant RSM reliability | r = 0.051 raw; **0.028** after removing shared run structure (6/6 positive, 4/6 p < .05) | median r = 0.88 raw; **0.68** after same-task control (55/55 positive) |
| Against the strictest null | 5/6 participants (run-balanced label shuffle) | 18/55 (labels permuted within task); 53/55 against a Mantel null |
| Generalization to held-out participants | median r = 0.026 after run control; 12/12 folds positive | median r = 0.82–0.83; 55/55 participants in both directions |
| Removing the top 10 principal components | r 0.051 to 0.050 | 99.8% of the reliability retained |
| Top 10 components alone | r = 0.028, significant in 3/6 | about 35% of the full reliability |

**The geometry is distributed, not carried by a small core.** In Over-100-Task, no subspace below rank 20 beat a run-balanced null in most participants. Both datasets support the same model: reproducible relational geometry with no privileged low-dimensional core. Over-100-Task is additionally limited by measurement reliability. By the criteria set before its data were processed, DMCC55B is a strong replication.

**Run structure matters in Over-100-Task.** Run co-occurrence predicts the RSM (r = 0.65 in TEST, 0.33 in TRAINING), and about 45% of the raw effect is shared design structure. All reported statistics control for it, and the significance tests shuffle task labels within runs. The 234 reported statistics were also recomputed with separately written code: 221 agree, and every deterministic statistic agrees to better than 1e-6. Write-ups: [over100/results/results.md](over100/results/results.md) and [dmcc_replication/results/dmcc/results.md](dmcc_replication/results/dmcc/results.md).

![Over-100-Task: RSM reliability within participants and in held-out participants, before and after removing run structure](over100/figures/rsm_reliability_run_control.png)

*Over-100-Task. Blue: raw correlation between RSMs; orange: after removing each block's run structure; grey ticks: 95th percentile of the run-balanced null.*

![DMCC55B: same-condition pattern reliability is near zero, while RSM reliability is high before and after same-task control](dmcc_replication/figures/dmcc/FIG_D1_pattern_vs_geometry.png)

*DMCC55B. Left: same-condition pattern correlations between run 1 and run 2 (55 participants × 13 conditions). Right: RSM reliability per participant before and after same-task control. More panels: [component ablation](dmcc_replication/figures/dmcc/FIG_D4_PC_ablation.png), [dimensionality](dmcc_replication/figures/dmcc/FIG_D3_dimensionality.png), [held-out participants](dmcc_replication/figures/dmcc/FIG_D5_cross_subject.png).*

## Design

| | Over-100-Task | DMCC55B |
|---|---|---|
| Independent split | TEST block (6 runs, 4 repetitions per task) vs TRAINING block (12 runs, 5–8 repetitions) | Run 1 (AP phase encoding) vs run 2 (PA) |
| Preprocessing and GLM | SPM25: realignment, segmentation, native-space first-level GLM per run (AR(1), 128 s high-pass, 6 motion regressors); unsmoothed primary stream, 4 mm sensitivity stream; MNI stream for cross-participant tests | fMRIPrep 1.3.2 derivatives; nilearn first-level GLM per run with fMRIPrep cosine, motion and aCompCor regressors |
| Patterns | Condition betas, voxel-mean and across-task centred within each split | Same centring rules |
| Main confound control | Each block's RSM residualised on its own run co-occurrence; run-balanced label shuffle | Same-task residualisation; labels permuted within task; per-participant run-position test |
| Analysis specification | [over100/results/results.md](over100/results/results.md), Methods | [dmcc_replication/docs/replication_plan.md](dmcc_replication/docs/replication_plan.md), written before any imaging data were processed |

## Code

```text
over100/
  src/            reliability and identification, RSM reliability with permutation nulls,
                  spectra and cross-validated reconstruction, subspace overlap (Gram-trick bases),
                  core/periphery decomposition, data access and checksum-verified download
  scripts/        numbered pipeline 01–34: reliability, dimensionality and nulls (02–17); data checks,
                  recomputation, run-balanced nulls and run-structure controls (23–33); figure (34)
  scripts/spm/    SPM25 batch scripts: preprocessing, first-level GLM, contrasts, normalisation, QC
  scripts/spm_helpers/  BIDS events to SPM condition files; SPM.mat (HDF5) to beta manifests
  tests/          synthetic-data checks of the geometry primitives
dmcc_replication/
  src/dmcc_common.py   condition set, centring, RSMs, same-task matrix, residualisation
  scripts/             betas (per participant: download, GLM, delete), reliability and nulls,
                       dimensionality and component ablation, task-order check, figures
  tests/               synthetic checks, including that the within-task null rejects
                       task-level-only structure
```

## Run

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q over100/tests dmcc_replication/tests   # synthetic data, about 2 s
```

**Over-100-Task** (run from `over100/`; needs MATLAB R2024a and SPM25, located through `SPM_DIR`):

1. `python scripts/01_download_dataset.py` downloads the raw dataset (about 22.5 GB) from the public OpenNeuro S3 mirror and verifies checksums.
2. `scripts/spm_helpers/prepare_work_copy.py` and `make_condition_files.py` prepare SPM inputs. In MATLAB, run `scripts/spm/spm25_sanity_check.m`, `run_sub01_benchmark.m` and `run_all_subjects.m`, then `normalize_all_subjects.m` for the MNI stream. `scripts/spm_helpers/build_beta_manifest.py` indexes the beta images.
3. Run the numbered Python scripts in order, from `01b` to `34`.

**DMCC55B** (run from `dmcc_replication/`):

```sh
datalad clone https://github.com/OpenNeuroDatasets/ds003465.git data/raw/ds003465   # metadata only
python scripts/design/dmcc_design_checks.py
python scripts/representations/build_dmcc_betas.py --all
python scripts/reliability/dmcc_pattern_and_rsm_reliability.py
python scripts/dimensionality/dmcc_dimensionality_and_distributed_geometry.py
python scripts/nulls/dmcc_run_position_confound_test.py
python scripts/figures/make_dmcc_figures.py
```

`build_dmcc_betas.py` downloads one participant's preprocessed runs at a time and deletes them after fitting.

## Limitations

- **Over-100-Task.** There are only 6 participants. All six share one task-to-run assignment, so at the group level shared design cannot be fully separated from shared cognitive geometry. The dataset has no fieldmaps, and orbitofrontal coverage is poor. Controlled effects are small (r ≈ 0.03), and the analysis needs across-task centring.
- **DMCC55B.** Thirteen conditions cap the rank at 12, so dimensionality comparisons with Over-100-Task are qualitative. The GLM uses OLS rather than AR(1), a change recorded in the replication plan before any beta map was used; only beta point estimates are analysed. Same-task residualisation removes only the average same-task versus different-task difference, so the controlled correlation still includes which tasks resemble which. Condition-level geometry beyond that is what the strict within-task null tests, and 18 of 55 participants pass it.

## Data

No imaging data are included. Both datasets are CC0 on OpenNeuro:

- Over-100-Task, [doi:10.18112/openneuro.ds002306.v1.0.3](https://doi.org/10.18112/openneuro.ds002306.v1.0.3); Nakai & Nishimoto, *Nature Communications* 2020, [doi:10.1038/s41467-020-14913-w](https://doi.org/10.1038/s41467-020-14913-w).
- DMCC55B, [doi:10.18112/openneuro.ds003465.v1.0.8](https://doi.org/10.18112/openneuro.ds003465.v1.0.8); cite [doi:10.1101/2021.05.28.446178](https://doi.org/10.1101/2021.05.28.446178) and [doi:10.1162/jocn_a_01768](https://doi.org/10.1162/jocn_a_01768), as the dataset requests.

`over100/results/DOWNLOAD_MANIFEST.tsv` lists every downloaded file with its checksum.

## Licence

MIT (see `LICENSE`).
