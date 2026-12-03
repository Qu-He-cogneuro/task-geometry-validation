# Choice of the replication dataset: DMCC55B (ds003465)

Written 2026-09-10 from OpenNeuro GraphQL metadata and a `datalad clone` of
the dataset's BIDS metadata (git-annex pointers only, no imaging content),
before any imaging data were analysed.

| field | value |
|---|---|
| OpenNeuro snapshot | v1.0.8, published 2021-01-28 |
| Authors | Braver, Kizhner, Tang, Freund, Etzel |
| Raw dataset size (OpenNeuro) | 193.2 GB |
| Subjects | 55 unrelated adults (31 overlap with HCP Young Adult) |
| Sessions | `ses-wave1bas` only (baseline wave of a 3-wave protocol) |
| Task battery | AX-CPT (`Axcpt`), cued task-switching (`Cuedts`), Sternberg (`Stern`), Stroop |
| Runs | 2 per task (run-1 = AP phase encoding, run-2 = PA; always consecutive), 8 functional runs per subject |
| Conditions (`trial_type`) | Stroop: Con, InCon; Cuedts: Congruent, Incongruent; Axcpt: AX, AY, BX, BY, Ang, Bng; Stern: NN, NP, RN (RP rare or absent); 13 conditions in total |
| Derivatives in the dataset | fMRIPrep 1.3.2 for all 55 subjects (MNI152NLin2009cAsym preprocessed BOLD, confound regressors) |
| Task order across subjects | **Counterbalanced.** The dataset README states that task order was "randomly assigned to each person (counter-balanced)"; reconstructing each subject's order from `AcquisitionTime` in the BOLD sidecars gives 25 distinct orders among 55 subjects (`scripts/design/dmcc_design_checks.py`). |
| Run-1/run-2 assignment | Fixed (run-1 always AP, run-2 always PA); used as the independent split, analogous to Over100's TEST/TRAINING blocks |

## Why this dataset

Over100 assigns tasks to runs identically for all six subjects, so shared
design structure cannot be fully separated from shared cognitive geometry
across subjects. DMCC55B randomizes task order per subject. A positive
cross-subject result here is therefore stronger evidence against a
design-confound explanation than anything Over100 alone can provide. The full
nuisance control is still applied, and the expectation, stated before any RSM
was computed, was that design nuisance would predict the RSM much more weakly
than in Over100 (r = 0.65 TEST / 0.33 TRAINING).

A third candidate, the Multi-Domain Task Battery (ds002105), was checked the
same way and not used for this test: its task-to-run assignment is identical
across all 24 subjects, which reproduces Over100's limitation.
