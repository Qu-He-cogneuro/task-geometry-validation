# DMCC55B (ds003465): results

All 55 participants were processed without failures. The methods follow `docs/replication_plan.md`, which was written before any imaging data were processed. One change was recorded there before any beta map was used: the GLM noise model is OLS instead of AR(1), for computational reasons. Only beta point estimates are analysed.

## Independent split

Run 1 (AP phase encoding) against run 2 (PA). Each task's two runs are always acquired consecutively in this order, so the split is part of the dataset's design rather than an analysis choice.

## Single-condition patterns

Same-condition correlations between the runs are near zero (median 0.0013 over 55 participants × 13 conditions, after centring). Median top-1 identification accuracy is 0.077, exactly chance (1/13); 21 of 55 participants exceed chance. As in Over-100-Task, individual condition patterns are not identifiable.

## Relational geometry

RSM reliability between the runs, after removing the same-task structure:

| Measure | Value |
|---|---|
| Median r, raw | 0.881 |
| Median r, same-task controlled | **0.680** (range 0.175 to 0.964) |
| Participants with r > 0 | 55/55 |
| p < .05, labels permuted within task (main null) | 18/55 |
| p < .05, Mantel null | 53/55 |

The within-task permutation null is the strictest test: it asks for condition-level structure beyond which task a condition belongs to.

## Design controls

`scripts/design/dmcc_design_checks.py` reconstructs each participant's task order from the metadata, and `scripts/nulls/dmcc_run_position_confound_test.py` tests run position against the neural RSMs.
- Same-task membership is the dominant structure in the RSM (mean |r| = 0.85) and is removed from every reported number.
- Distance in run position also correlates with the raw RSM (mean |r| = 0.61). It is collinear with same-task membership, because a task's two runs are always adjacent, and the same residualisation removes it.
- Task order differs between participants (25 distinct orders in 55 participants; `docs/dataset.md`), so run-position effects cannot add up coherently in a group average. Consistent with this, comparing participants within the same run gives a median r of 0.814, no higher than the cross-run comparison (0.82 to 0.83). In Over-100-Task, where all participants share one design, the same-block comparison (0.92 to 0.94) far exceeds the cross-block one (0.026 to 0.048).

## Held-out participants

The group RSM of the other 54 participants in one run is compared with the held-out participant's RSM in the other run, in both directions. Median r = 0.832 and 0.819; all 55 participants are positive in both directions.

## Dimensionality and leading components

- Cross-validated reconstruction F_cv is still rising at the highest rank tested (0.0006 at rank 1, 0.0052 at rank 10). With 13 conditions the rank ceiling is 12, so the comparison with Over-100-Task (103 tasks, ranks up to 50) is qualitative.
- Removing the top 1 to 10 cross-fitted components leaves same-task-controlled RSM reliability almost unchanged: 0.6214 without removal and 0.6204 after removing ten components (99.8% retained; `figures/dmcc/FIG_D4_PC_ablation.png`).
- Keeping only the top k components captures part of the reliability: 0.079 at k = 1, rising to 0.219 at k = 10 (about 35% of the full 0.621). Most of the reliable geometry lies outside the leading ten dimensions.

## Comparison with Over-100-Task

The replication criteria of `docs/replication_plan.md` (section 9) are met:
- RSM reliability exceeds the matched null;
- the geometry survives the removal of leading components;
- there is no evidence that it is concentrated in a small core.

DMCC55B adds what Over-100-Task could not provide. Its task order is counterbalanced across participants, which rules out shared design as the explanation for cross-participant generalisation. The controlled reliability is also much larger (median 0.68 against 0.028).

The median controlled reliability was similar at interim checks during processing (0.544 at N = 15, 0.626 at N = 26, 0.628 at N = 37, 0.680 at N = 55).

## Limitations

1. Thirteen conditions limit the rank to 12, so dimensionality comparisons with Over-100-Task are qualitative.
2. The GLM uses OLS rather than the AR(1) model of the Over-100-Task SPM pipeline. Only beta point estimates are used, never standard errors.
3. One participant has a small analysis mask (56,012 voxels against about 144,000 to 151,000 for the others, probably reduced field of view). Its RSM reliability is within the range of the others (controlled r = 0.340, Mantel p = 0.0065), and it is included in all results.
