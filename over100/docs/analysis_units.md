# Analysis units of ds002306

Built entirely from the dataset's own `events.tsv` files (all 108 = 6
subjects × 18 runs, parsed in full) and BIDS sidecars, cross-checked against
the authors' canonical task list (`TaskList.mat`, from the companion OSF
repository, used here only as a name cross-check, not as neural data) and
the dataset `README`. Raw numbers reproducible from
`results/TASK_INVENTORY.tsv`, `results/DATASET_INVENTORY.tsv`.

## 1. Are the 103 labels truly separate tasks?

The BIDS `task-` entity itself only takes two values, **`test`** and
**`training`**: these are acquisition-protocol splits, not task identity.
The actual task identity lives in the `trial_type` column of each run's
`events.tsv`. Every one of the 103 names in the authors' `TaskList.mat`
appears as a `trial_type` in the events data, and no `trial_type` outside
that list appears except one (`FeedbackPos`, see Q3). So: **yes**, the 103
labels are the dataset's real task identities, but they are encoded as
within-run event/condition labels, not as separate BIDS runs or task
entities. **The true analysis unit is (subject × trial_type), estimated
from events nested inside long multi-task runs, not (subject × BIDS task
× run).**

## 2. Are some tasks separate conditions within the same paradigm?

Each of the 18 runs per subject is a single continuous scan (TR=2s)
containing a rapid sequence of ~20+ short blocks (durations 2–12 s, task-
specific and fixed per task; see `duration` column of
`results/TASK_INVENTORY.tsv`), each block a different one of the 103 tasks,
drawn from a counterbalanced schedule. So yes: all 103 "tasks" are
conditions multiplexed within a shared event-related/block design, not
separate paradigms/runs. A first-level GLM must model all conditions
present in a run jointly (single design matrix per run, ~20–30+ regressors),
not one task per run.

## 3. Are any essentially rest or baseline?

Two explicit conditions, `RestOpen` and `RestClose`, are part of the
official 103-task list and function as low-level baseline conditions
(eyes-open / eyes-closed rest). They are retained in the task inventory
(each with the same balanced 12-repeats-per-subject structure as every
other task) but flagged `baseline_rest` in `provisional_category` and
should be treated specially in the core/periphery and rank-growth analyses
(e.g. as a natural near-zero-activation reference, not excluded outright).

Separately, **`FeedbackPos`** (1188 trials total, 6/6 subjects, always
2 s duration, appearing in essentially every run, 108/108 run-instances)
is **not** one of the 103 named tasks; it is a feedback-display marker
(likely shown after certain response-requiring trials). It must be excluded
from the task-activation-pattern matrix `X_subject` and instead modeled as
a nuisance/confound regressor in the GLM design (it is a real, timed event
that will otherwise leak into neighboring task-block estimates if omitted
entirely). This is recorded in `results/TASK_INVENTORY.tsv` (`notes`
column) and `results/qc/exclusions.tsv` once QC is run.

## 4. Are there repeated runs per task?

Yes, and the design is **exactly balanced**: every one of the 103 tasks
occurs **exactly 12 times per subject** (verified across all 6 subjects,
zero variance): 4 repetitions distributed across the 6 `test` runs and 8
repetitions distributed across the 12 `training` runs (also exactly
balanced, zero variance across all 103 tasks: test=24 trials/task summed
over 6 subjects = 4/subject; training=48/task summed = 8/subject). This
gives a strong, ready-made basis for split-half / repeated-run
cross-validation without needing to construct
artificial splits: **the test/training split is itself a natural,
independent, non-overlapping partition of repeats for every task.**

## 5. Is there a natural task-vs-baseline contrast?

Yes: `RestOpen`/`RestClose` provide an explicit, task-matched baseline
(same balanced 12-repeats structure as every cognitive task) rather than
requiring an implicit/estimated-intercept baseline. Task > rest contrasts
are directly constructible.

## 6. Are task estimates directly comparable?

Within a subject: yes, by construction: all 103 tasks + rest share the
same acquisition (same scanner, sequence, TR=2s, same 18-run session, same
event-related design logic), so GLM betas/contrasts computed with a common
pipeline and common nuisance model are directly comparable across tasks.
Across subjects: comparable modulo standard between-subject anatomical
alignment (addressed by normalization to a common space);
no session-level confound differentiates subjects (all 6 have an identical
18-run/103-task protocol).

## 7. Are task labels available for all six subjects?

Yes, confirmed for all 103 tasks × all 6 subjects × exactly 12 repeats each
(zero missing-data cells; see counts above). This was verified directly
from parsing all 108 `events.tsv` files, not assumed.

## 8. Can independent task estimates be obtained for reliability analysis?

Yes: the test/training split (Q4) gives an immediate, principled
independent-halves structure for every task (4 vs 8 reps), and within the
12 training runs there is additional freedom to build further independent
subsets (e.g. odd/even run halves) for split-half reliability if needed.
This directly supports the cross-validation schemes of the analysis
(repeated-run holdout, split-half) without any custom re-partitioning
scheme being needed to invent independence; it already exists in the
design.

## Consequences for the analysis

- **Analysis unit:** (subject, trial_type) activation estimate, one row of
  `X_subject`, computed from a per-run GLM that models all conditions
  present in that run (task blocks convolved with HRF) + `FeedbackPos` as
  nuisance + motion/drift regressors, then combined across a subject's 18
  runs (fixed-effects or run-concatenated design with run-wise intercepts).
- **Repeats are preserved, not collapsed**, through the reliability and cross-validation analyses, so
  that reliability and cross-validated reconstruction dimensionality
  can be computed from genuinely independent repeat estimates
  rather than in-sample splits.
- **`FeedbackPos` is excluded** from the 103-task activation matrix.
  `RestOpen`/`RestClose` are retained but flagged as baseline, with
  sensitivity analyses run with and without them.
- Given the fully balanced design, no subject or task needs to be dropped
  for missing data.
