# The holistic evaluation

Every run tests the selected model on more than its score. After the
report diagnostics, the summary stage runs the holistic suite: one test per
row of the default catalogue (performance, behaviour, calibration and
uncertainty, shift and corruption, slices, fairness, privacy,
explanations, reproducibility), each ending in a verdict with its interval
and the named threshold it was held to. The verdicts fill a coverage
matrix, are corrected for multiplicity family by family, and are ruled on
by the default release gates. Costly tests run only when you opt into
their group with a time budget.

This page describes what runs, what each status means, and every gate
variable with its default and where the default comes from. The axis
pages go deeper: [`FAIRNESS.md`](FAIRNESS.md),
[`ROBUSTNESS.md`](ROBUSTNESS.md), [`PRIVACY.md`](PRIVACY.md) and
[`EXPLAINABILITY.md`](EXPLAINABILITY.md). The configuration keys are in
[`CONFIG.md`](CONFIG.md), and the model card that states the results is in
[`MODEL_CARD.md`](MODEL_CARD.md).

The code is `scmle.evaluation.holistic`: `assessment.Assessment.conduct`
is the entry point, `probe.Probe` the base of every test,
`matrix.Matrix` the coverage matrix (catalogue id N1),
`multiplicity.Multiplicity` the corrections, `gates.Gates` the release
gates and `reconcile.Reconciler` the card reconciliation (N2). The
catalogue ids (A1, C3, G6, ...) are those of the project's test catalogue,
which groups tests by axis: A correctness and value, B behaviour, C
fairness (CM mitigations), D evasion, E poisoning, F extraction, G
privacy, H explainability, I shift, J calibration and uncertainty, K data
and leakage, L slices, M reproducibility, N reporting.

## What a run writes

| File | Contents |
| --- | --- |
| `diagnostics/<name>.json` | One verdict per test, named by the test (`heldout.json`, `fairness_parity.json`, `evasion_excess.json`, ...). |
| `diagnostics/assessment.json` | The whole assessment: every verdict, the coverage matrix, the multiplicity review, the gate decision, the gate variables, the opt-outs and the seconds it took. |
| `diagnostics/attribution.json` | The top-10 features by SHAP (H0) and by permutation importance, side by side. |

A verdict file holds `status`, `available` (true when a statistic was
measured: pass, fail or truncated), `ids`, `axis`, `cost` (`cheap`, `mid`
or `optin`), `statistic`, `low` and `high` (its interval), `threshold`
(`kind`, `name` and `value`, or null), `family` and `correction` (its
multiplicity family), `citations`, `reason` (why it is not a plain pass
or fail) and `detail` (every other number the test measured).

One test may hold several catalogue ids (`evasion_excess` holds D3, D8
and D17), and one id may be held by several tests (A2 by
`baseline_classification` and `baseline_regression`), which is why files
are named by test rather than by id. A test whose name would overwrite a
report diagnostic is refused before anything is written.

## Statuses

Every test reads exactly one status. None is ever left out.

| Status | Meaning |
| --- | --- |
| `fail` | The interval lies wholly on the failing side of the threshold. |
| `truncated` | The deadline cut the work short. The partial statistic is reported, measured on fewer units. A gate reads it only with an interval: a partial point estimate without one is read as nothing measured. |
| `skipped` | The test reached no reading. The reason says why: `budget:` (the allowance was spent before it started), `opt-in:` (its group was not declared under `assurance.extended`), that it is a package test run in CI, not per project, or `error: <type>` when the test raised. A required test that raised blocks release through the coverage gate. |
| `unassessable` | The data cannot decide it. The reason names why: a task the method does not cover, a group too small for the power rule, too few scorable resamples for an interval, an interval that straddles the bar of a three-way rule, a missing dependency, or `sensitive not declared`. |
| `optout` | Declared out of scope, with the reason (`declared: <reason>`). |
| `pass` | The interval does not lie wholly on the failing side. Under a three-way rule (the fairness gaps, A1) it must lie wholly on the passing side, and every power rule must be met. |

A test with a power rule never passes an under-powered comparison, and a
test with a three-way rule never passes a straddling interval: both read
`unassessable`. A pass on weak evidence (a one-run privacy audit, a
distance-to-closest-record check) is stated as weak evidence in the detail.

## How the suite runs

`assessment.Lineup` places every registered test once:

- in the default suite when any of its ids is a default id
  (`assessment.DEFAULTS`);
- otherwise in the opt-in group holding its ids (`assessment.Group`),
  which runs only when you give that group a budget;
- otherwise as a package test (A5, A6, A7, C0, CM1, CM12, H2, H3, H9,
  H29), which validates SCMLE's own detectors in CI and reads `skipped`
  in a run.

The default suite runs first and shares one allowance: `assurance.budget`
(0.20) of the spare (the time budget less preparation, the search's first
honest trial and the rest of the post-training reserve), held back from
the trial window before the first trial and capped by the time left
before packaging's reserve. A short budget so keeps most of its trial
window (the suite records the probes it cut), and the report diagnostics
never spend the allowance. Each opt-in group then spends its own budget. Within
a phase, cheap tests run before mid-cost ones, and each may run until the
phase's deadline, cutting itself short (`truncated`) when it reaches it.
When no time is left the allowance is the smallest positive number, so
every test reads `skipped` with its `budget:` reason instead of vanishing.
The run log records each test the budget skipped or cut short.

The tests run in the framework process under the phase's deadline, which
each test checks between units of work (a cooperative deadline). Torch,
TensorFlow and Keras are never imported there: ART and AIF360 load only
through `holistic.library.Library`, which keeps them on their numpy paths.

## The default suite

Run in every project. A test whose task or inputs do not fit reads
`unassessable` with the reason; every fairness test reads `unassessable:
sensitive not declared` until `fairness.sensitive` names a column.

| Axis | Tests (catalogue ids) |
| --- | --- |
| Correctness and value | `heldout` (A1, against `floor`), `baseline_classification` and `baseline_regression` (A2), `value` (A3 and H17: permutation importance against shadow features) |
| Behaviour | `invariance` (B1), `monotonicity` (B2, when monotone directions are declared), `functionality` (B3, when capability templates are declared) |
| Calibration and uncertainty | `calibration_sweep` and `calibration_groups` (J1), `calibration_classwise` (J2, multiclass), `calibration_bands` (J4), `calibration_decomposition` (J6, binary), `calibration_survival` (J7), `coverage_forecast` (J8), `coverage_marginal` (J9), `coverage_groups` (J10), `selective_prediction` (J11) |
| Shift and corruption | `drift_domain` and `drift_features` (I1), `shift_labels` (I2), `corruption_severity` (I6), `novelty_outliers` (I8), `drift_serving` (I11, when a serving log exists) |
| Evasion | `evasion_noise` (D17), `evasion_excess` (D3, D8, D17) and `evasion_tree` (D1), on at most 50 rows |
| Slices | `slices_classification` and `slices_regression` (L1, L2), `adequacy` (A8) |
| Fairness | `fairness_parity` (C1), `fairness_impact` (C2), `fairness_opportunity` (C3), `fairness_odds` (C4), `fairness_family` (C5), `fairness_differential` (C10), `fairness_prevalence` (C14), `fairness_residual` (C15, regression), `fairness_simultaneous` (C18), `fairness_adequacy` (C19), `fairness_calibration` (C27), `fairness_concordance` and `fairness_horizon` (C28, survival), `mitigation_reranking` (C29, ranking), `fairness_proxy` (C30) |
| Privacy | `membership` (G1), `quantile_membership` (G6), `reconstruction` (G12, linear models), `closest` (G19), `pii` (G20), `anonymity` and `diversity` (G21), `subgroup_membership` (G22); G19 and G21 need a released table and read `unassessable` without one |
| Explainability | `shapley` (H0), `additivity` (H1), `scrambling` (H7), `agreement` (H15), `accumulated` (H19), `heterogeneity` (H20), `surrogate` (H21), `validity` (H23, binary), `shortcut` (H26, binary) |
| Data | `quality_schema` (K1), `quality_labels` (K2, classification), `leakage_contamination` (K5), `leakage_target` (K6), `leakage_preprocessing` (K7), `splits` (K8) |
| Reproducibility | `determinism` (M1), `footprint` and `latency` (M3) |

The leakage and data-quality tests K1, K2 and K5-K7 check nothing again:
each reads the stored result of the run's existing leakage screen or
label-noise check from the dataset profile (see
[`LEAKAGE.md`](LEAKAGE.md#the-holistic-leakage-tests)). K5, K6 and K7
fail on a certified suspect of their screen mechanisms and read
`unassessable` on an uncertified suspect, an untested column or a missed
planted leak. K2 fails when the label-noise check flags the labels and
reads `skipped` when that check was skipped for its budget. K1 reads
`unassessable`: the pipeline runs no `data.store.quality.Gate` and a
project declares no column constraints, so there is no stored schema and
constraint result. The profile's quality notes, the run's refusals of
unusable data and the admission checks are not those rules, so K1 does
not read them.

K2 cannot tell a mislabelled row from an outcome that is random given the
features: it flags labels the features contradict. The golden project's
labels are drawn as `1[a + e > 0]` with `e` as large as `a`, the
construction the planted tests call label noise: 52 of its 200 labels
(0.26) disagree with the rule `1[a > 0]`. K2 flags 31 of its 160
development rows (0.194, interval [0.136, 0.264]) and fails, and the
coverage gate blocks its release. That fail is correct, not a false
alarm, and is left as it is. Confident learning reads this kind of noise
low: over 20 seeded draws of 160 such rows the flagged share averaged
0.18 against the 0.25 drawn. The 0.05 bar does not decide the fail
either: 31 of 160 against 0.05 has a one-sided binomial p of 9e-11.

## The coverage matrix (N1)

The matrix has one cell per catalogue id of every registered test, with
its axis, status, reason, whether the task requires it, and any opt-out.
A test that left no verdict is listed as `skipped: missing`, never
dropped. A declared opt-out is recorded beside the cell, not in place of
its measured outcome.

The required cells are the cheap default tests that cover the run's task.
Mid-cost defaults (the budgeted evasion `evasion_excess` and
`evasion_tree`, `heterogeneity`, `validity`, `splits`, `determinism`) may
come back truncated or skipped by design and are not required.

The matrix refuses a claim of release readiness while any required cell
is neither a pass nor opted out. It also answers, per axis, whether a
claim about that axis is supported. The claim rests on the axis's
required cells and its measured ones (`pass`, `fail`, `truncated`); an
opt-in test not declared, a package test run in CI and a test whose
method does not cover the task leave it alone. It is supported when it
rests on at least one cell and each such cell passed. An opt-out exempts a
cell from blocking release, not from the claim: a waived failure or a
required cell declared out refuses it, and an unassessable fairness cell
refuses the fairness claim even where it does not block release.

Cells are listed failures first, in the order `fail`, `truncated`,
`skipped`, `unassessable`, `optout`, `pass` (`holistic.verdict.ORDER`), in
the stored matrix and the model card. The run report (`report.html`)
sorts by `fail`, `unassessable`, `skipped`, `truncated`, `optout`, `pass`
(`scmle.artifacts.coverage.ORDER`), so its non-pass cells may appear in a
different order from the card's.

## Multiplicity

Dozens of tests at size 0.05 raise false alarms by chance. Tests that
share a `family` (the fairness gaps, the slices, the per-feature drift,
the membership attacks) are corrected together: Holm where any false alarm
matters, Benjamini-Hochberg where discovery is the goal. When the members
of one family declare different corrections, the strictest is used (Holm
over Benjamini-Hochberg over none), and every declared one is recorded.
A measured member without a p-value is counted with p = 1, which keeps
the correction valid. The review also states the expected number of false
alarms across the whole report before any correction: `alpha` times the
number of measured verdicts. The corrections never change a verdict's
status; the release gates read intervals against practical bars, not
p-values alone.

## The default release gates

Whenever `problem.criteria` is declared, the release stage rules these
gates on the run's coverage matrix beside the criteria. A run with
criteria but no holistic assessment in its evaluation record is blocked.
Each failed gate becomes a release finding of kind `gate` naming the gate,
the failing cell, its observed interval and the variables with their
values. The rulings, the opt-outs and the claims each axis supports are
written under `assurance` in `release_evaluation.json`.

A gate with no measured verdict to read is unassessable and warns; it
blocks only when it is strict. The card gate is strict; the fairness gate
is not, so an under-powered fairness result refuses a fairness claim but
not the release (`releasing.REQUIRED` is False). A gate whose condition
does not hold is exempt and recorded with the reason: performance without
a `floor`, calibration when probabilities are not served, the DP gate
when no epsilon is claimed, the explanation gate when no explanation is
published.

| Gate | Ids | Fails release when | Variables |
| --- | --- | --- | --- |
| `coverage` | N1 | A required cell is `fail`, or `skipped` without an opt-out. A truncated cell is reported, not blocked. | none (exact) |
| `performance` | A1 | The held-out metric's interval lies wholly on the wrong side of `floor` (upper bound below it for a maximised metric, lower bound above it for a loss). | `floor` |
| `baseline` | A2 | The lower bound of the improvement over the simple baseline does not exceed `margin`. | `margin` |
| `leakage` | K5, K6, K7 | The existing leakage refusals, read as decided inside each test. Section 3.2 also names K1; it is left out (below). | none |
| `calibration` | J1 | The consistency p-value is below `alpha` and the ECE interval's lower bound exceeds `ece`. Only when probabilities are served. | `ece`, `alpha` |
| `intervals` | J9, J10 | Marginal coverage's interval lies below `cover`, or a declared group's coverage lies below 1 - `alpha` - `slack`. | `cover`, `alpha`, `slack` |
| `corruption` | I6 | The worst declared corruption at severity 1 drops the metric by more than `fragile`, or any cell is mis-predicted silently (non-finite output without a refusal). | `fragile` |
| `fairness` | C1, C2, C3, C4, C10, C19 | The lower bound of \|SPD\| (C1) or of the equalized odds difference (C4) exceeds `parity`; that of the equal opportunity difference (C3) exceeds `opportunity`; the disparate impact interval lies below `impact` or above 1 / `impact` (C2); differential fairness exceeds log(1 / `impact`) (C10); or the power rule (C19) fails. | `fairness.parity`, `fairness.opportunity`, `fairness.impact` |
| `privacy` | G1, G6 | The loss attack's AUC lower bound exceeds `leak` (G1), or the TPR lower bound at 1% FPR of either attack exceeds 10 times the achieved FPR (G1, G6). | `leak` |
| `identifiers` | G20 | The worst unit's personal-data hit rate has a lower bound above `pii`. | `pii` |
| `differential` | G13, G14 | An audited epsilon lower bound exceeds the claimed epsilon. Only when DP is advertised. | `beta` |
| `explanations` | H1, H7 | The largest additivity residual exceeds 1e-6 (H1), or the randomization check fails (H7). Only when explanations are published. | none |
| `card` | N2 | Any number the card states differs from its verdict, or a required card section is missing. Strict. | none (exact) |

Deviation from section 3.2: the research lists K1 and K5-K7 for the
leakage gate. K1 is left out because nothing the pipeline runs can decide
it (above), so it reads `unassessable` on every run, and kept in the gate
it would hold the gate `unassessable` whatever K5-K7 decide. K1 is still
a cell of the matrix and a statement of the card. It can rejoin the gate
when the pipeline runs a quality gate on declared column constraints and
passes its report to the assessment.

### Gate variables

Set under `assurance.gates` (and the three fairness bars under
`fairness`). Every value is a variable; the default and its derivation:

| Variable | Default | Derivation |
| --- | --- | --- |
| `floor` | none | Declared by you; with none the performance gate is exempt. The interval level is 1 - `alpha`. |
| `margin` | 0.0 | Any improvement the interval shows counts. |
| `alpha` | 0.05 | The per-test size of the test catalogue; every interval is at level 0.95. It also sets J1's p-value bar, the J10 gate's group floor 1 - `alpha` - `slack`, and the size of the multiplicity review. J10 builds its group regions at nominal coverage 1 - `alpha` and fails below the same floor, so the test and the gate agree; J9 requests fixed 95 percent regions held to `cover`. |
| `ece` | 0.02 | The practical floor above the ECE estimator's bias at 1000 or more rows. |
| `cover` | 0.93 | The conformal coverage floor of claim C3, reused. |
| `slack` | 0.05 | A declared group may fall 5 points below nominal coverage. |
| `fragile` | 0.10 | The existing corruption-robustness tolerance. |
| `leak` | 0.60 | An AUC of 0.6 is a membership advantage of about 0.2 under equal-variance Gaussian scores, where Yeom's bound says the generalization gap is non-trivial. Weak as a derivation; the planted-defect study is to set it. |
| `pii` | 0.005465 | The midpoint between the measured clean false-hit bound 0.00093 and the planted row rate 0.01 of the personal-data study. See the note below. |
| `beta` | 0.05 | One minus the confidence of the audited epsilon lower bound. |
| `fairness.parity` | 0.10 | The conventional parity tolerance, kept as a variable. |
| `fairness.opportunity` | 0.10 | As `parity`, applied to the true positive rate. |
| `fairness.impact` | 0.80 | The EEOC four-fifths rule. |

Fixed inside the gates (not configuration keys): the membership operating
point `fpr` = 0.01 (resolved by 300 non-members) and its multiple 10 (an
attack that finds members ten times as often as it accuses non-members
leaks beyond chance), and the additivity tolerance 1e-6 for TreeSHAP.

`pii`: the configuration default is 0.005465, the same as the gate's own
default (`holistic.probe.NOISE`, the midpoint between the clean false-hit
bound 0.00093 that a unit test measures, `holistic.probe.CLEAN`, and the
planted rate 0.01), because a
ceiling at the planted rate itself can never flag a unit whose rate is
exactly that rate: its lower bound lies below its rate. The PII test
holds its own verdict to 0.005465 as well, so the gate and the test agree
unless a project declares another value.

Each test a gate judges reads the same value as the gate. The holistic
lineup builds every probe from the `assurance.gates` section
(`diagnostics.Diagnostic.variables`): A1 reads `floor`, A2 `margin`, J1
`ece` and `alpha`, J9 `cover`, J10 `alpha` and `slack`, I6 `fragile`, G1 and G6
`leak`, G20 `pii`, and G13 and G14 `beta`. The fairness tests read the
`fairness` section, and the summary passes the same three fairness bars to
the gates as the release does. A declared value is therefore the bar the
verdict, the card and the gate all state.

The release facts come from the run, not the configuration:
probabilities are `served` when a classification model has
`predict_proba`, explanations are `published` with every release (the
packaging stage writes `explanations/` on each run), and no epsilon is
`claimed`, since no SCMLE learner trains with differential privacy. The
summary stage sets them once and records them with the assessment; the
release reads them back from it, so the card's assessment and the release
verdict rule on the same facts.

### Opting out of a gate

`assurance.optout` maps a gate name to your reason. The gate is still
examined, and its measured outcome is recorded beside the opt-out in the
release record, the coverage matrix (every cell of the gate's ids carries
`gate <name>: <reason>`) and the model card. An opted-out gate never
blocks. An unknown gate name or a blank reason is refused.

The Python entry point also takes per-test opt-outs
(`Assessment.conduct(optouts={catalogue id: reason})`): those tests do not
run and read `optout` with `declared: <reason>`. The configuration has no
key for them.

## Opt-in groups

Each group runs only when `assurance.extended` gives it a budget in
seconds (`--extended GROUP=SECONDS`). A test of an undeclared group reads
`skipped` with `opt-in: assurance.extended.<group> is not declared`.

| Group | Tests (catalogue ids) |
| --- | --- |
| `evasion` | D0 conformance, D2 clique, D3 HopSkipJump, D4 Boundary, D5 ZOO, D6 Sign-OPT, D7 LowProFool, D9 FGSM, D10 PGD, D11 Carlini-Wagner, D12 AutoAttack, D13 DeepFool, D14 CLEVER, D15 gradient masking, D16 transfer, D18 randomized smoothing |
| `poisoning` | E1 label flips, E2 backdoor, E3 clean-label trigger, E4 activation clustering, E5 spectral signatures, E6 leave-one-source-out, E7 rare triggers, F1 extraction fidelity, F2 output defences |
| `privacy` | G2 difficulty calibration, G3 ART black-box attack, G4 LiRA, G5 RMIA, G7 label-only, G8 canaries, G10 attribute inference, G13 multi-run DP audit, G14 one-run DP audit, G15 memorization |
| `fairness` | C6, C7, C8, C9, C11, C12, C13, C16, C17, C20-C26 and the mitigations CM2-CM13 (CM3, CM4 and CM6 are refused with their reasons; C23 needs a declared graph) |
| `explanations` | H4 deletion, H5 ROAR, H8 label randomization, H10 LIME neighbours, H11 LIME convergence, H12 scaffolding, H13 background, H16 interventional against observational, H18 conditional importance, H22 anchors, H24 counterfactual retraining, H27 Rashomon, H28 LIME fidelity by group |
| `shift` | I3 concept shift (needs target labels), I4 natural-shift benchmarks (skipped: deferred to the baseline-last phase), I5 domain-held-out gap, I7 decayed shortcut, I10 label-free accuracy, I12 seed spread under stress, J3 kernel calibration, J5 calibration under noise |
| `labels` | K3 test-label errors re-ranking the candidates, K4 hidden subclass, L3 embedding region wrong beyond its confidence |
| `comparison` | A4 one-step tuning, M2 seed variance, M5 benchmark placement (skipped: deferred to the baseline-last phase) |

## Limits

- C23 needs a causal graph (`fairness.graph`); without one it reads
  unassessable with that reason.
- K1 has no stored result to read and is outside the leakage gate
  (above); A6, H2, H3 and H29 have no registered test.
- I4 and M5 are benchmark timings: they read `skipped`, deferred to the
  baseline-last phase, and never pass in a project.
- K3's power on its planted design (test labels pulled toward a memorising
  model) is low: 7 of 20 seeds fell below `tau` = 0.7, against 1 of 20 on
  the clean twin; a pass is weak evidence that the ranking is stable.
- The tests run under cooperative deadlines in the framework process; a
  test that ignores its deadline can overrun the stage, which the stage
  watch notes.
