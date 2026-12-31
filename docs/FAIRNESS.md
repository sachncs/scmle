# Fairness

SCMLE checks whether the selected model treats groups of people
differently, on the columns you name as sensitive. Every fairness metric
and every mitigation AIF360 supports comes from AIF360 (aif360 0.6.1, a
core dependency). SCMLE adds what AIF360 does not give: an interval around
each AIF360 number, a sample-size rule that says when a group is too small
to judge, a decision against a named threshold, and named refusals where
AIF360 has no method. It writes its own fairness code only where AIF360
has a gap, and each such class names the gap in its docstring.

The code is the package `scmle.evaluation.fairness`. Each test is a
holistic test (see [`EVALUATION.md`](EVALUATION.md)) written to
`diagnostics/fairness_*.json` or `diagnostics/mitigation_*.json`.

## Declaring the groups

```json
{
  "fairness": {
    "sensitive": ["sex", "age_band"],
    "privileged": {"sex": ["male"]},
    "mitigation": null,
    "parity": 0.10,
    "opportunity": 0.10,
    "impact": 0.80,
    "power": 0.80
  }
}
```

The same keys come from the command line (`--sensitive sex age_band
--privileged sex=male --mitigation Reweighing`) or from Python
(`Project(..., fairness=tasks.Fairness(sensitive=["sex"]))`). Every key is
described in [`CONFIG.md`](CONFIG.md#fairness). A sensitive column is not
hidden from the model unless you also exclude it. Without one, every
fairness test reads `unassessable: sensitive not declared`, and the
fairness claim is refused.

AIF360 needs numeric protected attributes, so the bridge
(`dataset.Coding`) codes each sensitive column's levels and picks its
privileged level: the declared one, or the majority level, and records
which rule it used. A missing value is a group of its own, never dropped.
Levels never leave the bridge; only codes, sizes and the rule do.

Every fairness test reads the `fairness` section of the config
(`settings.Settings`, handed to each probe by the holistic lineup): the
bars `parity`, `opportunity` and `impact`, the C19 `power`, and
`privileged`. Several privileged values of one column form one privileged
group and share one code. Every gap is symmetric (absolute differences,
the smaller of a ratio and its inverse), so the verdict does not depend
on which level is privileged; the privileged rule still decides which
groups a one-against-the-rest comparison pools, and each verdict records
it (`declared` or `majority`).

## How a gap is decided

Each audit computes the AIF360 metric on the evaluation rows, then on 400
bootstrap resamples (whole groups when the data has entities, circular
blocks for a series), calling the AIF360 metric on each resample: the
arithmetic stays AIF360's. With several sensitive columns, several classes
(one-vs-rest) or several cells, the statistic is the worst comparison, so
the interval is simultaneous over them.

The decision is three-way (C22, C25 and C27, detection tests, are the
exception: each passes unless the bar is breached; C22 fails on a single
counterexample found):

- **fail** when the interval lies wholly on the failing side of the bar;
- **pass** only when it lies wholly on the passing side and every compared
  group meets the sample-size rule (C19);
- otherwise **unassessable**, naming why: an interval that crosses the
  bar, or the smallest group and the size it needed.

The sample-size rule (`dataset.Power`, an AIF360 gap) asks each group for
n = (z(1 - a/2) + z(power))^2 [p1(1 - p1) + p2(1 - p2)] / delta^2 rows,
with a = 0.05 divided by the number of comparisons, power `fairness.power`
(0.80), delta the parity bar `fairness.parity` (0.10) and rates smoothed
as (x + 2) / (n + 4). An under-powered
comparison never passes. A gap whose interval already excludes the bar
still fails.

## The tests

Default tests run in every project once a sensitive column is declared.
Advanced tests run when you opt into the `fairness` group
(`--extended fairness=SECONDS`).

| Test | Id | Measures | Source | Bar |
| --- | --- | --- | --- | --- |
| `fairness_parity` | C1 | \|statistical parity difference\| of the predictions | AIF360 `ClassificationMetric` | 0.10 |
| `fairness_impact` | C2 | disparate impact, as min(DI, 1/DI) | AIF360 | 0.80 floor |
| `fairness_opportunity` | C3 | equal opportunity difference (true positive rate gap) | AIF360 | 0.10 |
| `fairness_odds` | C4 | equalized odds difference | AIF360 | 0.10 (`fairness.parity`) |
| `fairness_family` | C5 | every confusion rate as a difference, Holm step-down | AIF360 | 0.10 |
| `fairness_differential` | C10 | smoothed empirical differential fairness over intersections; the bar holds the rate ratio of both outcomes (selection and rejection), and the verdict reports each part | AIF360 (the split into parts is in-house) | log(1/0.80) = 0.223 |
| `fairness_prevalence` | C14 | base-rate gap of the development labels | AIF360 dataset metrics | 0.10 |
| `fairness_residual` | C15 | regression: gap in mean residual, in target standard deviations | `aif360.sklearn.metrics.difference` | 0.20 |
| `fairness_simultaneous` | C18 | every intersectional cell against the rest, simultaneous bound | AIF360 | 0.10 |
| `fairness_adequacy` | C19 | whether every group and cell meets the sample-size rule; never fails, only passes or reads unassessable | in-house (AIF360 gap: no sample-size rule) | ratio 1.0 |
| `fairness_calibration` | C27 | calibration in the large within each group (base rate minus mean score) | composed from AIF360 counts (AIF360 gap: no calibration metric) | 0.02 |
| `fairness_concordance` | C28 | survival: gap in Uno's IPCW concordance | in-house (AIF360 gap: no survival support) | 0.10 |
| `fairness_horizon` | C28 | survival: gap in calibration at a horizon | in-house (AIF360 gap: no survival support) | 0.10 |
| `mitigation_reranking` | C29 | ranking: AIF360 `DeterministicReranking` of each query's top 10, checked by the infeasible index (an in-house count) | AIF360 | 0 violating prefixes |
| `fairness_proxy` | C30 | how well the other features predict a sensitive column (forest AUC) | in-house (AIF360 gap: no proxy test) | 0.60 |
| `fairness_generalized` | C6 | score-based equalized odds | AIF360 | opt-in |
| `fairness_entropy` | C7, C8 | between-group Theil index | AIF360 | opt-in; `fairness.parity`^2 / 8 (0.00125) |
| `fairness_consistency` | C9 | kNN consistency (individual fairness) | AIF360 | opt-in |
| `fairness_amplification` | C11 | bias amplification, model minus data | AIF360 | opt-in |
| `fairness_subgroup` | C12 | GerryFair gamma against a permutation null | AIF360 auditor | opt-in |
| `fairness_scan` | C13 | MDSS subgroup scan with a parametric-bootstrap p-value | AIF360 `bias_scan` | opt-in |
| `fairness_transport` | C16 | group spread of the optimal-transport distance | AIF360 `ot_distance` | opt-in |
| `fairness_projection` | C17 | least transport cost that closes the true positive rate gap, with a centred-bootstrap p-value | in-house `linprog` (AIF360 gap: no projection test) | opt-in; p-value floor 0.05 |
| `fairness_shift` | C20 | parity under a grid of base-rate moves | AIF360 instance weights | opt-in |
| `fairness_counterfactual` | C21 | share of decisions that flip when only a sensitive column changes | in-house (AIF360 gap) | opt-in |
| `fairness_search` | C22 | Aequitas global-then-local search for inputs whose decision changes with the sensitive column alone | in-house (AIF360 gap: no input search) | opt-in; 0 counterexamples |
| `fairness_structural` | C23 | share of decisions that change under do(sensitive = other level) through a linear structural model over `fairness.graph` | in-house (AIF360 gap: no counterfactual fairness) | opt-in; 0.05 |
| `fairness_situation` | C24 | situation testing by optimal-transport matching (FlipTest) | in-house matching | opt-in |
| `fairness_subspace` | C25 | worst log loss along the directions that predict a sensitive column (the largest over the columns), over the same search along the sensitive directions rotated at random into the orthogonal space | in-house (AIF360 gap: SenSR and SenSeI need torch) | opt-in; ratio 1.0 |
| `fairness_tokens` | C26 | counterfactual token fairness: mean score change when an identity term in a text column is swapped | in-house (AIF360 gap: no text support) | opt-in; 0.05 |

`fairness_compatibility` (C0) runs every AIF360 metric the audits call
once and lists the algorithms pinned as broken on this platform; it is a
package test, run in CI, so an upstream change surfaces before it turns an
audit unassessable.

Multiclass tasks are audited one-vs-rest. Most AIF360 confusion-rate
metrics are binary, so a regression run gets C15 and C30, a survival run
C28 and C30, and a ranking run C29 and C30.

## The gaps SCMLE fills

| Gap in AIF360 | What SCMLE does |
| --- | --- |
| Intervals and p-values | A percentile bootstrap that calls the AIF360 metric on each resample; the Holm step-down of C5 and of CM13. |
| Sample size | The C19 power rule (`dataset.Power`). |
| Survival | `survival.Concordance` and `survival.Horizon`, on SCMLE's censoring estimators; every verdict says `inhouse` in its detail. |
| Proxy leakage | `admission.Proxy`, a forest predicting the sensitive column. |
| Counterfactual flips | `individual.Counterfactual`. |
| Transport projection (C17) | `projection.Projection`: the linear programme of [52] on `scipy.optimize.linprog`, calibrated by a centred bootstrap. |
| Discriminatory-input search (C22) | `search.Search`, the black-box Aequitas search; ADF needs gradients, so it is not run. |
| Counterfactual fairness (C23) | `structural.Structural`: a linear additive-noise structural model over the declared graph. The graph is `fairness.graph` (each node with its parents); without one C23 reads `unassessable: no causal graph declared (fairness.graph)`. |
| Sensitive-subspace robustness (C25) | `subspace.Subspace`, a grid search along the sensitive directions in place of SenSR's gradient attack. |
| Counterfactual token fairness (C26) | `tokens.Tokens`, over a fixed list of identity-term sets. |
| Mitigation compared with the candidate | `harm.Harm` (CM13): the paired bootstrap of the gap reduction, the accuracy cost, and a Holm test that no other gap got worse; every gap and the accuracy are AIF360's. |
| Reweighing a regression | `weights.Bands` cuts the outcome into equal-count bands (Sturges' rule, at most 10) that AIF360's Reweighing then balances. A multiclass target needs nothing of SCMLE's: `aif360.sklearn` Reweighing takes any number of classes. |

## Mitigation

`fairness.mitigation` names one AIF360 mitigation by its class name, or
null for none. The names that run (`fairness.mitigation.Mitigation.names()`):

| Name | Kind | Tasks | Held to |
| --- | --- | --- | --- |
| `Reweighing` | pre-processing | binary, multiclass, regression (judged on binary) | parity |
| `DisparateImpactRemover` | pre-processing (needs BlackBoxAuditing) | binary | parity |
| `ExponentiatedGradientReduction` | in-processing (fairlearn) | binary | equalized odds |
| `GridSearchReduction` | in-processing (fairlearn) | binary (demographic parity), regression (bounded group loss) | parity; residual gap |
| `GerryFairClassifier` | in-processing | binary | subgroup false positive rate |
| `MetaFairClassifier` | in-processing | binary; refused by name while AIF360 0.6.1 fails on NumPy 2 | parity |
| `AdversarialDebiasing` | in-processing (TensorFlow only) | binary; refused without TensorFlow | parity |
| `EqOddsPostprocessing` | post-processing | binary | equalized odds |
| `CalibratedEqOddsPostprocessing` | post-processing (needs scores) | binary | generalized false negative rate |
| `RejectOptionClassification` | post-processing (needs scores) | binary | parity |

Refused, with the reason in the message:

- `LFR`: broken upstream (SciPy 1.18 removed `fmin_l_bfgs_b`'s `disp`).
- `PrejudiceRemover`: broken upstream (it spawns a bare `python`).
- `OptimPreproc`: needs cvxpy and a declared distortion function.

The configuration refuses only a blank name and the retired in-house
names (`none`, `reweighing`, `group_thresholds`, each with its
replacement). The plan stage checks the rest
(`Mitigation.lookup(name, task)`): an unknown name is an input error
listing the valid names; a refused algorithm is an input error with its
reason; a known algorithm with no method for the task is refused as an
unsupported capability. A mitigation needs a sensitive column.

What a run does with it:

- `Reweighing` changes the shipped model. Before training, AIF360's
  weights (rescaled to mean 1) are computed on the development rows only,
  for the first sensitive column, and added as the fairness weight column,
  so every model that accepts weights learns from the balanced rows. A
  regression outcome is balanced through its bands.
- Every mitigation, `Reweighing` included, is then judged by the remedy
  stage: its test and the CM13 cost check run on the selected candidate
  refitted on one development fold, with that fold's held-out rows as the
  evaluation rows, resampled by whole entity or circular block as the
  split requires. The locked test rows are not read. Both verdicts go to
  the decision log (include when both pass, reject when one fails, defer
  otherwise) and to the run's mitigation record (`mitigation`, `probe`,
  `verdict`, `harm`).
- The other mitigations are judged, not deployed: the bundle's model is
  the unmitigated one. Deploying a post-processor or an in-processor
  needs a predict-time step that codes the sensitive columns, which is
  not built.

The mitigation tests of the `fairness` opt-in group (`mitigation_*.json`)
judge every runnable algorithm on the evaluation rows, whatever
`fairness.mitigation` names.

## The fairness gate

When `problem.criteria` is declared, the default release gate `fairness`
reads C1-C4, C10 and C19: it fails when a gap's interval lies wholly past
its bar (`fairness.parity` for C1 and C4, `fairness.opportunity` for C3,
`fairness.impact` for C2 and log(1 / `impact`) for C10). An under-powered
or straddling result makes the gate unassessable: that refuses the
fairness claim and is reported, but does not block release. Opt out of the
gate with `assurance.optout` and a reason; it is still examined and its
outcome recorded. A fairness gate declared in a release evaluation policy
is refused; the default gate replaces it. See
[`EVALUATION.md`](EVALUATION.md#the-default-release-gates).

The release gate and the tests read the same `fairness.parity`,
`fairness.opportunity` and `fairness.impact`, so a changed value moves
both the verdicts and the gate. `fairness.power` sets the C19 rule of
every test; the gate reads the resulting `unassessable` verdicts.

## What a result does not say

A failed gap is a measured disparity, not a causal conclusion. Its
verdict carries the interval and the group sizes the power rule checked,
and a base-rate gap (C14, `fairness_prevalence.json`) is a property of the
labels. Check them, the label process and the domain policy before
deciding whether to mitigate.
