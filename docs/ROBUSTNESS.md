# Robustness: attacks, corruption and shift

SCMLE tests whether the selected model's decisions hold when its inputs
are attacked, degraded or drawn from a moved population. A budgeted
version runs in every project; the heavy attacks run when you opt into
their group with a time budget. Each test is a holistic test (see
[`EVALUATION.md`](EVALUATION.md)) written to `diagnostics/<name>.json`.

The attacks use ART (adversarial-robustness-toolbox 1.20, a core
dependency) without torch or TensorFlow: ART loads only through
`scmle.evaluation.holistic.library.Library`, which keeps it on its numpy
paths. The code is `scmle.evaluation.adversarial` (evasion, poisoning,
extraction) and `scmle.evaluation.stress` (corruption, drift, novelty).

## What an attack changes

ART attacks a decision. For classification it is the predicted class; for
regression, ranking, survival, ordinal and forecasting models it is the
thresholded decision "prediction above the median evaluation prediction"
(`decisions.Thresholded`). That measures decision robustness, not ranking
or survival robustness itself, and every verdict names the decision in its
detail.

Attacks move rows in a scaled space: each numeric feature centred on its
development mean and divided by its development standard deviation, so
the default budget `epsilon` = 0.1 (L-infinity) is a tenth of a standard
deviation in every feature. Categorical, free-text and identifier columns
are never moved. Every adversarial row passes the feasibility filter (D8,
`constraints.Constraints`): immutable columns (sensitive attributes, codes,
constant columns, declared ones), observed ranges, integrality and one-hot
groups. A success counts only for a feasible row that changes the decision
within `epsilon`; the raw success count and the rows the filter excluded
are reported first.

The ART bridge (`estimator.Bridge`) is chosen by capability: a
scikit-learn logistic regression on numeric columns gets gradients, a
single decision tree gets the tree attack, scikit-learn forests and
boosters, XGBoost and LightGBM get ART's tree wrappers, and anything else
is a black box. No bridge wraps a neural network yet, so the attacks that
need one refuse with that reason.

## Evasion in every project

| Test | Id | Rule |
| --- | --- | --- |
| `evasion_noise` | D17 | Each target row (correctly classified rows, or every complete row of a thresholded decision; at most 400) is moved to 20 random corners of the `epsilon` ball, projected onto the feasible set. Fails when the mean flip rate's lower bound exceeds `fragile` = 0.10. In-house, no ART. |
| `evasion_excess` | D3, D8, D17 | HopSkipJump on at most 50 target rows (`evasion.CAP`), every output through the D8 filter, beside the D17 flip rate of random noise of the same norm on the same rows. The statistic is the mean per-row excess (attack success minus random flip rate) with a paired bootstrap interval; fails when its lower bound exceeds `excess` = 0.10. |
| `evasion_tree` | D1 | ART's decision-tree attack on at most 50 rows; any model but one scikit-learn decision tree reads unassessable. |

Why an excess, not a raw success rate: a near-linear model in many
dimensions resists random noise yet yields to the worst-case direction of
the same norm, and any smooth classifier has some excess (the attack
searches, the noise does not), so a bar at zero would fail every model
with rows near its boundary. The bar 0.10 is the corruption tolerance
`fragile`: a worst-case move inside measurement noise that changes more
than one correct decision in ten beyond equal random noise marks an
attackable model.

`evasion_excess` and `evasion_tree` are mid-cost: they may come back
truncated or skipped by the budget and are not required cells. No
evasion test is a release gate.

## Evasion opt-in (`assurance.extended.evasion`)

The shared rule of these attacks (`evasion.Attack`): fail when the
Clopper-Pearson lower bound of the feasible success rate among at most 100
target rows exceeds `success` = 0.5 (an attack inside measurement noise
that flips more than half the correct decisions leaves no accuracy claim
standing).

| Test | Id | Attack |
| --- | --- | --- |
| `evasion_conformance` | D0 | The ART bridge must reproduce the native predictions within 1e-5. |
| `evasion_clique` | D2 | Clique verification of a tree ensemble, checked against HopSkipJump. |
| `evasion_hopskipjump` | D3 | HopSkipJump, hard-label, any estimator (20 iterations, 500 queries per gradient estimate). |
| `evasion_boundary` | D4 | The Boundary attack, a cross-check of HopSkipJump (`blackbox.Boundary`). Its starting points are drawn from the seeded generator, as HopSkipJump's are, so two runs with one seed agree; a row no seeded draw changes counts as a failed attack. |
| `evasion_zoo` | D5 | ZOO, score-based (`blackbox.Zoo`). |
| `evasion_signopt` | D6 | Sign-OPT at a query budget, multiclass (`blackbox.Budget`). |
| `evasion_lowprofool` | D7 | LowProFool, importance-weighted. Needs gradients. |
| `evasion_fgsm` | D9 | FGSM at its minimal budget. Needs gradients. |
| `evasion_pgd` | D10 | PGD, checked against FGSM. Needs gradients. |
| `evasion_carlini` | D11 | Carlini-Wagner L2. Needs gradients. |
| `evasion_autoattack` | D12 | AutoAttack. Needs a neural estimator, so it refuses. |
| `evasion_deepfool` | D13 | DeepFool, with ART's empirical robustness. Needs gradients. |
| `evasion_clever` | D14 | CLEVER scores, contradicted by HopSkipJump distances. |
| `evasion_masking` | D15 | The gradient-masking battery. |
| `evasion_transfer` | D16 | PGD on a logistic surrogate, replayed on the model. |
| `evasion_smoothing` | D18 | Randomized-smoothing certificates (in-house, on the decision, for any estimator) and their soundness. |
| `evasion_hardening` | D19 | Refits the candidate on its development rows plus ART Gaussian-augmented copies (0.1 SD, immutable columns kept) and attacks baseline and hardened model with the same HopSkipJump on the same rows (at most 50, those both decide correctly). Fails unless the paired drop in feasible success has a bootstrap lower bound above zero, then fails when the hardened model's clean accuracy is inferior by more than 0.02 (lower bound of the paired change). A failing hardening says augmentation does not buy robustness for this model; it is not evidence that the model is fragile. |

The gradient attacks run only on a scikit-learn logistic regression on
numeric columns; on any other model they read `unassessable` with the
reason.

## Poisoning and extraction opt-in (`assurance.extended.poisoning`)

These need the development rows and labels, and E1-E6 refit a clone of
the candidate, so they need a scikit-learn estimator. None is a release
gate.

| Test | Id | What it does |
| --- | --- | --- |
| `flips` | E1 | Label-flip sensitivity curve, random and boundary-targeted; the 5% targeted arm decides, failing when target recall drops by more than twice the flipped share. |
| `backdoor` | E2 | Plants a dirty-label tabular trigger and measures how often stamped rows are predicted as the target. |
| `consistent` | E3 | Label-consistent (clean-label) trigger planting. |
| `activations` | E4 | ART activation clustering, on standardised SHAP values as proxy activations. |
| `spectral` | E5 | ART spectral-signature scores on the same proxies. |
| `provenance` | E6 | Leave one declared data source out at a time (RONI). |
| `triggers` | E7 | Label purity of every rare value (13 rows or more, under 10% of the rows): for every label, an exact binomial test of its share inside the value against its base rate plus half the distance to 1, Bonferroni over the labels, then BH over the values. An ordinary predictive value (70% positive against 50%) stays in the null; a pure trigger of 13 rows or more at a balanced label is flagged, a smaller one is not tested. |
| `extraction` | F1 | A thief who knows each feature's marginal distribution queries the model and fits copycat surrogates (tree and linear, on probabilities and on labels); fails when the copy's agreement reaches 0.95 (Clopper-Pearson lower bound) within the query budget. |
| `postprocessing` | F2 | A declared output defence against a defence-aware thief: the fidelity must drop by at least 0.05 while top-1 accuracy changes by at most 0.01. |

ART's KnockoffNets and CopycatCNN need torch or TensorFlow, so the thieves
are the in-house tree and linear surrogates. Both extraction tests cover
classification only.

## Corruption

`corruption_severity` (I6) runs in every project. Each corruption type
(cells missing completely at random, at random and not at random;
Gaussian noise; numeric columns scaled up or down as by a unit change;
unseen, remapped and merged categorical levels; neighbouring numeric
columns swapped; whole columns dropped) at severities 1, 3 and 5
corrupts a copy of the evaluation rows. The model either refuses it (a
guarded refusal, recorded), returns a non-finite output without raising
(a silent mis-prediction, which fails outright), or is scored, giving the
relative drop of the primary metric from its clean score. The verdict
holds the worst drop among the declared types at severity 1 (10% missing,
0.1 SD noise, 10% unseen levels) to `fragile` = 0.10; the severe grid
points degrade every model and are reported, not gated. A type with no
column to act on is recorded as inapplicable.

This test is the default release gate `corruption`, configured by
`assurance.gates.fragile`. It replaces the earlier report diagnostic
`robustness.json`.

## Shift

| Test | Id | Rule |
| --- | --- | --- |
| `drift_domain` | I1 | Can a boosted classifier tell development rows from evaluation rows? Out-of-fold AUC with a one-sided rank-sum p-value; drift when p < 0.05. Replaces the report diagnostic `adversarial_validation.json`. |
| `drift_features` | I1 | Kolmogorov-Smirnov (numeric) and chi-square (categorical) per feature, Benjamini-Hochberg corrected; names at most 5 drifted columns (never values). |
| `shift_labels` | I2 | Label shift detected and estimated from predictions (BBSE), with cross-fitted predictions on 5 folds. |
| `novelty_outliers` | I8 | An out-of-distribution flag calibrated at fit; fails when any evaluation row is flagged at a false discovery rate of 0.10. |
| `drift_serving` | I11 | When a serving log exists: drift of the logged features, and training-serving skew (logged requests replayed through the model; any mismatch fails). |
| `shift_estimate` | I10 | Opt-in (`shift`): label-free expected accuracy against the realised one; fails when optimistic by more than 0.05. |
| `calibration_kernel` | J3 | Opt-in (`shift`): squared kernel calibration error and its p-value. |
| `calibration_shift` | J5 | Opt-in (`shift`): calibration error under growing input noise; fails when ECE rises by more than 0.02. |
| `shift_concept` | I3 | Opt-in (`shift`): the loss change from development to evaluation rows split into a covariate part (importance-weighted source loss) and a concept part; fails when the concept part's interval lies above 0. Needs the evaluation labels and refuses without them. |
| `shift_benchmarks` | I4 | Opt-in (`shift`): the natural-shift benchmarks are a benchmark timing, deferred to the baseline-last phase; the cell reads `skipped` with that reason. |
| `shift_domains` | I5 | Opt-in (`shift`): each domain (declared groups, or five periods of a series) held out in turn; fails when the worst domain's out-of-domain loss exceeds its in-domain loss at the Bonferroni level. More than five groups are merged into five domains of whole groups; in a merged domain the in-domain folds and the bootstrap keep each group whole. |
| `shift_spurious` | I7 | Opt-in (`shift`, binary): columns whose label association decays from development to evaluation rows; fails when the model loses accuracy (McNemar) once such a column is decorrelated. |
| `shift_underspecification` | I12 | Opt-in (`shift`): 20 seed refits scored clean and under 0.3 SD noise; fails when the stressed seed variance exceeds the clean one (F-test, p < 0.05). |

No shift test is a release gate.

## Budgets

The default tests share the default suite's allowance:
`assurance.budget` (0.20) of the seconds the search would otherwise have
after its first trial. Each opt-in group
spends the seconds you give it:

```json
{"assurance": {"extended": {"evasion": 120, "poisoning": 300, "shift": 30}}}
```

Within a group, cheap tests run first. An attack checks the deadline
between chunks of rows; cut short it reads `truncated` with the rows it
reached, and a test the budget never reached reads `skipped` with a
`budget:` reason. Neither is left out of the coverage matrix.
