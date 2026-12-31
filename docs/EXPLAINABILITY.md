# Explainability

SCMLE explains which features the selected model relies on, and then
tests whether those explanations deserve trust: do the attributions add
up, do they depend on the model at all, do two methods agree, do they
point at what the model uses, and do they stay put when nothing that
matters changes. The cheap checks run in every project; the costly ones
run when you opt into the `explanations` group with a time budget. Each
test is a holistic test (see [`EVALUATION.md`](EVALUATION.md)) written to
`diagnostics/<name>.json`. The code is `scmle.explainability`.

An attribution is associational: it says what the model reads, not what
causes the outcome.

## The explainers

| Explainer | Source | Use |
| --- | --- | --- |
| SHAP | shap (a core dependency) | `shapley.Tree` (shap's `TreeExplainer`, exact) for tree models; `shapley.Permutation` (shap's `PermutationExplainer` over an independent masker, 10 antithetic permutations per row) for any other model. Each attribution declares its mode (interventional, "true to the model", or observational, "true to the data") and the link space it adds up in. |
| Permutation importance | in-house report | The held-out metric drop when a column is shuffled (`diagnostics/permutation_importance.json`), unchanged. |
| LIME | in-house (`surrogate.Lime`) | Gaussian perturbations around a row, an exponential kernel of width 0.75 times the square root of the column count on the standardised distance, and a weighted ridge fit (penalty 1); the coefficients are the local attribution and the weighted R squared its local fidelity. The `lime` package has no wheel on the supported Python. |
| Anchors | in-house (`anchors.Anchors`) | A greedy beam of width one adds the quartile predicate of the explained row that most raises the share of development rows whose prediction matches. alibi and anchor-exp cannot be installed on the supported Python. |
| ALE | in-house (`ale.Accumulated`) | Accumulated local effects on 10 quantile bins per numeric column, beside partial dependence. alibi cannot be installed with numpy 2. |
| Counterfactuals | existing `counterfactual.Recourse` | The recourse search, checked by H23 and H24. |

`diagnostics/attribution.json` puts the top-10 features by SHAP (mean
\|phi\| with its bootstrap interval) beside the top-10 by permutation
importance (mean drop with its standard deviation). A ranking whose source
did not run is empty and says why.

## Tests in every project

| Test | Id | What it checks | Fails when |
| --- | --- | --- | --- |
| `shapley` | H0 | The global mean \|phi\| of each feature, with a bootstrap interval for the top 10. A measurement: H1 and H7 decide whether to trust it. | a reported feature has no interval |
| `additivity` | H1 | \|f(x) - (phi0 + sum phi)\| per row, with f(x) from the estimator's own API in the declared link, never from the explainer. | the largest residual exceeds 1e-6 (TreeSHAP residuals on planted models were 2e-8; a stale base value or a probability-versus-log-odds mismatch is 0.01 or more) |
| `scrambling` | H7 | Model randomization (Adebayo et al.): 6 randomized twins (shuffled leaf values for trees, else a refit on permuted labels); explanations of the original must be less like the twins' than the twins' are like each other. | the median Spearman similarity of the original to its twins reaches the 0.95 quantile of the twin-to-twin similarities |
| `agreement` | H15 | The SHAP ranking against held-out permutation importance. | their Spearman correlation is below 0.5 (under a quarter of shared rank variance) |
| `value` | A3, H17 | Permutation importance against 5 shadow (permuted) columns, after one refit; a feature has value when it beats the strongest shadow (Holm across features). | no feature has value |
| `accumulated` | H19 | ALE beside partial dependence, and the share of partial-dependence rows off the data's support. | a column is more than 20% off support and its ALE and partial dependence differ by more than 0.2 output standard deviations |
| `heterogeneity` | H20 | Friedman's H over the pairs of the 4 most important columns. | an H squared's lower bound exceeds 0.10 (main-effect plots stop describing the pair) |
| `surrogate` | H21 | A depth-3 regression tree fitted to the model's output on half the evaluation rows, scored on the other half. | the held-out R squared is below 0.80 |
| `validity` | H23 | Every counterfactual is re-scored by the model after a save-and-load round trip and checked for changes to immutable (sensitive) columns. Binary only. | any counterfactual fails either check |
| `shortcut` | H26 | A column that takes more than half the SHAP attribution and alone separates the classes is a leakage or shortcut suspect. Binary only. | the dominant column's single-feature AUC lower bound exceeds 0.95 |

`heterogeneity` and `validity` are mid-cost: they may read truncated or
skipped and are not required cells. `shift` (H9, input invariance under a
constant shift) is a package test run in CI.

## Opt-in tests (`assurance.extended.explanations`)

| Test | Id | What it checks |
| --- | --- | --- |
| `deletion` | H4 | Deletion and insertion curves in the explainer's order against random orders (one-sided Wilcoxon over rows), with the off-manifold share of the filled rows. |
| `removal` | H5 | Remove and retrain (ROAR): the top-ranked features replaced by their development mean and the model refitted, against removing random features. |
| `sensitivity` | H6 | Infidelity and max-sensitivity together: the occlusion attribution summed over random removed subsets must track the score changes (one minus their squared correlation) better than 95 of 99 random explainers of the same norm, and the mean relative change of a row's attribution inside a 0.1 SD ball must stay at or under 1.0 (bootstrap lower bound). |
| `randomization` | H8 | Whether, retrained on permuted labels, the model's attributions stop resembling the trained model's. |
| `neighbours` | H10 | Whether close in-distribution rows get the same top features from LIME. |
| `convergence` | H11 | Whether LIME, rerun with other seeds, keeps each row's top feature. |
| `scaffold` | H12 | A sensitive column visible to occlusion on real rows but hidden from LIME's off-manifold perturbations (scaffolding). |
| `background` | H13 | The sensitive column's attribution with the background used, against random backgrounds of the same size. |
| `manipulation` | H14 | Finite-difference gradient explanations (no autograd: torch never enters the process) at a row and at 30 nudges inside a 0.1 SD ball that move the score by less than 0.01; a nudge that keeps fewer than half the top features (at most 3, at most half the columns) is a success. Fails when the success rate's Clopper-Pearson lower bound exceeds 0.5; a model whose score is flat around most rows (trees) reads unassessable. |
| `divergence` | H16 | Interventional against observational Shapley values. |
| `conditional` | H18 | Marginal against conditional permutation importance (Watson-Wright paired test). |
| `anchors` | H22 | Anchor precision on fresh evaluation rows. |
| `retraining` | H24 | Counterfactuals re-scored by refits on bootstrap resamples. |
| `recourse_manipulation` | H25 | The greedy recourse cost from each rejected row against the cheapest from 3 starts nudged inside a 0.1 SD ball, as a log ratio; a permutation test (999) of the spread of group mean log ratios over the first sensitive column fails at p < 0.05 (Slack et al.'s manipulable recourse). Binary only. |
| `rashomon` | H27 | Whether equally good refits agree on the top features; the swapped features are reported as interchangeable. |
| `faithfulness` | H28 | The gap in LIME's local fidelity between protected groups. |

## The explanation gate

When `problem.criteria` is declared and the run publishes explanations
(it writes explanation evidence under `explanations/`), the default
release gate `explanations` fails on an additivity residual above 1e-6
(H1) or a failed randomization check (H7). Opt out with
`assurance.optout` and a reason; the outcome is still recorded. See
[`EVALUATION.md`](EVALUATION.md#the-default-release-gates).
