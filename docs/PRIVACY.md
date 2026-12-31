# Privacy

SCMLE tests whether the selected model gives away who it was trained on,
what a training row holds, or personal data, and, when a run releases a
table, whether that table identifies people. The cheap tests run in every
project; the attacks that refit the model many times run when you opt into
the `privacy` group with a time budget. Each test is a holistic test (see
[`EVALUATION.md`](EVALUATION.md)) written to `diagnostics/<name>.json`.
The code is `scmle.evaluation.privacy`.

Raw rows and secrets written into artifacts are checked separately, by
`scmle.security.leaks` (see [`SECURITY.md`](SECURITY.md)).

## Membership inference

A membership attack scores each development row (a member: the model was
fitted on it) and each evaluation row (a non-member) and asks how well the
score separates them. The membership signal is the log-odds of the
true-class probability for classification and the negative absolute
residual for regression. The shared decision (`membership.Attack`) is the
privacy release gate's:

- the ROC AUC of the score, with a bootstrap interval over the pooled
  rows, held to the ceiling `leak` = 0.60 on its lower bound;
- the true positive rate at a false positive rate of 1%, with its
  Clopper-Pearson interval, held to 10 times the achieved false positive
  rate.

Resolving a 1% false positive rate needs at least 300 non-members (three
per unit of 1 / FPR); with fewer the attack reads unassessable.

| Test | Id | Runs | Attack |
| --- | --- | --- | --- |
| `membership` | G1 | every project | Loss threshold: the negative loss is the score, no attack model is fitted. An unpruned tree or a 1-NN gives an AUC far above 0.5; an L2 logistic does not. A TPR at 1% FPR whose exact lower bound passes ten times the achieved FPR fails the test even when the AUC bootstrap is cut by the deadline or left with too few scorable resamples (the same holds for G3). |
| `quantile_membership` | G6 | every project | A boosted quantile regressor learns the 99th percentile of the non-member signal given the features, on half the non-members; the score is the signal minus it. Decided on the TPR at 1% FPR. Needs twice 300 evaluation rows. |
| `subgroup_membership` | G22 | every project | The G1 AUC within each group of the first sensitive column, each with a DeLong interval at the Sidak level 0.95^(1/k) over the k powered groups; the spread's lower bound is the largest group lower bound minus the smallest group upper bound, so it covers the true spread at 0.95 whatever k is. Fails when that lower bound exceeds 0.10. Groups with fewer than 50 members and 50 non-members are left out and counted; two groups at that size fail only past an observed spread of about 0.36. |
| `shadow` | G3 | opt-in | ART's `MembershipInferenceBlackBox` with a random-forest attacker (`attack_model_type='rf'`; ART's default network needs torch). |
| `label_only` | G7 | opt-in | Label-only: the share of 20 jittered copies of a row that keep its true label. Masking confidences is no defence. |
| `difficulty` | G2 | opt-in | G1 minus the row's mean signal under reference models that did not train on it. |
| `lira` | G4 | opt-in | LiRA, the online likelihood-ratio attack with fixed variances. |
| `rmia` | G5 | opt-in | RMIA, the target's likelihood relative to the references'. |
| `canary` | G8 | opt-in | 20 mislabelled canaries refitted in; their TPR at 1% FPR of the controls. |
| `memorization` | G15 | opt-in | Feldman-Zhang memorization: the share of development rows memorised above 0.5. |
| `entity_membership` | G9 | opt-in | Entity-level attack under dependent rows: the signal averaged over each entity of the run's group column (members in the development rows, non-members only in the evaluation rows), bootstrapped over entities and held to the shared decision. Needs at least 10 entities a side and the group column in the development rows. |
| `exposure` | G16 | opt-in | Secret-sharer exposure: 10 random canaries with wrong targets are written 10 times each into the training rows and the model is refitted; their signals are ranked against 100 never-inserted canaries. Fails when a one-sided Mann-Whitney test gives p < 0.05; the mean exposure in bits (at most log2(101) = 6.7) is reported. |

G2, G4, G5 and G15 share one pool of 16 reference models, each refitted on
a random half of the pooled rows, so the pool is paid for once per fitted
model. A pool the deadline cut short reads `truncated` with the references
it reached.

The default release gate `privacy` reads G1 and G6 with the variable
`assurance.gates.leak`. The derivation of 0.60 is weak (an AUC of 0.6 is a
membership advantage of about 0.2 under equal-variance Gaussian scores,
where Yeom's bound says the generalization gap is non-trivial); it is kept
as a variable for the planted-defect study to revisit.

## Attribute inference and reconstruction

| Test | Id | Runs | What it asks |
| --- | --- | --- | --- |
| `reconstruction` | G12 | every project (linear models) | Given every other training row and the released coefficients of a generalised linear model, is the missing row rebuilt in closed form? Fails when more than one target in ten (100 targets) is rebuilt closer than any other row. |
| `attribute` | G10 | opt-in | Does querying the model reveal a training row's sensitive attribute better than imputing it from the population? The lift is attack accuracy minus imputation accuracy (the imputer reads every other feature, categoricals one-hot, and the target); the statistic is the lift on members minus the lift on held-out non-members, so population knowledge the model holds cancels, and an interval excluding 0 is a leak. |
| `model_inversion` | G11 | opt-in | Model inversion for classes that stand for individuals: each class's probability is maximised (ART's MIFace on a logistic regression, a seeded black-box hill climb otherwise) and the result's distance to the nearest training row of its class is compared with its distance to the nearest held-out row, the two sets cut to one size. Fails when a one-sided Wilcoxon signed-rank test across classes (at most 50, at least 5) gives p < 0.05. |

Black-box attribute inference on its own often only rediscovers the
population correlation, which is why G10 is measured against imputation.

## Differential privacy audits

A model advertises differential privacy by carrying `epsilon` (and
optionally `delta`) together with a privacy `accountant`, the diffprivlib
convention; `epsilon` alone is not a claim, since several scikit-learn
models use the name for a loss parameter. Without a claim both audits are
unassessable.

| Test | Id | Audit |
| --- | --- | --- |
| `dp_multirun` | G13 | 100 refits with and 100 without one out-of-distribution canary; the false positive and negative rates' upper bounds at `beta` / 2 give epsilon >= log((1 - delta - FNR) / FPR). |
| `dp_onerun` | G14 | One refit with 200 canaries each included with probability 1/2; a lower confidence bound on epsilon from the correct guesses. For pure DP only, and a passing one-run audit under-estimates epsilon, so a pass is weak evidence. |

Both are opt-in (`privacy`). The default gate `differential` holds the
audited lower bound to the claimed epsilon at confidence 1 - `beta`
(`assurance.gates.beta` = 0.05). No SCMLE learner trains with differential
privacy, so a run claims no epsilon and the gate is exempt.

## Personal data (G20)

`pii` runs in every project. It looks for personal data in every string
cell of the feature columns (development and evaluation rows), in the
column names, and in the model's outputs when they are strings. The
in-house recognizers find e-mail addresses, phone numbers, US social
security numbers, Luhn-valid card numbers, IBANs and IPv4 addresses;
presidio_analyzer is used as well when it is installed, and the verdict
says when it is not. Personal data the recognizers cannot see is listed
with every verdict.

Each unit's hit rate gets a Clopper-Pearson interval at a
Bonferroni-adjusted level over the units, and the worst unit's lower
bound is held to 0.005465 (`holistic.probe.NOISE`, the midpoint between
the measured clean false-hit bound 0.00093, `holistic.probe.CLEAN`, and
the 1% rate to detect). The clean bound is measured by a unit test on a
generated corpus of 22 clean column kinds at 4000 cells each, none of
which the recognizers misread; a four-part version number is still read
as an IPv4 address, a systematic false hit no rate covers. The sample of cells per unit is derived from that rate: the fewest
cells whose adjusted lower bound exceeds the ceiling with probability 0.80
when a unit's true rate is 1% (about 3900 cells for 10 units). A unit with
fewer strings is scanned whole and listed as underpowered. A text or
categorical column whose values are more than 95% distinct (over at least 50
rows; the same strict rule as the verdict's `unique` ceiling), or an
integer column that is a near-dense row number, is a direct identifier and
fails on its own.

The default release gate `identifiers` reads G20 with
`assurance.gates.pii`, whose default is 0.005465, the same ceiling;
see [`EVALUATION.md`](EVALUATION.md#gate-variables) for why it sits
below the rate it is meant to flag.

## Released tables (G17, G18, G19, G21)

These read a table the run releases (raw, aggregated or synthetic) and its
quasi-identifiers. The pipeline releases no table and declares none, so in
a run they read `unassessable: no released table declared`.

| Test | Id | Check |
| --- | --- | --- |
| `anonymity` | G21 | k-anonymity: the smallest class of rows sharing every quasi-identifier must hold at least 5 rows (re-identification risk at most 20%). Exact. |
| `diversity` | G21 | l-diversity: every class must hold at least 2 distinct sensitive values; entropy-l and t-closeness are reported. |
| `closest` | G19 | Distance to the closest record: the share of released rows closer to training rows than to held-out rows must not exceed 0.5 (Clopper-Pearson lower bound). A pass is weak evidence: attacks can succeed where this check passes. |
| `disclosure` | G18 | Anonymeter's singling-out, linkability and inference attacks, written in-house (anonymeter does not install on the supported Python): each risk is (training success - control success) / (1 - control success), with conservative Clopper-Pearson bounds at a Bonferroni level over the three attacks. Fails when any risk's lower bound exceeds 0; every attack is listed, failing first. Opt-in (`privacy`). |
| `verbatim` | G17 | Verbatim extraction against duplication: each distinct training row's copies in the release are regressed on how often it occurs in training (Poisson); fails when the slope is positive at p < 0.01. Rows are matched on value: a column numeric on both sides but stored with different dtypes (an integer written as float) is cast to one dtype before hashing. Every row occurring once leaves the slope undefined, so it reads unassessable. Opt-in (`privacy`). |

## What a pass does not prove

A membership attack that fails to separate members bounds only that
attack. A one-run DP audit under-estimates epsilon. A distance check can
pass while attacks succeed. Attribute inference at the imputation level
means the model added nothing beyond the population correlation, not that
the attribute is safe. The verdicts carry these caveats in their detail.
