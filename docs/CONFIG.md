# Configuration reference: fairness and assurance

A project's configuration is the versioned record `scmle.contracts.tasks.Config`,
stored as `config.json` in the run directory. This page covers its version
and the two sections that drive the responsible-ML evaluation: `fairness`
and `assurance`. Both are on by default. For the evaluation they control,
see [`EVALUATION.md`](EVALUATION.md) and [`FAIRNESS.md`](FAIRNESS.md); for
the command line, [`CLI.md`](CLI.md#fairness-and-assurance).

## Version

`version` is 2 (`tasks.CONFIG_VERSION`). A configuration of any other
version, version 1 included, is refused, not migrated: rebuild it with
the current keys.

## Where the sections come from

| Source | How |
| --- | --- |
| Python | `Project(..., fairness=tasks.Fairness(...), assurance=tasks.Assurance(...))`, or plain dicts with the same keys. |
| Command line | `plan` and `run` build both sections from `--sensitive`, `--privileged`, `--mitigation`, `--extended` and `--optout`. |
| `--config` file | A JSON file whose top-level keys are section names; `fairness` and `assurance` are accepted beside `search`, `strategies`, `models`, `ensemble`, `derivation`, `selection` and `decision`, and take precedence over the flags. |
| Job specification | The same sections, plus `problem`, in a portable job's `config.json` or `spec.json`. |

Both sections are closed: an unknown key is refused with a message that
lists the known keys. A refused value raises `errors.InputError` inside the
section's validator, so a caller building a section sees a pydantic
`ValidationError` (a `ValueError`) carrying that message. A malformed
command-line pair (`--optout card`, with no `=`) raises `InputError` itself.

## fairness

```json
{
  "fairness": {
    "sensitive": ["sex", "age_band"],
    "privileged": {"sex": ["male"]},
    "mitigation": "Reweighing",
    "parity": 0.10,
    "opportunity": 0.10,
    "impact": 0.80,
    "power": 0.80
  }
}
```

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sensitive` | list of column names | `[]` | Columns describing groups of people. The fairness tests compare outcomes across them; without one every fairness cell reads `unassessable: sensitive not declared`. They are not hidden from the model unless also excluded. A column may not repeat. |
| `privileged` | column to a list of values | `{}` | The values of each column's privileged group. Every column named must be in `sensitive` and list at least one value. A column left out takes its majority group, and the audit records that default. |
| `mitigation` | AIF360 class name or null | null | The AIF360 mitigation to apply (`tasks.REWEIGHING` is `"Reweighing"`). Needs a sensitive column. The configuration refuses only a blank name and the retired names; the plan stage checks the rest against `scmle.evaluation.fairness.mitigation.Mitigation.names()`. |
| `parity` | number in (0, 1) | 0.10 | Bar on the interval's lower bound of \|statistical parity difference\| (C1) and of the equalized odds difference (C4). The conventional tolerance, kept as a variable. |
| `opportunity` | number in (0, 1) | 0.10 | Bar on the interval's lower bound of the equal opportunity difference (C3). As `parity`. |
| `impact` | number in (0, 1] | 0.80 | Floor on the interval's upper bound of the disparate impact ratio (C2); 1 / `impact` is its ceiling. The EEOC four-fifths rule. |
| `power` | number in (0, 1) | 0.80 | The power the C19 sample-size rule asks of each group, to detect a gap of `parity`. The conventional power. |
| `graph` | node to a list of its parents | `{}` | The causal graph over the features that counterfactual fairness (C23, opt-in) fits its linear structural model on. With none, C23 reads `unassessable: no causal graph declared (fairness.graph)`. |

`parity`, `opportunity` and `impact` configure the default release gate
`fairness` and the fairness tests alike; the tests also read `privileged`,
`power` and `graph` (see [`FAIRNESS.md`](FAIRNESS.md)).

### Refused fairness keys

The retired `parity` section and its keys are refused with a message
naming the replacement:

| Old key | Now |
| --- | --- |
| top-level `parity` | `fairness` |
| `data.sensitive`, `data.sensitive_columns` | `fairness.sensitive` |
| `fairness.column` | `fairness.sensitive` |
| `fairness.criterion` | `fairness.parity` and `fairness.opportunity` |
| `fairness.trigger`, `fairness.trigger_gap` | `fairness.parity` |
| `fairness.reduction`, `min_reduction`, `cost`, `max_accuracy_cost` | `fairness.mitigation` (its CM13 cost check) |
| `mitigation: "none"` | null |
| `mitigation: "reweighing"` | `"Reweighing"` |
| `mitigation: "group_thresholds"` | `"RejectOptionClassification"` |

`Project(sensitive=...)` is removed: pass
`fairness=tasks.Fairness(sensitive=[...])`.

## assurance

```json
{
  "assurance": {
    "extended": {"evasion": 120, "privacy": 300},
    "gates": {"floor": 0.80, "margin": 0.0, "alpha": 0.05, "ece": 0.02,
              "cover": 0.93, "slack": 0.05, "fragile": 0.10,
              "leak": 0.60, "pii": 0.005465, "beta": 0.05},
    "optout": {"calibration": "scores are thresholded, never served"},
    "budget": 0.20
  }
}
```

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `extended` | group to seconds | all null | The opt-in groups of the holistic suite. A positive budget in seconds opts a group in; null leaves it off. |
| `gates` | the gate variables below | the defaults below | The variables of the default release gates. |
| `optout` | gate name to reason | `{}` | Gates you opt out of. Each needs a non-blank reason (surrounding spaces are stripped). The gate is still examined; its outcome is recorded beside the opt-out and it never blocks. |
| `budget` | number in (0, 1) | 0.20 (`holistic.SHARE`) | The default suite's share of the seconds it divides with the search: the time budget less preparation, the search's first trial and the rest of the post-training reserve. The default suite adds 2-3 fits (A2 references, G6 quantile, C30 proxy) and prediction passes beside about 12 fits of a search, so about 3 / 15 of those seconds. Past it the tests read `truncated` or `skipped`, never left out. |

### assurance.extended

| Group | Tests |
| --- | --- |
| `evasion` | ART evasion attacks and certificates, D0-D16, D18 |
| `poisoning` | Poisoning and extraction, E1-E7, F1, F2 |
| `privacy` | Strong privacy over a shared reference pool, G2-G5, G7, G8, G10, G13-G15 |
| `fairness` | Advanced fairness, C6-C9, C11-C13, C16, C17, C20-C26, and the mitigations CM2-CM13 |
| `explanations` | Explanation robustness, H4, H5, H8, H10-H13, H16, H18, H22, H24, H27, H28 |
| `shift` | Shift and stress, I3, I4 (skipped: baseline-last), I5, I7, I10, I12, J3, J5 |
| `labels` | Labels and slices, K3, K4, L3 |
| `comparison` | A4, M2, M5 (skipped: baseline-last) |

The lists name the tests registered today; [`EVALUATION.md`](EVALUATION.md#opt-in-groups)
describes each.

### assurance.gates

| Key | Default | Range | Gate (ids) | Derivation |
| --- | --- | --- | --- | --- |
| `floor` | null | finite | performance (A1) | Declared by you; with none the gate is exempt. |
| `margin` | 0.0 | finite | baseline (A2) | Any improvement the interval shows counts. |
| `alpha` | 0.05 | (0, 1) | calibration (J1), intervals (J9, J10) | The per-test size; J1's p-value bar, and J10's nominal group coverage 1 - `alpha` (floor 1 - `alpha` - `slack`, test and gate alike). Other intervals are at the fixed level 0.95. Also sets the size of the multiplicity review. |
| `ece` | 0.02 | [0, 1) | calibration (J1) | The practical floor above the ECE estimator's bias at 1000 or more rows. |
| `cover` | 0.93 | (0, 1] | intervals (J9) | The conformal coverage floor of claim C3. |
| `slack` | 0.05 | [0, 1) | intervals (J10) | A declared group may fall this far below nominal coverage. |
| `fragile` | 0.10 | (0, 1] | corruption (I6) | The existing corruption tolerance. |
| `leak` | 0.60 | (0.5, 1] | privacy (G1) | A membership advantage of about 0.2 under equal-variance Gaussian scores. |
| `pii` | 0.005465 | [0, 1) | identifiers (G20) | The midpoint between the measured clean false-hit bound 0.00093 and the planted row rate 0.01 of the personal-data study, the gate's own default; see [`EVALUATION.md`](EVALUATION.md#gate-variables). |
| `beta` | 0.05 | (0, 1) | differential (G13, G14) | One minus the confidence of the audited epsilon lower bound. |

### assurance.optout

The gate names are `baseline`, `calibration`, `card`, `corruption`,
`coverage`, `differential`, `explanations`, `fairness`, `identifiers`,
`intervals`, `leakage`, `performance` and `privacy` (`holistic.GATES`,
which mirrors the release gate registry). An unknown name is refused.
