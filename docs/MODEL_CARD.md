# The model card (version 3)

Every run writes `model_card.json`: a machine-generated card for the
packaged model, filled from the run's holistic assessment (see
[`EVALUATION.md`](EVALUATION.md)). It states the model's identity, its
intended and excluded uses, its limitations, one section per evaluation
axis, the coverage matrix, the release gates' rulings and every declared
opt-out. Every number it states is checked against the verdict it came
from before release. The code is `scmle.governance.model_card.Card` and
`scmle.governance.findings`.

A generated card is not an approved one: its `review` field reads
`machine_generated_unreviewed`, and its first limitation says it needs
human review before release.

## Fields

| Key | Contents |
| --- | --- |
| `schema_version` | 3. |
| `model`, `version`, `digests.model` | The packaged model's name, version and fingerprint. |
| `task`, `metric` | The declared task and the selection metric. |
| `dataset`, `snapshot` | The dataset identifier and snapshot. |
| `use` | The intended use: inference for the declared task through the packaged schema and preprocessing. |
| `excluded` | Out-of-scope uses, the same on every card: no evidence of causal effect or of fairness outside the evaluated slices, no inputs that fail the packaged schema, no production approval without independent review. |
| `limitations` | Human review is required; results describe the declared snapshot and split, not the production population; explanations are associational; and the release status (below). |
| `features` | The model's input names. |
| `artifacts` | The evidence files a reviewer should open (`dataset_card.json`, `evaluation.json`, the explanation files, `provenance.json`, `sbom.json`, ...). |
| `support`, `review`, `generated` | The support level, the review status and when the card was written. |
| `sections` | The measured sections, below. |
| `coverage` | The coverage matrix: one row per catalogue id with `code`, `axis`, `name`, `status`, `reason`, `required` and `optout`, failures first. |
| `gates` | `blocked` and each release gate's ruling (`gate`, `status`, `measured`, `blocking`, ...). |
| `waivers` | Declared gate opt-outs: gate name to the reason. |
| `optouts` | Declared test opt-outs: catalogue id to the reason. |
| `reconciliation` | The card reconciliation (N2), or null before one. |
| `provenance` | The run's provenance record (`provenance.json`) as the provenance section restates it: `run`, `software`, `configuration` (the configuration digest), `dataset`, `snapshot`, `data` (the data digest), `source` (the raw-source digest, or null), `python`, `platform` and `signed`. None of it is measured, so none of it is reconciled. |

## Sections

`sections` holds one list per section, in this order: `performance`,
`behaviour`, `calibration`, `uncertainty`, `robustness`, `shift`,
`slices`, `fairness`, `privacy`, `explanations`, `data`, `resources`,
`provenance`. Each verdict goes to the section of its axis:

| Section | Axes and ids |
| --- | --- |
| `performance` | correctness (A1-A8) |
| `behaviour` | behaviour (B1-B3) |
| `calibration` | calibration (J1-J7) |
| `uncertainty` | the conformal coverage and selective-prediction tests J8, J9, J10, J11 |
| `robustness` | evasion, poisoning and extraction (D, E, F) and the corruption sweep I6 |
| `shift` | shift (I, except I6) |
| `slices` | slices (L1-L3) |
| `fairness` | fairness (C, CM) |
| `privacy` | privacy (G) |
| `explanations` | explainability (H) |
| `data` | data and leakage (K) and reporting (N3, N4) |
| `resources` | serving cost: M3 latency and footprint, M4 energy |
| `provenance` | reproducibility: M1 determinism and M2 seed spread, beside the run's provenance record (the `provenance` key) |

Each entry states one verdict: `name` (the test, matching
`diagnostics/<name>.json`), `ids`, `axis`, `status`, `reason`, `bar` (the
name of the threshold it was held to), `citations` and `statements`. The
statements are every finite number the verdict holds: its statistic, its
interval ends, the value of its threshold (field `threshold`: the value
the probe was held to, so a configured bar shows as configured), then
each number in its detail, a number nested in the detail by its dotted
path (`rates.<group>`), each linked to the verdict by key
(`<name>.<field>`) and digest.

The fairness section states each fairness verdict's gap (computed by
AIF360), its interval, its bar, the per-group gaps nested in its detail
and the flat numbers of its detail (p-values, comparisons, sizes).
Non-finite numbers are left out because they never equal themselves. The explanations section states the sanity checks (H1
additivity, H7 model randomization) with their status like every other
verdict.

## Reconciliation (N2) and the card gate

When the card is filled, every statement is checked exactly against the
assessment: the verdict must exist, the field must be a number, the value
must be equal, and the verdict's digest must still match (a verdict that
changed after the card was written is a stale link). A missing required
section fails too. The result is recorded in the assessment's coverage
matrix under `reconciliation`, and the default release gate `card` (N2)
reads it. The card gate is strict: a release with no reconciliation is
blocked.

## Release status

The last limitation states the release status the gates give:

- no assessment recorded: "the release status is unknown; treat the
  model as not approved for release";
- the gates block: the blocking gates are named, and the model is not
  approved until each passes or is opted out with a stated reason;
- the gates do not block: no limitation is added.

## Reading a stored card

`Card.read(path)` loads `model_card.json`; `Card.decode(layout)` reads a
mapping. Only version 3 is read. A card without `schema_version`, of
another version, or missing a key is refused with `errors.InputError`;
older cards are not migrated, so regenerate them by re-running.
