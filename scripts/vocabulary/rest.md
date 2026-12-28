# Stage B, phase 5, R0 (rest): record-key vocabulary for the write-only records, Config, `evaluation.json` and stored properties

Status: **approved by the owner on 2026-11-18 ("approved"). Conditions: renamed
CLI flags and gates.toml variables keep their old spelling as a deprecated
alias for one release; self-hashing records migrate with a version-1 anchor
before any rename; external-standard names (MLflow, OpenTelemetry,
Kubernetes, SBOM, JWK) stay.** Companion to the approved
`plan/stage_b/phase5_vocabulary.md`, which covered the 298 multi-word keys on
records that are read back (`from_dict`, now `contracts.records.Record`). This
file covers what its section 1 left out. Every proposal applies the approved
conventions (its section 2) unchanged, and reuses the word already shipped in
`docs/record_keys.json` wherever the same old key or the same concept appears
(rule 5). No code was changed and nothing was run except read-only AST walks.

## 1. What was counted

AST walk over `scmle/` as it is now (uncommitted edits included). A class is
a record class if it defines `to_dict` or `from_dict` or derives, directly or
through other scmle classes, from `pydantic.BaseModel`. Fields are annotated
class-body names that are not `ClassVar`, not `model_config` and not
underscored; multi-word means the name contains `_`. Module paths changed
since the plan (for example `data/charter` is now `assurance/charter`,
`core/stages.py` is now `pipeline/stages/*`, `contracts/tasks.py` is now the
`contracts/tasks/` package), so every path below is the current one.

| Set | Plan (`d92a5bd7`) | Now | Where |
|---|---|---|---|
| Write-only record classes (`to_dict`, no `from_dict`, not pydantic) | "about 480" fields | **561 occurrences, 445 distinct names, 115 classes, 103 files** | families F1 to F6 |
| `Config` fields (CLI flags and `Project` keywords too) | 70 of 119 | **70 occurrences, 69 distinct**, now spread over `Config` and 10 section models in `contracts/tasks/{config,sections}.py` | F7 |
| Other pydantic parts never migrated (release policy, explanation evidence) | not counted | **31 occurrences, 28 distinct** in `contracts/evaluation/{parts,policy}.py`, `contracts/explanations.py` | F8 |
| `evaluation.json` top-level keys | 30 of 37, plus 17 added later | **53 keys, 43 multi-word**: 37 in the dict built by `pipeline/stages/summary.py:158` and `assessment.py:101`, 16 added by `packaging.py`, `releasing.py`, `bracketing.py`; plus 3 on the modality evaluation dict (`pipeline/modality_lifecycle/steps.py:278`) | F9 |
| Stored properties (multi-word `@property` / `cached_property`) | 48 distinct, 67 occurrences | **49 distinct, 68 occurrences**; 28 of the names are also written as a record key somewhere | F10 |
| Read-back classes (already done) | 298 | 9 multi-word names left, all on the approved kept list | not repeated |

Grand total in this file: **776 rows (670 distinct old names)**: 732
renames, 44 kept (D6 library arguments, `schema_version`, `p_value`,
statistics and metric notation, serving D6 names).

## 2. Conventions applied (from the approved file, with the points this set added)

The approved conventions 1 to 7 apply as written: role-based ids
(`identifier` for the own id, the record's noun for a reference), every hash
under `digests.*`, `_at` to the past participle, `_by` to the agent noun,
counts to the plural noun, units into the `Field` description, rule 1 and
rule 2. This set needed four more decisions, all derived from those rules:

1. **Extremes as leaves.** Rule 2 nests `x_min`/`x_max`/`x_mean` as
   `x.{low, high, mean}`, not `x.{min, max}`, because `min` and `max` are
   builtins (the check rejects them even as leaves) and `low`/`high` are the
   shipped words (`t_lo -> low`, `t_hi -> high`).
2. **Input digests.** `input_hash` and `input_fingerprint` become
   `digests.payload` (and `output_fingerprint` becomes `digests.prediction`),
   because `input` is a builtin.
3. **Findings.** `quality_findings` and `risk_findings` become
   `findings.{quality, risk}`, rule 2 applied to a shared suffix exactly as
   `digests.*` is.
4. **Role exceptions to rule 5**, as the approved `run_id`/`check_id` ones:
   `run_id` is `identifier` on `runners.base.Job` (the job is the run) and
   `run` elsewhere; `alert_id` is `identifier` on `Alert`, `alert` on
   `Delivery`; `snapshot_id` is `identifier` on `SnapshotRecord`, `snapshot`
   elsewhere; `dataset_id`, `event_id`, `incident_id` are references here
   (`dataset`, `event`, `incident`) where the shipped kinds own them
   (`identifier`). Three other rule-5 exceptions are forced by a clash and are
   flagged in their rows: `duplicate_rows -> rows.dropped` on `Processing`
   (shipped `rows`), `control_rows -> control` on the two period records
   (where `rows` is already the total) versus `rows.control` on
   `monitoring.abtest.Comparison`, and `feature_graph` (`derivation` on
   `Config`, a `Derivation`; `lineage` on explanation `Evidence`, a
   `Lineage`). `max_features` is a rename on the ingest `Budget` and kept on
   the document `Config` (D6, a `TfidfVectorizer` argument).

**Checks** (script over the current AST, `dir(builtins)`, `keyword.kwlist`,
`keyword.softkwlist`, `dir(pydantic.BaseModel)` from pydantic 2.14.1):

- No new top-level name or leaf is a builtin, keyword or soft keyword
  (`match`, `format`, `bytes`, `input`, `min`, `max` were caught and replaced).
- No two fields of one record get the same new key; no new top-level name
  equals a single-word field already on that record (`gap`, `unchecked`,
  `share`, `clipped`, `rv`, `tolerance`, `blocking`, `freshness`, `pruning`,
  `pareto`, `child`, `parent`, `rows` were caught and avoided); no new name is
  both a flat key and a nested parent on the same record.
- No proposal shadows a `pydantic.BaseModel` attribute at the top level. One
  leaf does: `digests.schema` on `SnapshotRecord`. It is already shipped
  (`schema_hash -> digests.schema`) and is a mapping key under `digests`, not
  an attribute, so it is kept for rule 5.
- Rule 5 holds across this file and against `docs/record_keys.json` except
  for the role and clash exceptions listed in point 4.

## 3. Hashes, signatures and chains

24 classes or files carry a **Hash, signature or chain** line in the tables.
The ones that change behaviour if a key is renamed:

- **Identity, must be anchored at v1** (the digest would change):
  `Config` (`config_hash`, and through the project dump `Job.project_digest`
  and the `RunManifest` `digests.project`), `runners.base.Job.digest()`,
  `workflow.Workflow.digest()` (nests every `Step`), framing
  `Draft.digest`, `inference.evidence.Link` (a hash chain), and the
  `monitoring.alerts.Alert` id. The last two hash **dict literals**
  (`bundle_digest`, `input_fingerprint`, `output_fingerprint`,
  `evidence_digest`), so the literals stay in the hashing code after the
  fields are renamed, as the approved file required for `source_identity`.
- **Integrity, verify the stored bytes before migrating:** the bundle
  `model_manifest.json` (`artifacts.bundle.provenance.Manifest`, under the
  bundle HMAC), the registry `Sanction` (HMAC over `content_id`,
  `approved_at`), `evaluation.json` (file digest in the trail `RUN_FILES`
  and in the evidence graph's evaluation node; it also nests the model card
  and explanation evidence), and the trail run files `baseline_report.json`,
  `confirmed_claims.json`, `curation_report.json`, `framing_draft.json`.
- **To confirm in R-commit review:** the modality `data/modalities/curation.py`
  `Curation` and `Datasheet` are probably nested in the HMAC-signed modality
  lifecycle `Curation`.
- **Not key-sensitive:** the split `Manifest.fingerprint()` hashes values,
  so renaming `train_ids`/`test_ids` keeps every split fingerprint.

## 4. Readers outside `scmle/` and external standard names

Every row says when the old name is read by code outside the package
(`scripts/`, `benchmarks/`, `examples/`, `deploy/`, `gates.toml`) or named in
docs and website pages (whole-word match; `docs/RECORD_KEYS.md`,
`docs/RENAMES.md` and `docs/record_keys.json` are generated and left out).
197 rows have a code reader outside the package. This is a name match, so
it is an upper bound: a common name such as `model_name` or `time_column` may
be matched where the outside file means something else. Each hit needs a
look in its R-commit. The ones that matter most:

- `scripts/trace_model.py` hard-codes `open_items`, `content_id`,
  `framing_draft` and `run_id` (add them to its alias table, as R1/R5 did).
- `benchmarks/` reads the `evaluation.json` keys by string
  (`selected_model`, `selected_cv_score`, `test_metrics`, `n_dev`,
  `net_benefit` ...), `Trial` fields (`trial_id`, `model_name`,
  `score_mean`, `fold_scores`) and the Config keywords; the committed
  `benchmarks/evidence/*.json` hold the old Config keys (evidence C1, C4, C6
  regenerate).
- `gates.toml` names 20 Config fields as gate `variables` (section 6).
- `deploy/local/golden/model_spec.json` holds `model_name`, `model_version`.

**External standard names kept:** D6 library arguments (`max_iter`,
`random_state`, `ngram_range`, `min_df`, `max_features` on the model
`Config`s; `classes_`), the serving contract (`artifact_digest`,
`schema_digest` properties on the servers), the HTTP `Idempotency-Key`
header behind `operations.notify.Delivery.idempotency_key`, the serving
`request_id` on the wire, and the MLflow metric and tag names
`storage/mlflow_store.py` writes from `Trial` (`trial_id`, `score_std`,
`fit_seconds`), which stay as literals. No field on these classes is an
OpenTelemetry, Kubernetes, SBOM (CycloneDX lives in `governance/sbom.py` as
literals), JWT/JWK or OpenAPI name; the capability `Resources` is scmle's own
schema and is renamed toward the Kubernetes words.

## 5. Kept multi-word in this set (44 rows)

| Name | Rows | Reason |
|---|---|---|
| `schema_version` | 10 | approved keep (D2); on `SnapshotRecord` it is the *data* schema's version, flagged |
| `p_value`, `adjusted_p_value` | 9 | approved keep (rule 3) |
| `max_iter`, `random_state`, `ngram_range`, `min_df`, `max_features` | 7 | D6 library keyword arguments |
| `macro_f1`, `log_loss` | 6 | metric names: values of `metric`, keys of `test_metrics`, read by 25 benchmark files |
| `e_value` | 3 | rule 3, as `p_value` |
| `c_fp`, `c_fn` | 2 | cost-matrix notation, as the kept `c_00` to `c_11` |
| `artifact_digest`, `schema_digest` | 3 | D6 serving contract |
| `classes_` | 2 | D6 scikit-learn attribute |
| `format_version` | 1 | charter layout version property; folding it into `schema_version` belongs to 5.1 |
| (`project_digest`) | 1 | dropped as a property; written as shipped `digests.project` |

## 6. Config: CLI flags, `Project` keywords and `gates.toml`

The Config fields are not turned into flags by code: `scmle/cli/training.py`
and `scmle/cli/command.py` declare each flag by hand with the field's
spelling, and `api/project.py` `Definition` repeats them as flat keywords.
The rename therefore has to change three hand-written lists in step (and
keep the old spellings as hidden, deprecated aliases from the migration
table, as R7 plans). Where a field nests (rule 2), the flag joins the path
with `-`, so `exclude.models` keeps `--exclude-models`.

| Flag now | Flag proposed | Field |
|---|---|---|
| `--time-budget` | `--budget` | `resources.time_budget_seconds -> budget` (keyword `time_budget -> budget`) |
| `--memory-budget-gb` | `--memory` | `data.memory_budget_gb -> memory` |
| `--id-columns` | `--identifiers` | `data.id_columns -> identifiers` |
| `--group-column` | `--group` | `data.group_column -> group` |
| `--time-column` | `--time` | `data.time_column -> time` |
| `--time-as-feature` | `--temporal` | `data.time_as_feature -> temporal` |
| `--weight-column` | `--weight` | `data.weight_column -> weight` |
| `--event-column` | `--event` | `data.event_column -> event` |
| `--query-column` | `--query` | `data.query_column -> query` |
| `--treatment-column` | `--treatment` | `data.treatment_column -> treatment` |
| `--baseline-column` | `--baseline` | `data.baseline_column -> baseline` |
| `--baseline-subject` | `--comparator` | `data.baseline_subject -> comparator` |
| `--framing-draft` | `--draft` | `data.framing_draft -> draft` |
| `--propensity-column` | `--propensity` | `data.propensity_column -> propensity` |
| `--logged-action-column` | `--action` | `data.logged_action_column -> action` |
| `--ingest-plan` | `--ingest` | `data.ingest_plan -> ingest` (also a subcommand name; harmless but worth a help line) |
| `--seasonal-period` | `--period` | `data.seasonal_period -> period` |
| `--ordinal-order` | `--order` | `data.ordinal_order -> order` |
| `--sensitive-columns` | `--sensitive` | `data.sensitive_columns -> sensitive` |
| `--feature-delay` | `--delay` | `data.feature_delays -> delays` (repeated flag, singular) |
| `--unavailable-at-prediction` | `--unavailable` | `data.unavailable_at_prediction -> unavailable` |
| `--test-fraction` | `--test` | `validation.test_fraction -> test` |
| `--embargo-rows` | `--embargo` | `validation.embargo_rows -> embargo` |
| `--horizon-rows` | `--rolling-horizon` | `validation.horizon_rows -> rolling.horizon` (flat `--horizon` already means `data.horizon`) |
| `--window-rows` | `--rolling-window` | `validation.window_rows -> rolling.window` |
| `--top-models` | `--leaders` | `search.top_models -> leaders` |
| `--configs-per-model` | `--configurations` | `search.configs_per_model -> configurations` |
| `--leakage-policy` | `--leakage` | `leakage_policy -> leakage` |
| `--leakage-attestations` | `--attestations` | `leakage_attestations -> attestations` |
| `--exclude-models`, `--exclude-families` | unchanged | `models.exclude.{models, families}` |
| `--charter`, `--monotonic`, `--exclude`, `--horizon` | unchanged | already single words (`charter_path -> charter`, `monotonic_constraints -> monotonic`) |

29 flags change. `Project` keywords without a flag change the same way
(`memory_limit_gb -> limits` object, `cluster_address -> cluster`,
`pseudo_label_confidence -> confidence`, `forecast_* -> forecast`,
`text_encoding -> encoding`, `embedding_model -> embedder`,
`feature_graph -> derivation`, `horizon_rows`/`window_rows -> rolling`).
`scmle ingest` still has `--eps-key`, `--eps-null`, `--max-queries`,
`--max-rows-scanned`, `--max-seconds` (`gates.toml` line 14) although the
fields shipped as `tolerances.*`, `queries`, `scanned`, `seconds`; R7
should align them too.

`gates.toml` variables that change: `leakage_policy`, `leakage_attestations`,
`data.{event,group,query,time,treatment}_column`,
`data.monotonic_constraints`, `data.ordinal_order`,
`resources.time_budget_seconds`, `selection.{max_model_mb,
max_p95_latency_ms, latency_safety_factor, max_candidates_checked,
pareto_tolerance}`, `validation.{embargo_rows, horizon_rows, test_fraction,
window_rows}`. Changing them changes the `gates.toml` bytes, so evidence C1
is re-measured.

## 7. The vocabulary, by family

Each table has one row per occurrence; "Reason" is filled for every
judgement call and for every outside reader.


## F1 assurance: admissibility, detectors, framing, ingest, confirmation ledger, robustness

### `assurance/admissibility/reconciliation.py` `Verdict`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `residual_gap` | `residual` | judgement | `gap` is already a field of this record |

### `assurance/admissibility/rules.py` `Admissibility`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dag_hash` | `digests.dag` | clear |  |
| `adjustment_set` | `adjustment` | judgement | back-door adjustment set; the term causal readers search for |

### `assurance/admissibility/screen/report.py` `Screen`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `unchecked_reason` | `rationale` | judgement | `unchecked` already holds what was skipped; this is why |

### `assurance/coverage_slices.py` `Gate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `min_rows` | `rows` | judgement | count rule; "smallest" goes to the description; read by `benchmarks/qualification/f4_measurements.json`, `benchmarks/qualification/screen_measurements.json` |

### `assurance/detectors/duplicates.py` `Duplicates`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `exact_extra` | `exact.extra` | clear | rule 2, shared prefix `exact` |
| `exact_rate` | `exact.rate` | clear | rule 2 |
| `exact_interval` | `exact.interval` | clear | rule 2; read by `benchmarks/qualification/f11_certify.py` |
| `near_extra` | `near` | judgement | single near-duplicate count; an object with one leaf adds nothing |
| `label_conflicts` | `conflicts` | clear |  |

### `assurance/detectors/labels.py` `Noise`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confident_learning` | `candidates` | judgement | row indices confident learning flags; the method is in the description; read by `benchmarks/qualification/make_f5_oracles.py` |
| `rows_checked` | `checked` | clear |  |
| `input_rows` | `received` | clear | rule 5 with `Missingness`; precedent `rows_input -> rows.received`, flattened because `rows` is not on this record |
| `sampling_bound` | `bound` | clear |  |

### `assurance/detectors/missingness.py` `Missingness`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `rows_checked` | `checked` | clear |  |
| `input_rows` | `received` | judgement | rule 5 would give `rows.received`, but here there is no `rows` field to nest under, so the leaf stands alone |
| `mcar_rejected` | `rejected` | clear | `little` names the MCAR test; read by `benchmarks/qualification/f5.py` |

### `assurance/framing/baseline.py` `Selectivity`

**Hash, signature or chain:** integrity: nested in `baseline_report.json` (trail `RUN_FILES`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `missing_rate_b0` | `missing.control` | judgement | rule 2; b0/b1 are the two baseline arms (description keeps the notation) |
| `missing_rate_b1` | `missing.treated` | judgement | rule 2 |
| `p_value` | keep `p_value` | clear | kept (rule 3); read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |

### `assurance/framing/baseline.py` `Outcome`

**Hash, signature or chain:** integrity: `baseline_report.json` is in the trail `RUN_FILES` (file digest); `registration_hash` is a value copied from `Registration.digest`, which hashes `Registration` fields only.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `p_value` | keep `p_value` | clear | kept (rule 3); read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |
| `registration_hash` | `digests.registration` | clear |  |

### `assurance/framing/draft/records.py` `Draft`

**Hash, signature or chain:** identity: `Draft.digest` is SHA-256 of `canonicalise(self.to_dict())`; anchor it at v1 (`open_items`) as the charter hash is. `framing_draft.json` is in the trail `FRAMING_FILES`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `open_items` | `pending` | judgement | `scripts/trace_model.py` reads `open_items`; read by `scripts/trace_model.py` |

### `assurance/framing/feasibility.py` `Verdict`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `s_d` | `deviation` | judgement | outcome standard deviation `s_d`; read by `benchmarks/qualification/framing_certify.py` |
| `s_d_interval` | `interval` | judgement | interval of `s_d` |
| `design_effect` | `deff` | judgement | Kish design effect; `deff` is the survey-statistics symbol |
| `n_required` | `required` | clear | shipped `n_required -> required` |
| `n_effective` | `effective` | clear |  |

### `assurance/framing/questions.py` `Question`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `tipping_value` | `tipping` | judgement | tipping-point value of the sensitivity analysis |

### `assurance/framing/refusal.py` `Calibration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `n_calibration` | `calibration` | judgement | count of calibration items; follows `n_confirmation -> confirmation` |

### `assurance/ingest/budget.py` `Budget`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_queries` | `queries` | clear | shipped; read by `benchmarks/qualification/ingest_certify.py` |
| `max_rows_scanned` | `scanned` | clear | shipped; read by `benchmarks/qualification/ingest_certify.py` |
| `max_seconds` | `seconds` | clear | shipped; unit stays because it is the only word (shipped spelling); read by `benchmarks/check_regression.py` |
| `max_features` | `features` | clear | shipped `feature_budget -> features` |

### `assurance/ingest/entities/resolution.py` `Resolution`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `t_group` | `thresholds.group` | judgement | rule 2; `t_` is the threshold symbol; listed in `scripts/justified_*` |
| `t_match` | `thresholds.linkage` | judgement | rule 2; `match` is a soft keyword; listed in `scripts/justified_*` |
| `reduction_ratio` | `reduction` | clear | read by `benchmarks/qualification/ingest_certify.py` |
| `skipped_blocks` | `skipped` | clear |  |

### `assurance/ingest/grain.py` `Candidate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `null_rate` | `nulls` | judgement | share of null keys; read by `benchmarks/qualification/ledger_checks.py` |
| `small_n` | `small` | judgement | bool: the candidate rests on few rows; named in 1 doc/website page |

### `assurance/ingest/grain.py` `Scan`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `levels_done` | `levels` | clear |  |
| `eps_key` | `tolerances.key` | clear | shipped; read by `benchmarks/qualification/ingest_certify.py` |
| `eps_null` | `tolerances.null` | clear | shipped |

### `assurance/ingest/grain.py` `UnitVerdict`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `unit_columns` | `columns` | clear |  |

### `assurance/ingest/joins.py` `Link`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `child_columns` | `columns.child` | judgement | rule 2; `child` and `parent` are already str fields; read by `benchmarks/qualification/ingest_certify.py` |
| `parent_columns` | `columns.parent` | judgement | rule 2 |
| `child_distinct` | `distinct` | clear |  |
| `name_support` | `named` | judgement | bool: column names support the join |

### `assurance/ingest/profile.py` `Aggregates`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `non_null` | `present` | judgement | count of non-null values; `nonnull` is not a word |

### `assurance/ingest/reconcile.py` `Report`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `not_reconciled` | `unreconciled` | clear |  |

### `assurance/ingest/synthesize/selection.py` `Selection`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `declared_family_size` | `family` | judgement | size of the declared hypothesis family (multiplicity); read by `benchmarks/qualification/ingest_certify.py` |

### `assurance/ledger/confirm/records.py` `Confirmation`

**Hash, signature or chain:** integrity: `confirmed_claims.json` is in the trail `RUN_FILES`; carries the heads of the claim-ledger and custody chains as values (the chains themselves are untouched).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `alpha_confirm` | `alpha` | judgement | the only alpha on this record; read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/qualification/ingest_certify.py`; named in 5 doc/website pages |
| `survivors_sha256` | `digests.survivors` | clear |  |
| `ledger_head` | `heads.ledger` | judgement | rule 2, hash-chain heads |
| `custody_head` | `heads.custody` | judgement | rule 2 |
| `stage_two` | `second` | judgement | stage-two record of the two-stage confirmation; named in 1 doc/website page |

### `assurance/robustness/coverage.py` `Cell`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `deployment_share` | `deployment` | judgement | `share` is already a field (the sample share) |

### `assurance/robustness/forward.py` `Finding`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `effect_x` | `effects.observed` | judgement | rule 2; x is the observed-data effect |
| `effect_f` | `effects.forward` | judgement | rule 2; f is the forward-model effect |

### `assurance/robustness/shift.py` `Drift`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |
| `adjusted_p_value` | keep `adjusted_p_value` | clear | kept; read by `scripts/keys.py` |
| `low_counts` | `sparse` | judgement | bool: expected counts too low for the test |

### `assurance/robustness/stability/estimation.py` `Thresholds`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `s_min` | `agreement` | clear | shipped `s_min -> agreement`; read by `benchmarks/qualification/f6_measurements.json` |
| `q_min` | `exclusion` | clear | shipped `q_min -> exclusion`; read by `benchmarks/qualification/f6_measurements.json` |

### `assurance/robustness/stability/permutation.py` `Curve`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `median_abs_effect` | `median` | judgement | median absolute effect |
| `share_significant` | `significant` | clear |  |
| `p_median` | `pvalues.median` | judgement | rule 2 over the p-value summary |
| `p_share` | `pvalues.share` | judgement | rule 2 |

## F2 causal identification and decision

### `causal/identification/aipw.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `n_input` | `received` | judgement | count of input rows; precedent `rows_input -> rows.received`, but `n` is a field |
| `nuisance_digest` | `digests.nuisance` | clear |  |

### `causal/identification/attest.py` `Applied`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `evaluated_on` | `evaluated` | clear | time |

### `causal/identification/battery.py` `Test`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |

### `causal/identification/battery.py` `Replication`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `pooled_sign` | `sign` | clear |  |
| `same_sign` | `agreeing` | judgement | bool: every stratum has the pooled sign |
| `p_heterogeneity` | `heterogeneity` | judgement | p-value of Cochran's Q; description says p-value |

### `causal/identification/certified.py` `SubgroupGate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `min_rows` | `rows` | judgement | count rule; read by `benchmarks/qualification/f4_measurements.json`, `benchmarks/qualification/screen_measurements.json` |

### `causal/identification/did.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `n_never` | `untreated` | judgement | never-treated groups |
| `pretrend_p` | `pretrend` | judgement | p-value of the pre-trend test; read by `benchmarks/qualification/f10_certify.py` |
| `max_pre_change` | `drift` | judgement | largest pre-period change |
| `mean_horizon` | `horizon` | clear |  |

### `causal/identification/iv.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `wald_low` | `wald.low` | clear | rule 2 |
| `wald_high` | `wald.high` | clear | rule 2 |
| `first_stage` | `stage` | judgement | first-stage F; `first` alone is unclear |
| `f_stat` | `fstat` | judgement | F statistic; the symbol readers search for |
| `ar_kind` | `ar.kind` | clear | rule 2 Anderson-Rubin |
| `ar_low` | `ar.low` | clear | rule 2 |
| `ar_high` | `ar.high` | clear | rule 2 |

### `causal/identification/rd.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `bias_corrected` | `corrected` | clear | read by `benchmarks/qualification/f10_certify.py` |
| `n_left` | `counts.left` | judgement | rule 2 |
| `n_right` | `counts.right` | judgement | rule 2 |
| `density_p` | `density` | judgement | p-value of the McCrary density test; read by `benchmarks/qualification/f10_certify.py` |

### `causal/identification/select.py` `Verdict`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `missing_assumptions` | `missing.assumptions` | clear | rule 2 |
| `missing_design` | `missing.design` | clear | rule 2 |

### `causal/identification/select.py` `Plan`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `chartered_order` | `chartered` | clear | bool |

### `causal/identification/sensitivity.py` `Sensitivity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `rv_alpha` | `rvalpha` | judgement | robustness value at alpha (Cinelli-Hazlett `RV_alpha`); `rv` is already a field |

### `causal/identification/synth.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `pre_rmspe` | `rmspe.pre` | clear | rule 2 |
| `post_rmspe` | `rmspe.post` | clear | rule 2 |
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |
| `min_p` | `floor` | judgement | smallest attainable permutation p-value |
| `placebo_ratios` | `placebos` | clear |  |

### `decision/constraints/satisfaction.py` `Satisfaction`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_gap` | `gap` | clear | shipped; read by `benchmarks/evidence/reading.json`, `benchmarks/evidence/reading.py`, `benchmarks/qualification/f11_certify.py` |
| `point_gap` | `estimate` | judgement | point estimate of the gap |
| `upper_bound` | `upper` | clear | read by `benchmarks/qualification/f11_certify.py` |
| `small_groups` | `small` | judgement | groups below the minimum size |

### `decision/netbenefit.py` `Benefit`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `treat_all` | `everyone` | judgement | net benefit of treat-all; `treat` alone is a verb |
| `useful_range` | `useful` | clear |  |

### `decision/ope.py` `Estimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `ess_ratio` | `ess` | clear | shipped `ess_floor -> ess`; read by `benchmarks/qualification/f11_certify.py` |
| `clipped_share` | `truncation` | judgement | `clipped` is already a field |

### `decision/rollout.py` `Decision`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `log_e` | `evalues` | judgement | log e-values per hypothesis |
| `lower_bound` | `lower` | clear | read by `benchmarks/qualification/loop_certify.py`; listed in `scripts/justified_*` |
| `challenger_units` | `challenger` | clear |  |

### `decision/threshold.py` `Thresholding`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `expected_cost` | `cost` | clear | read by `benchmarks/qualification/f11_certify.py` |
| `cost_interval` | `interval` | clear |  |
| `stable_range` | `stable` | clear |  |

## F3 contracts: capabilities, data profiles, trials, modalities, observability, performance

### `contracts/capabilities/declarations.py` `Declaration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_family` | `family` | clear |  |
| `required_extras` | `extras` | clear | shipped `extra_inputs -> extras` is a different concept; here pip extras |
| `failure_modes` | `failures` | clear |  |
| `evidence_links` | `links` | clear | listed in `scripts/justified_*` |

### `contracts/capabilities/declarations.py` `Coordinate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_family` | `family` | clear |  |

### `contracts/capabilities/declarations.py` `Resources`

**Hash, signature or chain:** none. Kubernetes-like but scmle's own schema, renamed toward the Kubernetes words (`cpu`, `memory`), as `deploy.contract.Resources` was.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `cpu_cores` | `cpu` | clear | Kubernetes shape (shipped `requests/limits.cpu`) |
| `memory_gb` | `memory` | clear | unit to description |
| `disk_gb` | `disk` | clear |  |
| `gpu_required` | `gpu` | clear | bool; read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml` |
| `network_required` | `network` | clear | bool |
| `max_rows` | `rows` | clear | read by `benchmarks/datasets.py` |

### `contracts/capabilities/declarations.py` `Capability`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `required_extras` | `extras` | clear |  |
| `failure_modes` | `failures` | clear |  |
| `evidence_links` | `links` | clear | listed in `scripts/justified_*` |

### `contracts/data/profiles.py` `Blueprint`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `extra_inputs` | `extras` | clear | shipped |
| `high_cardinality` | `cardinal` | judgement | columns with high cardinality; alternative `wide` |
| `group_column` | `group` | clear | shipped; read by `benchmarks/evidence/faults.py`, `examples/temporal_validation.py`, `gates.toml`; named in 4 doc/website pages |
| `time_column` | `time` | clear | shipped; read by `benchmarks/datasets.py`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` +3; named in 3 doc/website pages |
| `weight_column` | `weight` | clear | named in 1 doc/website page |
| `event_column` | `event` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `ordinal_levels` | `levels` | clear |  |
| `query_column` | `query` | clear | read by `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml` |
| `target_columns` | `targets` | clear |  |
| `value_column` | `value` | clear |  |
| `treatment_column` | `treatment` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `binary_outcome` | `binary` | clear |  |
| `text_encoding` | `encoding` | clear | read by `benchmarks/real_tasks.py` |
| `embedding_model` | `embedder` | judgement | `model` would read as the predictive model |
| `informative_missing` | `informative` | clear |  |

### `contracts/data/profiles.py` `Portrait`

**Hash, signature or chain:** none found; nested in the profile record.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `column_statistics` | `columns` | judgement | per-column statistics |
| `quality_findings` | `findings.quality` | clear | rule 2 shared suffix, as `digests.*`; read by `benchmarks/run_benchmarks.py` |
| `risk_findings` | `findings.risk` | clear | rule 2; read by `benchmarks/reliability.py`, `benchmarks/run_benchmarks.py` |
| `target_summary` | `target` | clear |  |
| `feature_plan` | `plan` | judgement | holds a `Blueprint`; `benchmarks/evidence/faults.py` reads `feature_plan`; read by `benchmarks/evidence/faults.py` |
| `dataset_statistics` | `statistics` | clear |  |
| `quality_evidence` | `evidence` | clear |  |

### `contracts/data/profiles.py` `Curation`

**Hash, signature or chain:** integrity: `curation_report.json` is in the trail `RUN_FILES`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_rows` | `rows.source` | judgement | rule 2 (rows of the source vs profiled); read by `benchmarks/qualification/inject.py`; named in 1 doc/website page |
| `profiled_rows` | `rows.profiled` | judgement | rule 2; named in 1 doc/website page |
| `read_seconds` | `read` | judgement | unit to description |
| `cleaning_notes` | `notes` | clear |  |
| `quality_findings` | `findings.quality` | clear | rule 2; read by `benchmarks/run_benchmarks.py` |
| `risk_findings` | `findings.risk` | clear | rule 2; read by `benchmarks/reliability.py`, `benchmarks/run_benchmarks.py` |
| `feature_columns` | `features` | clear |  |
| `dropped_columns` | dropped | clear |  |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `contracts/data/profiles.py` `Datasheet`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_id` | `dataset` | judgement | reference to the dataset the sheet describes (role rule) |
| `snapshot_id` | `snapshot` | clear | shipped; named in 3 doc/website pages |
| `intended_use` | `use` | judgement | model-card/datasheet term; `purpose` is the charter's word for a prediction; read by `benchmarks/qualification/corpora.json`, `benchmarks/qualification/corpora.py`; named in 2 doc/website pages |
| `out_of_scope` | `excluded` | judgement | out-of-scope uses; named in 1 doc/website page |
| `feature_summary` | `features` | clear |  |
| `quality_findings` | `findings.quality` | clear | rule 2; read by `benchmarks/run_benchmarks.py` |
| `risk_findings` | `findings.risk` | clear | rule 2; read by `benchmarks/reliability.py`, `benchmarks/run_benchmarks.py` |
| `review_status` | `review` | clear | named in 1 doc/website page |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |
| `generated_at` | `generated` | clear | time |

### `contracts/experiments.py` `Trial`

**Hash, signature or chain:** none on keys. External tool: `storage/mlflow_store.py` logs `trial_id` (tag `scmle.trial_id`), `score_std` and `fit_seconds` as MLflow metric names; keep those MLflow names as literals so saved MLflow queries keep working.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `trial_id` | `identifier` | clear | own id; read by `benchmarks/evidence/budget.py`, `benchmarks/sota/diagnostics.py`, `benchmarks/statistics/null_selection.py` |
| `model_name` | `model` | clear | read by `benchmarks/evidence/budget.py`, `benchmarks/qualification/f11_certify.py`, `benchmarks/reliability.py`, `benchmarks/sota/diagnostics.py` +4; named in 4 doc/website pages |
| `score_mean` | `score` | judgement | the mean is the score; `score_std` becomes `deviation`; read by `benchmarks/evidence/budget.py`, `benchmarks/statistics/null_selection.py`, `examples/quickstart.py`; named in 4 doc/website pages |
| `score_std` | `deviation` | judgement | standard deviation of the fold scores; read by `benchmarks/statistics/null_selection.py`; named in 3 doc/website pages |
| `fold_scores` | `folds` | clear | read by `benchmarks/statistics/null_selection.py` |
| `fit_seconds` | `fit` | judgement | unit to description; read by `benchmarks/sota/diagnostics.py` |
| `observed_access` | `access` | clear |  |
| `evaluation_config` | `evaluation` | clear |  |
| `train_scores` | `training` | judgement | training-fold scores |

### `contracts/modalities.py` `Proof`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `evidence_links` | `links` | clear | listed in `scripts/justified_*` |

### `contracts/modalities.py` `Declaration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `stage_evidence` | `evidence` | clear | shipped |
| `required_extras` | `extras` | clear |  |
| `failure_modes` | `failures` | clear |  |

### `contracts/observability.py` `Inference`

**Hash, signature or chain:** none. The serving request id stays `request_id` on the wire (D6).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `request_id` | `request` | judgement | reference to the serving request; the serving schema (D6) keeps `request_id` on the wire; named in 4 doc/website pages |
| `run_id` | `run` | clear | reference; read by `scripts/keys.py`, `scripts/trace_model.py`; named in 3 doc/website pages; listed in `scripts/justified_*` |
| `model_fingerprint` | `digests.model` | clear |  |
| `latency_ms` | `latency` | clear | unit to description |
| `input_fingerprint` | `digests.payload` | judgement | hash of the request or sample; `input` is a builtin; named in 2 doc/website pages |
| `error_category` | `error` | clear |  |
| `redacted_fields` | `redacted` | clear |  |

### `contracts/observability.py` `Requirements`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `retention_days` | `retention` | clear | shipped `retention_period -> retention` |
| `required_signals` | `signals` | clear |  |
| `redacted_fields` | `redacted` | clear |  |
| `alert_thresholds` | `thresholds` | clear |  |

### `contracts/performance.py` `Comparison`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `baseline_run_count` | `baselines` | judgement | count of baseline runs |
| `current_run_id` | `run` | clear | reference |
| `relative_regressions` | `regressions` | clear |  |

### `contracts/performance.py` `Baseline`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `reference_runs` | `runs` | clear |  |
| `max_relative_regression` | `regression` | clear |  |

### `contracts/performance.py` `Budget`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_seconds` | `seconds` | clear | shipped; read by `benchmarks/check_regression.py` |
| `max_peak_memory_gb` | `memory` | clear | shipped `peak_memory_gb -> memory`; read by `benchmarks/check_regression.py` |

## F4 data, modalities and readers

### `data/modalities/audio/metadata.py` `Transcript`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `provider_version` | `version` | judgement | no other `version` on the record |

### `data/modalities/curation.py` `Curation`

**Hash, signature or chain:** check: nested in the HMAC-signed modality lifecycle `Curation` (approved file, R6); if so, verify before migration.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear | shipped; read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `quality_findings` | `findings.quality` | clear | rule 2; read by `benchmarks/run_benchmarks.py` |
| `risk_findings` | `findings.risk` | clear | rule 2; read by `benchmarks/reliability.py`, `benchmarks/run_benchmarks.py` |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `data/modalities/curation.py` `Datasheet`

**Hash, signature or chain:** check: as `Curation`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear | shipped; read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `intended_use` | `use` | judgement | as on the tabular `Datasheet`; read by `benchmarks/qualification/corpora.json`, `benchmarks/qualification/corpora.py`; named in 2 doc/website pages |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `data/modalities/document/elements.py` `Citation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `document_id` | `document` | clear | reference; named in 1 doc/website page |
| `source_uri` | `uri` | clear | shipped |
| `source_digest` | `digests.source` | clear | named in 1 doc/website page |
| `page_number` | `page` | clear |  |

### `data/modalities/document/elements.py` `Layout`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `provider_version` | `version` | judgement | as on `Transcript` |
| `ocr_confidence` | `confidence` | clear |  |
| `source_digest` | `digests.source` | clear | named in 1 doc/website page |

### `data/modalities/document/report.py` `Curation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear | shipped; read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `document_count` | `documents` | clear |  |
| `duplicate_groups` | `duplicates` | clear |  |
| `language_counts` | `counts.languages` | judgement | rule 2 over the `*_counts` maps |
| `format_counts` | `counts.formats` | judgement | rule 2; `format` is a builtin |
| `label_counts` | `counts.labels` | judgement | rule 2 |
| `quality_findings` | `findings.quality` | clear | rule 2; read by `benchmarks/run_benchmarks.py` |
| `risk_findings` | `findings.risk` | clear | rule 2; read by `benchmarks/reliability.py`, `benchmarks/run_benchmarks.py` |
| `max_characters` | `characters` | clear |  |
| `max_tokens` | `tokens` | clear |  |
| `layout_coverage` | `layout.coverage` | judgement | rule 2 |
| `layout_providers` | `layout.providers` | judgement | rule 2 |
| `layout_element_count` | `layout.elements` | judgement | rule 2 |
| `table_element_count` | `tables` | clear |  |
| `ocr_confidence_min` | `ocr.low` | judgement | rule 2; `low`/`high` follow the interval fields |
| `ocr_confidence_max` | `ocr.high` | judgement | rule 2 |
| `sensitive_match_counts` | `counts.sensitive` | judgement | rule 2 |
| `source_traceability_coverage` | `traceability` | clear | named in 1 doc/website page |
| `citation_count` | `citations` | clear |  |

### `data/modalities/geospatial/evidence.py` `Match`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `left_feature_id` | `left` | clear | reference by side |
| `right_feature_id` | `right` | clear |  |

### `data/modalities/geospatial/evidence.py` `Join`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `left_dataset_hash` | `digests.left` | clear |  |
| `right_dataset_hash` | `digests.right` | clear |  |
| `predicate_name` | `predicate` | clear | named in 1 doc/website page |
| `left_feature_count` | `features.left` | judgement | rule 2 |
| `right_feature_count` | `features.right` | judgement | rule 2 |
| `comparison_count` | `comparisons` | clear |  |
| `match_count` | `matched` | judgement | `matches` is already a field (the list) |
| `unmatched_left_count` | `unmatched.left` | judgement | rule 2 |
| `unmatched_right_count` | `unmatched.right` | judgement | rule 2 |
| `comparison_limit` | `limits.comparisons` | judgement | rule 2, Kubernetes-like `limits`; named in 1 doc/website page |
| `match_limit` | `limits.matches` | judgement | rule 2 |

### `data/modalities/geospatial/evidence.py` `Provenance`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_dataset_hash` | `digests.source` | clear |  |
| `target_dataset_hash` | `digests.target` | clear |  |
| `source_crs` | `crs.source` | clear | rule 2 |
| `target_crs` | `crs.target` | clear | rule 2; named in 1 doc/website page |
| `transformer_name` | `transformer` | clear | named in 1 doc/website page |
| `feature_count` | `features` | clear |  |

### `data/modalities/geospatial/evidence.py` `Leakage`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `block_size` | `block` | judgement | spatial block edge length; unit to description; read by `benchmarks/qualification/simulate.py`; named in 2 doc/website pages; listed in `scripts/justified_*` |
| `feature_count` | `features` | clear |  |
| `feature_block_counts` | `blocks` | judgement | per-feature block counts |
| `crossing_feature_ids` | `crossing` | clear |  |
| `truncated_feature_ids` | `truncated` | clear |  |
| `max_blocks_per_feature` | `spread` | judgement | most blocks one feature spans |

### `data/modalities/geospatial/evidence.py` `Profile`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `feature_count` | `features` | clear |  |
| `geometry_types` | `geometries` | clear |  |
| `content_hash` | `digests.content` | clear | shipped; read by `benchmarks/evidence/guarantees.json`, `benchmarks/evidence/guarantees.py`; named in 2 doc/website pages; listed in `scripts/justified_*` |

### `data/modalities/geospatial/evidence.py` `Autocorrelation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `feature_count` | `features` | clear |  |
| `neighbor_count` | `neighbors` | clear |  |
| `edge_count` | `edges` | clear |  |
| `permutation_count` | `permutations` | clear |  |
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |

### `data/modalities/graph/evidence.py` `Degrees`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `node_count` | `nodes` | clear |  |
| `isolated_node_count` | `isolated` | clear |  |
| `labeled_node_count` | `labeled` | clear |  |
| `feature_dimension` | `dimension` | clear |  |
| `degree_min` | `degree.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `degree_max` | `degree.high` | judgement | rule 2 |
| `degree_mean` | `degree.mean` | judgement | rule 2 |

### `data/modalities/graph/evidence.py` `Connectivity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `edge_count` | `edges` | clear |  |
| `duplicate_edge_count` | `duplicates` | clear |  |
| `self_loop_count` | `loops` | clear |  |
| `weight_min` | `weight.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `weight_max` | `weight.high` | judgement | rule 2 |
| `weight_mean` | `weight.mean` | judgement | rule 2 |

### `data/modalities/graph/evidence.py` `Profile`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `graph_identity` | `digests.graph` | clear | shipped `graph_fingerprint -> digests.graph` |
| `component_count` | `components` | clear |  |

### `data/modalities/image/evidence.py` `Profile`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_count` | `samples` | judgement | images in the dataset; precedent `sample_count -> samples` |
| `profiled_count` | `profiled` | clear |  |
| `profiled_bytes` | `size` | judgement | `bytes` is a builtin |
| `unique_content_count` | `unique` | clear |  |
| `duplicate_count` | `duplicates` | clear |  |
| `width_min` | `width.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `width_max` | `width.high` | judgement | rule 2 |
| `width_mean` | `width.mean` | judgement | rule 2 |
| `height_min` | `height.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `height_max` | `height.high` | judgement | rule 2 |
| `height_mean` | `height.mean` | judgement | rule 2 |
| `mean_pixel` | `pixel.mean` | judgement | rule 2 |
| `pixel_std` | `pixel.std` | judgement | rule 2; `std` as with `contrast.se` |

### `data/modalities/image/sample.py` `Augmentation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `parent_source` | `parent` | clear | named in 1 doc/website page |

### `data/modalities/image/sample.py` `Sample`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `encoded_bytes` | `encoded` | clear | named in 1 doc/website page |
| `file_hash` | `digests.file` | clear |  |
| `content_hash` | `digests.content` | clear | shipped; read by `benchmarks/evidence/guarantees.json`, `benchmarks/evidence/guarantees.py`; named in 2 doc/website pages; listed in `scripts/justified_*` |
| `byte_size` | `size` | clear |  |
| `group_id` | `group` | clear | reference; named in 2 doc/website pages |
| `exif_tags` | `exif` | clear | named in 1 doc/website page |
| `sensitive_metadata` | `sensitive` | clear | shipped `sensitive_fields -> sensitive`; named in 1 doc/website page |

### `data/profiling/missingness.py` `Finding`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `missing_rate` | `missing` | clear | rule 5 with `Reference` |
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |

### `data/readers/incremental/evidence.py` `Ack`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear | shipped; named in 1 doc/website page |
| `accepted_event_ids` | `accepted` | clear |  |
| `duplicate_event_ids` | `duplicates` | clear |  |

### `data/readers/incremental/evidence.py` `Consumption`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear | shipped; named in 1 doc/website page |
| `consumer_group` | `consumer` | clear | shipped; named in 1 doc/website page |
| `acknowledged_event_ids` | `acknowledged` | clear |  |

### `data/readers/registry.py` `Compatibility`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `previous_snapshot_id` | `snapshots.previous` | judgement | rule 2 |
| `current_snapshot_id` | `snapshots.current` | judgement | rule 2 |

### `data/reference.py` `Reference`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `missing_rate` | `missing` | clear |  |

### `data/splitting/splitters/partitions.py` `Manifest`

**Hash, signature or chain:** none on keys: `fingerprint()` hashes the values (a `repr` tuple), so a rename keeps the split fingerprint.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `train_ids` | `training` | judgement | row indices of the training set; `train` is a verb; read by `benchmarks/real_tasks.py`, `benchmarks/reference.py` |
| `test_ids` | `test` | clear | read by `benchmarks/real_tasks.py`, `benchmarks/reference.py` |

### `data/store/processing.py` `Processing`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `duplicate_objects` | `duplicates` | clear |  |
| `duplicate_rows` | `rows.dropped` | judgement | rows dropped as duplicates; shipped `duplicate_rows -> rows` is taken by the nested `rows` here (rule 5 exception) |
| `rows_out` | `rows.used` | clear | rule 5 with `Assessment` |

### `data/store/quality.py` `Finding`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `row_level` | `granular` | judgement | bool: the rule is checked per row |

### `data/store/quality.py` `Assessment`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `snapshot_id` | `snapshot` | clear | shipped; named in 3 doc/website pages |
| `rows_in` | `rows.received` | clear | precedent |
| `rows_out` | `rows.used` | clear | precedent |

### `data/store/snapshot.py` `SnapshotRecord`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `snapshot_id` | `identifier` | clear | own id; named in 3 doc/website pages |
| `schema_version` | keep `schema_version` | judgement | here it is the data schema's version (a domain value, str), not the record's; consider `layout` with the version inside; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |
| `schema_digest` | `digests.schema` | clear | shipped `schema_hash -> digests.schema`; named in 2 doc/website pages |
| `schema_matches` | `conforms` | clear | bool |
| `read_at` | `read` | clear | time |
| `age_seconds` | `age` | clear |  |
| `max_age_seconds` | `staleness` | judgement | `freshness` is already a field (the verdict); oldest age accepted; named in 2 doc/website pages |

## F5 evaluation, explainability, models, preparation

### `evaluation/bias_variance.py` `Decomposition`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `bias_plus_noise` | `confounded` | judgement | bias and noise not separable here; description gives the sum |
| `variance_share` | `share` | clear |  |

### `evaluation/criteria.py` `Criterion`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `higher_is_better` | `direction` | judgement | as approved for `Guardrail.higher_is_worse`; bool to 'higher'/'lower' needs change/revert; read by `benchmarks/real_tasks.py`, `benchmarks/results_real_tasks.json` |

### `evaluation/fit_health.py` `Health`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `train_gain` | `gains.training` | judgement | rule 2 |
| `validation_gain` | `gains.validation` | judgement | rule 2 |
| `noise_share` | `noise` | clear |  |

### `evaluation/learning_curve.py` `Curve`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `last_gain` | `gains.last` | judgement | rule 2 |
| `total_gain` | `gains.total` | judgement | rule 2 |

### `evaluation/longitudinal/declaration.py` `Estimand`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `subject_identity` | `subject` | clear | column name of the subject id; named in 1 doc/website page |
| `time_column` | `time` | clear | shipped; read by `benchmarks/datasets.py`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` +3; named in 3 doc/website pages |
| `treatment_column` | `treatment` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |

### `evaluation/longitudinal/declaration.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confidence_level` | `confidence` | clear | read by `benchmarks/qualification/make_oracles.py`; named in 1 doc/website page |
| `propensity_clip` | `clip` | clear |  |
| `max_iterations` | `iterations` | clear |  |
| `minimum_rows_per_period` | `minimums.period` | judgement | rule 2 over the three minimums |
| `minimum_rows_per_arm` | `minimums.arm` | judgement | rule 2 |
| `minimum_effective_sample_size` | `minimums.ess` | judgement | rule 2; `ess` as shipped |
| `reference_tolerance` | `reference` | judgement | `tolerance` is already a field |

### `evaluation/longitudinal/declaration.py` `PeriodATE`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `standard_error` | `se` | clear | precedent `contrast.se` |
| `treated_rows` | `treated` | clear | `rows` is already a field (the total) |
| `control_rows` | `control` | clear |  |
| `propensity_min` | `propensity.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `propensity_max` | `propensity.high` | judgement | rule 2 |
| `fraction_clipped` | `clipped` | clear |  |
| `effective_sample_size_treated` | `ess.treated` | judgement | rule 2 |
| `effective_sample_size_control` | `ess.control` | judgement | rule 2 |

### `evaluation/mitigation.py` `Mitigation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `gap_before` | `gap.before` | clear | rule 2 |
| `gap_after` | `gap.after` | clear | rule 2 |
| `accuracy_before` | `accuracy.before` | clear | rule 2 |
| `accuracy_after` | `accuracy.after` | clear | rule 2 |

### `evaluation/nested.py` `Scores`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `outer_scores` | `outer` | clear |  |
| `inner_scores` | `inner` | clear |  |

### `evaluation/parameter_estimation/config.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confidence_level` | `confidence` | clear | read by `benchmarks/qualification/make_oracles.py`; named in 1 doc/website page |
| `cluster_name` | `cluster` | clear | named in 1 doc/website page |
| `bootstrap_replicates` | `replicates` | clear |  |
| `max_iterations` | `iterations` | clear |  |
| `reference_tolerance` | `reference` | judgement | `tolerance` is already a field |
| `treatment_position` | `treatment` | clear | named in 1 doc/website page |
| `propensity_clip` | `clip` | clear |  |
| `causal_assumptions` | `assumptions.causal` | clear | rule 2 |
| `continuous_treatment_assumptions` | `assumptions.continuous` | clear | rule 2; named in 1 doc/website page |
| `continuous_weight_cap` | `cap` | clear | named in 1 doc/website page |
| `hierarchical_assumptions` | `assumptions.hierarchical` | clear | rule 2 |
| `cross_fitting_folds` | `folds` | clear | named in 1 doc/website page |
| `hierarchical_method` | `hierarchy` | judgement |  |
| `reml_variance_bounds` | `bounds` | clear |  |
| `random_slope_position` | `slope` | clear | named in 1 doc/website page |

### `evaluation/parameter_estimation/declaration.py` `Estimand`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `feature_names` | `features` | clear | read by `benchmarks/qualification/f5_corpora.py`; named in 2 doc/website pages |

### `evaluation/parameter_estimation/declaration.py` `ParameterEstimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `standard_error` | `se` | clear |  |
| `p_value` | keep `p_value` | clear | kept; read by `benchmarks/qualification/f10_certify.py`, `benchmarks/qualification/f4_certify.py`, `benchmarks/qualification/f6_certify.py`, `benchmarks/qualification/framing_certify.py` +4 |

### `evaluation/release/finding.py` `Tally`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `blocking_failures` | `blockers` | judgement | `blocking` is already a field |

### `evaluation/release/verdict.py` `Scorecard`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `policy_schema_version` | `policy` | judgement | version of the policy record it applied |
| `total_findings` | `findings.total` | judgement | rule 2 |
| `passed_findings` | `findings.passed` | judgement | rule 2 |
| `failed_findings` | `findings.failed` | judgement | rule 2 |
| `blocking_findings` | `findings.blocking` | judgement | rule 2 |
| `blocking_failures` | `blockers` | clear | shipped `release_blockers -> blockers` |
| `non_blocking_failures` | `warnings` | judgement | failures that do not block |
| `counts_by_kind` | `kinds` | clear |  |

### `evaluation/release/verdict.py` `Verdict`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `policy_schema_version` | `policy` | judgement | as on `Scorecard` |
| `blocking_reasons` | `blockers` | judgement | reasons; `blockers` keeps one concept across the release records |

### `evaluation/resources.py` `Usage`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_mb` | `size` | judgement | unit to description |
| `p95_latency_ms` | `latency` | judgement | p95 and unit to description; named in 3 doc/website pages |
| `rows_timed` | `timed` | clear |  |

### `evaluation/sequential/declaration.py` `Estimand`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `subject_identity` | `subject` | clear | named in 1 doc/website page |
| `time_column` | `time` | clear | shipped; read by `benchmarks/datasets.py`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` +3; named in 3 doc/website pages |
| `treatment_column` | `treatment` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `baseline_covariates` | `covariates.baseline` | clear | rule 2; named in 1 doc/website page |
| `time_varying_covariates` | `covariates.varying` | clear | rule 2; named in 1 doc/website page |
| `target_treatment` | `regimes.target` | judgement | rule 2 |
| `comparator_treatment` | `regimes.comparator` | judgement | rule 2 |

### `evaluation/sequential/declaration.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confidence_level` | `confidence` | clear | read by `benchmarks/qualification/make_oracles.py`; named in 1 doc/website page |
| `propensity_clip` | `clip` | clear |  |
| `maximum_weight` | `weight` | clear | named in 1 doc/website page |
| `max_iterations` | `iterations` | clear |  |
| `minimum_subjects` | `minimums.subjects` | judgement | rule 2 |
| `minimum_arm_rows` | `minimums.arm` | judgement | rule 2 |
| `minimum_effective_sample_size` | `minimums.ess` | judgement | rule 2 |
| `reference_tolerance` | `reference` | judgement | `tolerance` is a field |

### `evaluation/sequential/report.py` `PeriodDiagnostics`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `treated_rows` | `treated` | clear | `rows` is already a field |
| `control_rows` | `control` | clear |  |
| `denominator_propensity_min` | `denominator.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `denominator_propensity_max` | `denominator.high` | judgement | rule 2 |
| `numerator_propensity_min` | `numerator.low` | judgement | rule 2; `low`/`high` as shipped `t_lo/t_hi`, `min`/`max` are builtins |
| `numerator_propensity_max` | `numerator.high` | judgement | rule 2 |
| `fraction_weight_truncated` | `truncated` | clear |  |
| `maximum_untruncated_weight` | `untruncated` | clear |  |
| `maximum_weight` | `weight` | clear | rule 5 with the sequential `Config`; named in 1 doc/website page |
| `effective_sample_size` | `ess` | clear |  |

### `evaluation/sequential/report.py` `RegimeEstimate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `standard_error` | `se` | clear |  |
| `weight_sum` | `weights` | clear |  |
| `effective_sample_size` | `ess` | clear |  |

### `evaluation/uplift.py` `Propensity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `treated_share` | `treated` | clear | read by `benchmarks/qualification/f11_certify.py` |
| `balance_p_value` | `balance` | judgement | p-value of the balance test |

### `explainability/quality.py` `Thresholds`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `stability_minimum` | `stability` | clear |  |
| `fidelity_minimum` | `fidelity` | clear |  |

### `explainability/quality.py` `Evaluation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `stability_score` | `stability` | clear |  |
| `fidelity_score` | `fidelity` | clear |  |

### `explainability/quality.py` `Truth`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `expected_features` | `expected` | clear |  |
| `minimum_overlap` | `overlap` | clear |  |

### `explainability/quality.py` `Comparison`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_id` | `sample` | clear | reference; named in 1 doc/website page |
| `expected_features` | `expected` | clear |  |
| `observed_features` | `observed` | clear |  |
| `overlap_score` | `agreement` | judgement | `minimum_overlap -> overlap` would clash |
| `minimum_overlap` | `overlap` | clear |  |

### `explainability/quality.py` `Suite`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | named in 1 doc/website page; listed in `scripts/justified_*` |
| `reference_count` | `references` | clear |  |

### `models/deeplearning/contracts.py` `Checkpoint`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |
| `trusted_local_storage` | `trusted` | clear |  |
| `atomic_replace` | `atomic` | clear |  |

### `models/deeplearning/contracts.py` `Contract`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `input_rank` | `rank` | clear |  |
| `input_dtype` | `dtype` | judgement | numpy term |

### `models/deeplearning/contracts.py` `Contribution`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `feature_count` | `features` | clear |  |

### `models/deeplearning/contracts.py` `Boundary`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_family` | `family` | clear |  |
| `required_extras` | `extras` | clear |  |

### `models/documents/records.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_features` | keep `max_features` | clear | D6: TfidfVectorizer keyword argument |
| `ngram_range` | keep `ngram_range` | clear | D6 |
| `min_df` | keep `min_df` | clear | D6 |
| `max_iter` | keep `max_iter` | clear | D6; read by `benchmarks/evidence/quality.json`, `benchmarks/evidence/quality.py`, `benchmarks/qualification/standins.py` |
| `random_state` | keep `random_state` | clear | D6; read by `benchmarks/datasets.py`, `benchmarks/evidence/leakage.py`, `benchmarks/evidence/quality.json`, `benchmarks/evidence/quality.py` +7; named in 3 doc/website pages |

### `models/documents/records.py` `Evaluation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `macro_f1` | keep `macro_f1` | judgement | metric name, a value in the leaderboards and benchmarks |
| `log_loss` | keep `log_loss` | judgement | metric name (sklearn `log_loss`); read by `benchmarks/baseline.json`, `benchmarks/check_regression.py`, `benchmarks/datasets.py`, `benchmarks/evidence/budget.json` +11; named in 10 doc/website pages |

### `models/documents/records.py` `Explanation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_digest` | `digests.model` | clear | shipped; named in 1 doc/website page |
| `input_hash` | `digests.payload` | judgement | hash of the request or sample; `input` is a builtin |

### `models/documents/records.py` `Package`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `models/documents/records.py` `Drift`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `reference_hash` | `digests.reference` | clear |  |
| `observed_hash` | `digests.observed` | clear | shipped `observed_dataset_hash -> digests.observed` |
| `language_distance` | `language` | clear |  |
| `mean_character_delta` | `characters` | judgement | mean change in characters per document |
| `duplicate_rate` | `duplicates` | clear |  |

### `models/images/records.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `target_size` | `size` | clear | named in 1 doc/website page |
| `max_iter` | keep `max_iter` | clear | D6; read by `benchmarks/evidence/quality.json`, `benchmarks/evidence/quality.py`, `benchmarks/qualification/standins.py` |
| `random_state` | keep `random_state` | clear | D6; read by `benchmarks/datasets.py`, `benchmarks/evidence/leakage.py`, `benchmarks/evidence/quality.json`, `benchmarks/evidence/quality.py` +7; named in 3 doc/website pages |

### `models/images/records.py` `Evaluation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | named in 1 doc/website page; listed in `scripts/justified_*` |
| `macro_f1` | keep `macro_f1` | judgement | metric name |
| `log_loss` | keep `log_loss` | judgement | metric name; read by `benchmarks/baseline.json`, `benchmarks/check_regression.py`, `benchmarks/datasets.py`, `benchmarks/evidence/budget.json` +11; named in 10 doc/website pages |

### `models/images/records.py` `Explanation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_digest` | `digests.model` | clear | named in 1 doc/website page |
| `input_hash` | `digests.payload` | judgement | hash of the request or sample; `input` is a builtin |

### `models/images/records.py` `Package`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `models/images/records.py` `Drift`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `reference_hash` | `digests.reference` | clear |  |
| `observed_hash` | `digests.observed` | clear |  |
| `mean_pixel_distance` | `pixels` | judgement | mean pixel distance |
| `duplicate_rate` | `duplicates` | clear |  |

### `preparation/pseudo_labeling.py` `Outcome`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `pseudo_rows` | `pseudo` | judgement | count of pseudo-labelled rows |

## F6 governance, deploy, monitoring, operations, inference, runners, workflow, artifacts, api, pipeline

### `api/non_tabular.py` `Scope`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `decoder_policy` | `decoder` | judgement | how outputs are decoded; `policy` alone is too generic beside `status` |
| `model_family` | `family` | clear |  |

### `artifacts/bundle/provenance.py` `Manifest`

**Hash, signature or chain:** integrity: `model/model_manifest.json`, covered by the bundle HMAC over the raw bytes and listed in the trail `RUN_FILES`; verify before migrating. Also read back with `Manifest(**manifest)` (CORE-7), so it is not truly write-only and needs a `from_dict` with migration.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_name` | `model` | judgement | the selected model's name; `name` would read as the bundle's name; read by `benchmarks/evidence/budget.py`, `benchmarks/qualification/f11_certify.py`, `benchmarks/reliability.py`, `benchmarks/sota/diagnostics.py` +4; named in 4 doc/website pages |
| `model_version` | `version` | clear | shipped `model_version -> version`; read by `deploy/local/golden/model_spec.json`; named in 6 doc/website pages |
| `scmle_version` | `scmle` | judgement | sits beside `python`, `sklearn`, `pandas`, which already hold versions; read by `benchmarks/evidence/mutation.json` |
| `model_params` | `params` | clear |  |
| `decision_threshold` | `threshold` | clear | read by `benchmarks/evidence/guarantees.json`; named in 2 doc/website pages |

### `artifacts/claims_audit/verdict.py` `Verification`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_dir` | `directory` | judgement | a path, not a run id, so not `run`; read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/real_tasks.py`, `benchmarks/reference.py` +3; named in 1 doc/website page |

### `deploy/observation.py` `Observation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `image_digest` | `digests.image` | clear |  |
| `observed_at` | `observed` | clear | shipped; named in 4 doc/website pages; listed in `scripts/justified_*` |

### `deploy/parity.py` `Parity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_probability_error` | `error` | clear |  |

### `governance/escalation.py` `Threshold`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `r_star` | `target` | clear | shipped `r_star -> target`; read by `benchmarks/qualification/loop_certify.py`, `benchmarks/qualification/streams.py` |

### `governance/model_card.py` `Card`

**Hash, signature or chain:** integrity: written into `evaluation.json` (`model_card`), so covered by the evaluation file digests below.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_name` | `model` | clear | read by `benchmarks/evidence/budget.py`, `benchmarks/qualification/f11_certify.py`, `benchmarks/reliability.py`, `benchmarks/sota/diagnostics.py` +4; named in 4 doc/website pages |
| `model_version` | `version` | clear | shipped; read by `deploy/local/golden/model_spec.json`; named in 6 doc/website pages |
| `model_fingerprint` | `digests.model` | clear |  |
| `dataset_id` | `dataset` | clear | reference |
| `snapshot_id` | `snapshot` | clear | shipped; named in 3 doc/website pages |
| `intended_use` | `use` | judgement | as on `Datasheet`; read by `benchmarks/qualification/corpora.json`, `benchmarks/qualification/corpora.py`; named in 2 doc/website pages |
| `out_of_scope` | `excluded` | judgement | as on `Datasheet`; named in 1 doc/website page |
| `feature_names` | `features` | clear | read by `benchmarks/qualification/f5_corpora.py`; named in 2 doc/website pages |
| `evidence_artifacts` | `artifacts` | clear |  |
| `support_status` | `support` | clear | named in 1 doc/website page |
| `review_status` | `review` | clear | named in 1 doc/website page |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |
| `generated_at` | `generated` | clear |  |

### `governance/registry.py` `Sanction`

**Hash, signature or chain:** signature: HMAC over `preimage()`, which includes `content_id` and `approved_at`; verify on stored bytes before migration, or sign the v1 anchor.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `content_id` | `content` | clear | reference; `scripts/trace_model.py` reads `content_id`; read by `benchmarks/qualification/f11_certify.py`, `scripts/trace_model.py`; named in 4 doc/website pages; listed in `scripts/justified_*` |
| `approved_at` | `approved` | clear | shipped; read by `benchmarks/qualification/f11_certify.py`; named in 6 doc/website pages |

### `inference/evidence.py` `Link`

**Hash, signature or chain:** chain: each link digest is SHA-256 over a dict literal holding `bundle_digest`, `input_fingerprint`, `output_fingerprint`; keep those literals in the hashing code (anchor at v1), as the approved file did for `source_identity`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `event_id` | `event` | clear | reference; named in 1 doc/website page |
| `input_fingerprint` | `digests.payload` | judgement | hash of the request or sample; `input` is a builtin; named in 2 doc/website pages |
| `output_fingerprint` | `digests.prediction` | judgement | pairs with `digests.payload`; named in 1 doc/website page |
| `bundle_digest` | `digests.bundle` | clear | named in 1 doc/website page |
| `graph_digest` | `digests.graph` | clear | shipped |

### `monitoring/abtest.py` `Comparison`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `control_score` | `scores.control` | clear | rule 2 |
| `treatment_score` | `scores.treatment` | clear | rule 2 |
| `control_rows` | `rows.control` | clear | rule 2 |
| `treatment_rows` | `rows.treatment` | clear | rule 2 |

### `monitoring/alerts.py` `Alert`

**Hash, signature or chain:** identity: the alert id is SHA-256 of a dict literal holding `evidence_digest`; keep the literal in the hashing code.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `alert_id` | `identifier` | clear | own id |
| `evidence_digest` | `digests.evidence` | clear | shipped; named in 1 doc/website page |
| `created_at` | `created` | clear | shipped; named in 1 doc/website page |

### `monitoring/alerts.py` `Delivery`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `alert_id` | `alert` | clear | reference |
| `observed_at` | `observed` | clear | shipped; named in 4 doc/website pages; listed in `scripts/justified_*` |

### `monitoring/observability.py` `Evaluation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `observed_at` | `observed` | clear | shipped; named in 4 doc/website pages; listed in `scripts/justified_*` |
| `missing_signals` | `missing` | clear |  |
| `expired_metrics` | `expired` | clear |  |
| `future_metrics` | `future` | clear |  |
| `threshold_breaches` | `breaches` | clear |  |

### `monitoring/slo.py` `Slo`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `metric_name` | `metric` | clear | read by `benchmarks/reference.py`; named in 1 doc/website page |
| `window_days` | `window` | clear | unit to description; read by `benchmarks/qualification/ingest_naive.py`; named in 1 doc/website page |
| `minimum_samples` | `samples` | clear | named in 1 doc/website page |
| `alert_route` | `route` | clear | shipped; named in 1 doc/website page |

### `monitoring/slo.py` `Assessment`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `observed_at` | `observed` | clear | shipped; named in 4 doc/website pages; listed in `scripts/justified_*` |
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `in_window_count` | `windowed` | judgement | samples inside the window |
| `observed_maximum` | `maximum` | clear |  |
| `error_budget_remaining` | `remaining` | judgement | share of the error budget left |

### `operations/continuous/policies.py` `RetrainDecision`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `held_back` | `withheld` | clear |  |
| `escalation_id` | `escalation` | clear | shipped |
| `alarm_gates_retrain` | `retrain` | clear | shipped; named in 1 doc/website page |

### `operations/notify.py` `Delivery`

**Hash, signature or chain:** none. External standard: `idempotency_key` is sent as the HTTP `Idempotency-Key` header; the header name stays.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `http_status` | `code` | judgement | HTTP status code; `status` would read as delivery status |
| `idempotency_key` | `idempotency` | clear | HTTP `Idempotency-Key` header keeps its own name on the wire |

### `operations/recovery.py` `Measurement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `rto_seconds` | `rto` | clear | recovery time objective; unit to description |
| `rpo_lost` | `rpo` | clear | recovery point objective |

### `operations/recovery.py` `Outcome`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `fault_id` | `fault` | clear | reference |

### `operations/respond.py` `Response`

**Hash, signature or chain:** chain: the audit archive hashes a dict literal (`model_version`, `artifact_digest`), not these fields; `audit_head` is a chain head value.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `incident_id` | `incident` | clear | reference |
| `telemetry_digest` | `digests.telemetry` | clear |  |
| `audit_head` | `head` | clear |  |

### `pipeline/modality_lifecycle/containers.py` `Package`

**Hash, signature or chain:** integrity: `model_sha256` is the digest of the model file; the package manifest is checked against it.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_sha256` | `digests.model` | clear |  |
| `schema_version` | keep `schema_version` | clear | kept; read by `benchmarks/breadth/__init__.py`, `benchmarks/breadth/accelerated_training.json`, `benchmarks/breadth/association.json`, `benchmarks/breadth/audio.json` +22; named in 6 doc/website pages; listed in `scripts/justified_*` |

### `runners/base/job.py` `Job`

**Hash, signature or chain:** identity: `Job.digest()` is SHA-256 of `to_dict()`; `project_digest` is SHA-256 of the project (`Config`) dump, so Config renames change it too. Anchor both at v1.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_id` | `identifier` | judgement | own id: the job is the run; matches `RunManifest.run_id -> identifier`; read by `scripts/keys.py`, `scripts/trace_model.py`; named in 3 doc/website pages; listed in `scripts/justified_*` |
| `timeout_seconds` | `timeout` | clear | shipped |

### `runtime/retry.py` `Retries`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_attempts` | `attempts` | clear |  |
| `base_delay_seconds` | `delays.base` | clear | rule 2 |
| `max_delay_seconds` | `delays.cap` | judgement | rule 2; `max` as a leaf would shadow nothing but reads oddly beside `base` |

### `workflow/definition.py` `Step`

**Hash, signature or chain:** identity: nested in `Workflow.digest()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `depends_on` | `needs` | judgement | GitHub Actions word for step dependencies; `docs/ORCHESTRATION.md` names `depends_on`; named in 2 doc/website pages |
| `timeout_seconds` | `timeout` | clear | shipped |
| `cost_budget` | `budget` | clear |  |
| `concurrency_group` | `concurrency` | clear |  |
| `expires_seconds` | `expiry` | judgement | `expires` is a timestamp elsewhere (shipped `expires_at -> expires`); this is a duration |

### `workflow/definition.py` `Workflow`

**Hash, signature or chain:** identity: `Workflow.digest()` is SHA-256 of `to_dict()`, which nests every `Step`; anchor at v1.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_concurrent_runs` | `concurrency` | clear | shipped `max_concurrent_requests -> concurrency`; named in 2 doc/website pages |
| `cost_budget` | `budget` | clear |  |
| `group_limits` | `limits` | clear |  |
| `max_parallel` | `parallel` | clear | named in 2 doc/website pages |

## F7 Config and its sections (`contracts/tasks/`)

Every row also changes a `Project` keyword in `api/project.py` `Definition` and, where section 6 lists one, a CLI flag.

### `contracts/tasks/config.py` `Config`

**Hash, signature or chain:** identity: `Config.config_hash` (SHA-256 of the canonical config, first 16 hex) and `Job.project_digest` / `RunManifest` `digests.project` hash the Config dump; every section rename changes them. Anchor at v1 or accept new digests for new runs; stored `config.json` keeps its old digest.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `feature_graph` | `derivation` | judgement | holds a `graph.Derivation`; `features` would read as a column list; read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/mutation.json`, `examples/temporal_validation.py`; named in 3 doc/website pages; listed in `scripts/justified_*` |
| `leakage_policy` | `leakage` | clear | read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py` +11; named in 15 doc/website pages |
| `charter_path` | `charter` | clear | flag is already `--charter` |
| `ledger_rule` | `ledger` | clear | shipped |
| `confirmation_rule` | `confirmation` | clear | shipped |
| `confirmation_failure_policy` | `failure` | clear | shipped `failure_policy -> failure` |
| `leakage_attestations` | `attestations` | clear | read by `benchmarks/evidence/faults.py`, `gates.toml`; named in 2 doc/website pages |

### `contracts/tasks/sections.py` `Problem`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `success_criteria` | `criteria` | clear | named in 4 doc/website pages |

### `contracts/tasks/sections.py` `Dataset`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `id_columns` | `identifiers` | judgement | columns that identify rows, dropped from the features |
| `group_column` | `group` | clear | shipped; read by `benchmarks/evidence/faults.py`, `examples/temporal_validation.py`, `gates.toml`; named in 4 doc/website pages |
| `time_column` | `time` | clear | shipped; read by `benchmarks/datasets.py`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` +3; named in 3 doc/website pages |
| `time_as_feature` | `temporal` | judgement | bool: keep the time column as a feature; read by `benchmarks/datasets.py`, `benchmarks/run_benchmarks.py`; named in 2 doc/website pages |
| `excluded_columns` | `excluded` | clear |  |
| `unavailable_at_prediction` | `unavailable` | clear | named in 5 doc/website pages |
| `feature_delays` | `delays` | clear | named in 2 doc/website pages |
| `sensitive_columns` | `sensitive` | clear | shipped `sensitive_fields -> sensitive`; read by `benchmarks/evidence/guarantees.json`; named in 2 doc/website pages |
| `monotonic_constraints` | `monotonic` | clear | flag is already `--monotonic`; read by `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml`; named in 1 doc/website page |
| `weight_column` | `weight` | clear | named in 1 doc/website page |
| `event_column` | `event` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `memory_budget_gb` | `memory` | clear | shipped `peak_memory_gb -> memory`; unit to description; read by `benchmarks/real_tasks.py`; named in 1 doc/website page |
| `treatment_column` | `treatment` | clear | read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `value_column` | `value` | clear |  |
| `seasonal_period` | `period` | clear | shipped `period_seconds -> period`; read by `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` |
| `forecast_lags` | `forecast.lags` | clear | rule 2 |
| `forecast_windows` | `forecast.windows` | clear | rule 2 |
| `forecast_calendar` | `forecast.calendar` | clear | rule 2 |
| `text_encoding` | `encoding` | clear | read by `benchmarks/real_tasks.py` |
| `embedding_model` | `embedder` | judgement | `model` would read as the predictive model |
| `query_column` | `query` | clear | read by `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml` |
| `ordinal_order` | `order` | clear | read by `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py` +1; named in 1 doc/website page |
| `reference_uri` | `reference` | clear |  |
| `pseudo_label_confidence` | `confidence` | judgement | smallest confidence a pseudo-label needs |
| `baseline_column` | `baseline` | clear | read by `benchmarks/qualification/framing_certify.py`; named in 2 doc/website pages |
| `baseline_subject` | `comparator` | judgement | what the baseline is compared with (frozen rule or selected model); named in 2 doc/website pages |
| `framing_draft` | `draft` | clear | read by `scripts/trace_model.py`; named in 4 doc/website pages |
| `propensity_column` | `propensity` | judgement | str here; `propensity` is a float on the charter `Gates` (different kind); named in 2 doc/website pages |
| `logged_action_column` | `action` | clear | named in 2 doc/website pages |
| `ingest_plan` | `ingest` | judgement | path of the ingest plan; `plan` is the execution plan everywhere else; named in 3 doc/website pages |

### `contracts/tasks/sections.py` `Validation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `test_fraction` | `test` | judgement | share of rows locked for the final test; read by `gates.toml`; named in 2 doc/website pages |
| `embargo_rows` | `embargo` | clear | shipped; read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml`; named in 1 doc/website page |
| `horizon_rows` | `rolling.horizon` | judgement | rule 2; flat `horizon` would collide with the `--horizon` flag of `data.horizon`; read by `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml`; named in 1 doc/website page |
| `window_rows` | `rolling.window` | judgement | rule 2, as `horizon`; read by `benchmarks/evidence/faults.json`, `gates.toml`; named in 1 doc/website page |

### `contracts/tasks/sections.py` `Resources`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `time_budget_seconds` | `budget` | clear | shipped `optimization_budget_seconds -> budget`; read by `benchmarks/evidence/faults.py`, `benchmarks/sota/diagnostics.py`, `gates.toml`; listed in `scripts/justified_*` |
| `memory_limit_gb` | `limits.memory` | clear | shipped `memory_limit_mb -> limits.memory` (Kubernetes shape); unit to description |
| `cpu_limit` | `limits.cpu` | clear | shipped |
| `cluster_address` | `cluster` | clear |  |

### `contracts/tasks/sections.py` `Search`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `top_models` | `leaders` | judgement | how many leading models go on to tuning; rule 5 with `Strategies`; read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/profile.py`, `benchmarks/reliability.py` +2 |
| `configs_per_model` | `configurations` | clear | read by `benchmarks/statistics/multiplicity_summaries.json`, `benchmarks/statistics/null_selection.py` |
| `prune_fraction` | `discard` | judgement | share of configurations dropped at each rung; `pruning` is already a field; read by `benchmarks/statistics/null_selection.py` |

### `contracts/tasks/sections.py` `Strategies`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `top_models` | `leaders` | judgement | rule 5; read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/profile.py`, `benchmarks/reliability.py` +2 |

### `contracts/tasks/sections.py` `Selection`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_model_mb` | `size` | judgement | unit to description; matches `Usage.model_mb -> size`; read by `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml`; named in 3 doc/website pages |
| `max_p95_latency_ms` | `latency` | judgement | p95 and unit to description; matches `Usage.p95_latency_ms -> latency`; read by `gates.toml`; named in 3 doc/website pages |
| `latency_safety_factor` | `headroom` | judgement | multiplier on the measured latency; read by `gates.toml` |
| `max_candidates_checked` | `depth` | judgement | how far down the ranking the limits are checked; read by `benchmarks/evidence/faults.py`, `gates.toml` |
| `tie_breaker` | `tiebreaker` | clear | one English word |
| `tie_tolerance` | `tolerance` | judgement | the only plain tolerance once `pareto_tolerance -> slack` |
| `bayesian_confidence` | `credibility` | judgement | posterior probability required when `uncertainty` is bayesian |
| `nested_cv` | `nested` | clear |  |
| `bias_variance_replicates` | `replicates` | clear |  |
| `sensitivity_repeats` | `repeats` | clear |  |
| `pareto_tolerance` | `slack` | judgement | `pareto` is already a bool field; nesting would change its type; read by `gates.toml` |

### `contracts/tasks/sections.py` `Candidates`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `exclude_models` | `exclude.models` | clear | rule 2; the flags keep their spelling; read by `benchmarks/evidence/bypass.py`, `benchmarks/statistics/null_selection.py` |
| `exclude_families` | `exclude.families` | clear | rule 2; read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/profile.py`, `benchmarks/reliability.py`; named in 1 doc/website page |
| `experimental_models` | `experimental` | clear | named in 1 doc/website page |

### `contracts/tasks/sections.py` `Threshold`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `threshold_objective` | `objective` | clear | rule 1; read by `benchmarks/evidence/guarantees.json`; named in 4 doc/website pages |
| `false_positive_cost` | `costs.fp` | judgement | rule 2; `fp`/`fn` follow `Tariff.c_fp`/`c_fn`; named in 3 doc/website pages |
| `false_negative_cost` | `costs.fn` | judgement | rule 2; named in 3 doc/website pages |

### `contracts/tasks/sections.py` `Parity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `trigger_gap` | `trigger` | judgement | gap that triggers mitigation |
| `min_reduction` | `reduction` | clear |  |
| `max_accuracy_cost` | `cost` | judgement | largest accuracy loss accepted |

## F8 release policy and explanation evidence (pydantic parts never migrated)

These are pydantic `Schema` parts. They are written into `evaluation.json` (`release_policy`, `explanation_evidence`) and loaded from policy files, but no migration covers them yet.

### `contracts/evaluation/parts.py` `Uncertainty`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confidence_level` | `confidence` | clear | read by `benchmarks/qualification/make_oracles.py`; named in 1 doc/website page |
| `coverage_target` | `coverage` | clear | shipped |
| `minimum_rows` | `rows` | clear |  |

### `contracts/evaluation/parts.py` `Calibration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `maximum_error` | `error` | clear |  |

### `contracts/evaluation/parts.py` `Fairness`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sensitive_columns` | `sensitive` | clear | read by `benchmarks/evidence/guarantees.json`; named in 2 doc/website pages |

### `contracts/evaluation/parts.py` `Equity`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `required_evidence` | `evidence` | clear |  |

### `contracts/evaluation/parts.py` `Subgroups`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `warning_threshold` | `warning` | clear |  |
| `blocking_threshold` | `blocking` | clear |  |

### `contracts/evaluation/parts.py` `Explanations`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `required_methods` | `methods` | clear |  |
| `required_evidence` | `evidence` | clear |  |
| `require_stability` | `stability.required` | judgement | rule 2 with the threshold |
| `require_fidelity` | `fidelity.required` | judgement | rule 2 |
| `stability_threshold` | `stability.threshold` | judgement | rule 2 |
| `fidelity_threshold` | `fidelity.threshold` | judgement | rule 2 |

### `contracts/evaluation/parts.py` `Requirement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `required_evidence` | `evidence` | clear |  |

### `contracts/evaluation/parts.py` `Gates`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `metric_gates` | `metrics` | clear |  |
| `diagnostic_gates` | `diagnostics` | clear |  |
| `fairness_gates` | `fairness` | clear |  |
| `required_evidence` | `evidence` | clear |  |

### `contracts/evaluation/policy.py` `Criteria`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `primary_metric` | `metric` | clear |  |
| `small_groups` | `small` | judgement | rule 5 with `Satisfaction`; holds the small-group thresholds |

### `contracts/explanations.py` `Clearance`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `redacted_fields` | `redacted` | clear |  |

### `contracts/explanations.py` `Evidence`

**Hash, signature or chain:** integrity: written in `evaluation.json` (`explanation_evidence`) and by `artifacts/explanation_report.py`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_fingerprint` | `digests.model` | clear |  |
| `bundle_digest` | `digests.bundle` | clear | named in 1 doc/website page |
| `input_fingerprint` | `digests.payload` | judgement | rule 5; `input` is a builtin; named in 2 doc/website pages |
| `dataset_snapshot` | `snapshot` | clear |  |
| `feature_graph` | `lineage` | judgement | holds a `Lineage`; Config's `feature_graph -> derivation` is a different type; read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/mutation.json`, `examples/temporal_validation.py`; named in 3 doc/website pages; listed in `scripts/justified_*` |
| `software_version` | `software` | clear |  |
| `causal_warning` | `caveat` | judgement |  |
| `privacy_decision` | `clearance` | clear | holds a `Clearance` |
| `evidence_links` | `links` | clear | listed in `scripts/justified_*` |

## F9 `evaluation.json`

**Hash, signature or chain:** integrity. The file is in the trail `RUN_FILES` (`trail/records.py`), and the evidence graph's evaluation node holds `shasum(evaluation.json)` (`pipeline/stages/tracing.py:72`). Verify both on the stored bytes before a migration. `artifacts/reproducibility.py:95` reads `selected_params`. The record has no class yet: phase 5 F2 builds the `Evaluation` record, and these names become its fields.

### evaluation.json (pipeline/stages/summary.py, assessment.py, packaging.py, releasing.py, bracketing.py) — Evaluation

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_id` | `run` | clear | reference to the run; read by `scripts/keys.py`, `scripts/trace_model.py`; named in 3 doc/website pages; listed in `scripts/justified_*` |
| `metric_greater_is_better` | `direction` | judgement | as `Guardrail.higher_is_worse`; bool to 'higher'/'lower' needs change/revert |
| `selection_policy` | `policy` | clear |  |
| `selected_model` | `selected.model` | clear | rule 2, the plan's own example; read by `benchmarks/evidence/budget.json`, `benchmarks/evidence/budget.py`, `benchmarks/evidence/bypass.py`, `benchmarks/evidence/refusal.py` +7; named in 6 doc/website pages |
| `selected_trial_id` | `selected.trial` | clear | rule 2; read by `benchmarks/statistics/null_selection.py` |
| `selected_params` | `selected.params` | clear | rule 2; read by `benchmarks/evidence/budget.json`, `benchmarks/evidence/budget.py` |
| `selected_strategy` | `selected.strategy` | clear | rule 2; read by `benchmarks/run_benchmarks.py` |
| `selected_cv_score` | `selected.score` | clear | rule 2; read by `benchmarks/evidence/budget.json`, `benchmarks/evidence/budget.py`, `benchmarks/run_benchmarks.py`, `benchmarks/statistics/null_selection.py`; named in 4 doc/website pages |
| `selected_cv_std` | `selected.deviation` | judgement | rule 2; `deviation` as on `Trial`; named in 2 doc/website pages |
| `fit_health` | `health` | clear | read by `benchmarks/statistics/null_selection.py`, `benchmarks/statistics/null_selection_result.json`; named in 7 doc/website pages |
| `cv_confidence` | `confidence` | clear | read by `benchmarks/statistics/null_selection.py`; named in 6 doc/website pages |
| `baseline_cv_score` | `baseline` | judgement | cross-validated score of the baseline model; read by `benchmarks/run_benchmarks.py`, `benchmarks/statistics/null_selection.py`, `benchmarks/statistics/null_selection_result.json`; named in 2 doc/website pages |
| `test_metrics` | `metrics` | judgement | the test set is implied by the record; shipped `reference_metrics -> metrics`; read by `benchmarks/evidence/budget.json`, `benchmarks/evidence/budget.py`, `benchmarks/evidence/bypass.py`, `benchmarks/evidence/reproducibility.py` +5; named in 4 doc/website pages |
| `weighted_test_metrics` | `weighted` | clear |  |
| `semi_supervised` | `unlabeled` | judgement | mirrors the `data.unlabeled` setting that produces it |
| `fairness_mitigation` | `mitigation` | clear |  |
| `execution_backend` | `backend` | clear |  |
| `pareto_front` | `pareto` | clear | read by `benchmarks/evidence/bypass.json`, `benchmarks/evidence/faults.json`, `benchmarks/evidence/faults.py`, `gates.toml` |
| `evaluation_prevalence` | `prevalence` | clear |  |
| `success_criteria` | `criteria` | clear | named in 4 doc/website pages |
| `streamed_locked` | `streamed` | clear | read by `benchmarks/real_tasks.py` |
| `n_dev` | `rows.development` | judgement | rule 2, as `rows.{received, used, dropped}`; read by `benchmarks/qualification/f11_certify.py`, `benchmarks/real_tasks.py`; named in 2 doc/website pages |
| `n_test` | `rows.test` | judgement | rule 2; read by `benchmarks/qualification/uncertainty_certify.py`; named in 2 doc/website pages |
| `split_fingerprint` | `digests.split` | clear | convention 2; named in 2 doc/website pages |
| `split_strategy` | `validation` | clear | shipped `validation_strategy -> validation`; read by `benchmarks/real_tasks.py` |
| `net_benefit` | `benefit` | clear | read by `benchmarks/evidence/guarantees.json`, `benchmarks/qualification/f11_certify.py`; named in 4 doc/website pages |
| `resource_limits` | `limits` | clear |  |
| `skipped_for_time` | `skipped` | clear |  |
| `test_set_opened` | `opened` | clear | shipped `opened_at -> opened` |
| `elapsed_seconds` | `elapsed` | clear | shipped |
| `learning_curve` | `learning` | judgement | holds a `learning_curve.Curve` |
| `nested_cv` | `nested` | clear |  |
| `bias_variance` | `decomposition` | judgement | holds a `bias_variance.Decomposition` |
| `forecast_backtest` | `backtest` | clear | read by `benchmarks/real_tasks.py` |
| `quantile_coverage` | `quantiles` | judgement |  |
| `model_card` | `card` | clear | shipped `dataset_card -> card`; read by `benchmarks/evidence/mutation.json`; named in 6 doc/website pages |
| `reliability_plan` | `reliability` | clear |  |
| `release_attestation` | `release.attestation` | clear | rule 2; named in 3 doc/website pages |
| `release_policy` | `release.policy` | clear | rule 2 |
| `release_evaluation` | `release.evaluation` | clear | rule 2; read by `benchmarks/evidence/guarantees.json`; named in 2 doc/website pages |
| `release_evidence` | `release.evidence` | clear | rule 2; named in 1 doc/website page |
| `explanation_evidence` | `explanations` | clear |  |
| `artifact_verification` | `verification` | judgement | dict here; shipped `verification_status -> verification` is a str |

### pipeline/modality_lifecycle/steps.py modality — evaluation

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |
| `macro_f1` | keep `macro_f1` | judgement | metric name |
| `log_loss` | keep `log_loss` | judgement | metric name; read by `benchmarks/baseline.json`, `benchmarks/check_regression.py`, `benchmarks/datasets.py`, `benchmarks/evidence/budget.json` +11; named in 10 doc/website pages |

## F10 stored properties

**Hash, signature or chain:** `AnalysisCharter.charter_hash` and `Tariff.model_hash` are the identity digests anchored at v1 (the renamed property keeps the anchor). `Catalog.catalog_digest` and `Registration.registration_hash` are own-hash properties whose values are stored. `Job.project_digest` hashes the Config dump. A property rename changes the stored key only where `to_dict` writes the property under its own name, which is so for the 28 names that also appear as dict keys.

### `api/non_tabular.py` `Modeler`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `package_path` | `package` | clear | shipped; named in 2 doc/website pages |
| `report_path` | `report` | clear | shipped; read by `scripts/check_test_stability.py` |

### `api/non_tabular.py` `Predictor`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `assurance/admissibility/qualify.py` `Qualification`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `leakage_gate` | `gate` | clear |  |

### `assurance/charter/contracts/specification.py` `AnalysisCharter`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `charter_hash` | `digest` | judgement | own hash; the stored key is `digests.charter` on other kinds (shipped); read by `benchmarks/evidence/bypass.py`, `benchmarks/evidence/faults.py`, `benchmarks/evidence/guarantees.json`, `benchmarks/qualification/f11_certify.py` +3; named in 6 doc/website pages; listed in `scripts/justified_*` |
| `format_version` | keep `format_version` | judgement | the charter layout version; D2 keeps the version key apart; renaming it is phase 5.1 work; read by `benchmarks/evidence/faults.py` |

### `assurance/detectors/certificates.py` `Certification`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `certified_defect_types` | `defects` | clear | shipped `defect_type -> defect`; read by `benchmarks/qualification/f5.py` |

### `assurance/framing/baseline.py` `Registration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `registration_hash` | `digest` | clear | own hash; key `digests.registration` |

### `assurance/framing/costs.py` `Tariff`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `c_fn` | keep `c_fn` | clear | cost-matrix notation, as the kept `c_00` to `c_11`; read by `benchmarks/qualification/f11_generators.py` |
| `c_fp` | keep `c_fp` | clear | cost-matrix notation; read by `benchmarks/qualification/f11_generators.py` |
| `model_hash` | `digest` | clear | own hash, anchored at v1; this is the `Tariff.digest` of the approved file |

### `contracts/data/profiles.py` `Curation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `release_ready` | `ready` | clear | named in 1 doc/website page |
| `unresolved_blocking_findings` | `blockers` | clear | shipped `release_blockers -> blockers` |

### `contracts/modalities.py` `Declaration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `missing_stages` | `missing` | clear |  |

### `contracts/qualification.py` `Certificate`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `false_alarm_rate` | `rate` | judgement | `alarms` is already a field (the count); read by `benchmarks/qualification/f11_certify.py`, `benchmarks/qualification/smoke.py` |

### `contracts/tasks/config.py` `Config`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `primary_metric` | `primary` | judgement | Config already has `metric` (the request); this is the resolved one |

### `contracts/tasks/kinds.py` `Task`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `is_classification` | `classification` | clear | not stored; read by `benchmarks/qualification/inject.py` |

### `data/catalog/identity.py` `Source`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `identity` | judgement | own identity on `Source`; on other records the key is `source` (shipped); named in 1 doc/website page |

### `data/catalog/manifest.py` `Catalog`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `catalog_digest` | `digest` | clear | own hash, as `Tariff.digest` |

### `data/modalities/audio/metadata.py` `Metadata`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `duration_seconds` | `duration` | clear | unit to description |

### `data/modalities/curation.py` `Curation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `release_ready` | `ready` | clear | named in 1 doc/website page |
| `unresolved_blocking_findings` | `blockers` | clear | shipped `release_blockers -> blockers` |

### `data/modalities/document/elements.py` `Layout`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `table_count` | `tables` | clear |  |

### `data/modalities/document/report.py` `Curation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `release_ready` | `ready` | clear | named in 1 doc/website page |
| `unresolved_blocking_findings` | `blockers` | clear | shipped `release_blockers -> blockers` |

### `data/modalities/geospatial/geometry.py` `Placemark`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `geometry_type` | `geometry` | clear |  |

### `data/modalities/geospatial/raster.py` `Tile`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `nodata_status` | `nodata` | clear | GDAL term |

### `data/modalities/graph/elements.py` `Validation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `error_codes` | `codes` | clear |  |
| `is_valid` | `valid` | clear |  |

### `data/modalities/graph/structure.py` `Structure`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `node_ids` | `nodes` | clear |  |

### `data/modalities/image/dataset.py` `Dataset`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `sample_count` | `samples` | clear | shipped; named in 1 doc/website page; listed in `scripts/justified_*` |

### `data/modalities/video/sample.py` `Metadata`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `duration_seconds` | `duration` | clear | unit to description |

### `data/readers/connectors/failure.py` `Retries`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_attempts` | `attempts` | clear | as `runtime.retry.Retries` |

### `data/readers/incremental/timeline.py` `Batch`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `event_ids` | `events` | clear | shipped |

### `data/readers/sidecar.py` `Sidecar`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `pending_acknowledgement_path` | `pending` | judgement | not stored |

### `evaluation/diagnostics.py` `DiagnosticInput`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `positive_label` | `positive` | clear | not stored; read by `benchmarks/evidence/coverage.py`, `benchmarks/reference.py` |

### `models/boosting/early_stopping.py` `Classifier`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `classes_` | keep `classes_` | clear | D6: scikit-learn estimator attribute; read by `benchmarks/evidence/quality.py`, `benchmarks/reliability.py`, `benchmarks/sota/baselines.py` |

### `models/documents/estimator.py` `Estimator`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_digest` | `digest` | clear | own hash; key `digests.model` (shipped); named in 1 doc/website page |

### `models/images/estimator.py` `Estimator`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_digest` | `digest` | clear | own hash; key `digests.model` (shipped); named in 1 doc/website page |

### `monitoring/events.py` `PredictionLog`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `observability_path` | `observability` | judgement | not stored |

### `monitoring/monitor.py` `Drift`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `high_share` | `high` | judgement |  |

### `monitoring/sequential_tests.py` `Betting`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `e_value` | keep `e_value` | clear | rule 3, as `p_value` |

### `monitoring/sequential_tests.py` `Comparison`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `e_value` | keep `e_value` | clear | rule 3, as `p_value` |

### `monitoring/sequential_tests.py` `Mixture`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `e_value` | keep `e_value` | clear | rule 3, as `p_value` |

### `monitoring/slo.py` `Assessment`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `incident_required` | `escalate` | judgement | bool: the breach needs an incident |

### `pipeline/context.py` `Context`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_directory` | `directory` | clear | not stored |
| `run_store` | `workspace` | judgement | `store` is already an attribute (optional); this is the required one; type is `Workspace` |

### `pipeline/modality_lifecycle/curators.py` `Curation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `content_digest` | `digest` | clear | own hash; read by `benchmarks/qualification/make_oracles.py`, `benchmarks/qualification/oracles.py`; named in 1 doc/website page |

### `pipeline/modality_lifecycle/curators.py` `Curator`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/curators.py` `ExtensionCurator`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/plans.py` `Plan`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `manifest_digest` | `digest` | clear | own hash; key stays `digests.manifest` (shipped) |

### `pipeline/modality_lifecycle/preparers/audio.py` `AudioPreparer`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/document.py` `DocumentPreparer`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/geospatial.py` `GeospatialPreparer`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/graph.py` `GraphPreparer`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/image.py` `ImagePreparer`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/raster.py` `Imagery`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `pipeline/modality_lifecycle/preparers/video.py` `Footage`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digest` | judgement | the digest of the dataset the object holds; written as `digests.dataset` (shipped); read by `benchmarks/evidence/reproducibility.py`; named in 2 doc/website pages |

### `preparation/weighting.py` `Reweighter`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `event_column` | `event` | clear | mirrors Config; read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `query_column` | `query` | clear | mirrors Config; read by `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml` |
| `target_columns` | `targets` | clear | mirrors Config |
| `treatment_column` | `treatment` | clear | mirrors Config; read by `benchmarks/evidence/faults.py`, `benchmarks/evidence/refusal.py`, `benchmarks/real_tasks.py`, `gates.toml`; named in 1 doc/website page |
| `value_column` | `value` | clear | mirrors Config |

### `preparation/wrappers.py` `MonotoneClassifier`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `classes_` | keep `classes_` | clear | D6: scikit-learn estimator attribute; read by `benchmarks/evidence/quality.py`, `benchmarks/reliability.py`, `benchmarks/sota/baselines.py` |

### `runners/base/job.py` `Job`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `project_digest` | drop; write `digests.project` | judgement | `Job.digest()` exists, so a `digest` property would clash; the stored key is shipped `digests.project` |

### `serving/modality.py` `ModalityHttpServing`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `artifact_digest` | keep `artifact_digest` | clear | D6: serving contract (`contracts/serving.py`) and the `/health` response; named in 8 doc/website pages |

### `serving/server/contract.py` `Server`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `artifact_digest` | keep `artifact_digest` | clear | D6: serving contract (`contracts/serving.py`) and the `/health` response; named in 8 doc/website pages |
| `schema_digest` | keep `schema_digest` | clear | D6: serving contract; named in 2 doc/website pages |

## 8. Summary

| Family | Classes | Rows | Distinct old names | Renamed | Kept | Hash/sign/chain classes | Rows with a code reader outside `scmle/` |
|---|---|---|---|---|---|---|---|
| F1 assurance: admissibility, detectors, framing, ingest, confirmation ledger, robustness | 28 | 68 | 64 | 64 | 4 | 4 | 21 |
| F2 causal identification and decision | 17 | 46 | 45 | 44 | 2 | 0 | 11 |
| F3 contracts: capabilities, data profiles, trials, modalities, observability, performance | 16 | 86 | 73 | 84 | 2 | 1 | 28 |
| F4 data, modalities and readers | 28 | 133 | 113 | 128 | 5 | 2 | 18 |
| F5 evaluation, explainability, models, preparation | 41 | 146 | 110 | 131 | 15 | 0 | 20 |
| F6 governance, deploy, monitoring, operations, inference, runners, workflow, artifacts, api, pipeline | 25 | 82 | 73 | 80 | 2 | 10 | 17 |
| F7 Config and its sections | 11 | 70 | 69 | 70 | 0 | 1 | 34 |
| F8 release policy and explanation evidence (pydantic parts, not yet migrated) | 11 | 31 | 28 | 31 | 0 | 1 | 3 |
| F9 evaluation.json | 2 | 46 | 46 | 44 | 2 | 1 | 20 |
| F10 stored properties | 54 | 68 | 49 | 56 | 12 | 4 | 25 |
| **Total** | **233** | **776** | **670** | **732** | **44** | **24** | **197** |

Distinct old names overlap between families, so the column does not add up to the 670 distinct names overall. 247 of the 776 rows are judgement calls.

## 9. The five hardest calls

1. **Config renames are a public CLI break.** 29 hand-written flags, the
   flat `Project` keywords and 20 `gates.toml` variables change, and the
   Config dump feeds `config_hash` and `digests.project`. Two names were
   forced by collisions: `validation.horizon_rows` nests as
   `rolling.{horizon, window}` (a flat `horizon` would collide with
   `--horizon` = `data.horizon`), and `selection.pareto_tolerance` becomes
   `slack` because `pareto` is already a bool. `test_fraction -> test` and
   `top_models -> leaders` are the least obvious single words. Old flags
   should stay as hidden aliases for at least one release.
2. **`evaluation.json`.** Rule 2 gives `selected.{model, trial, params,
   strategy, score, deviation}`, `release.{attestation, policy,
   evaluation, evidence}` and `rows.{development, test}`, as the plan's own
   example asks. But `test_metrics -> metrics` sits beside `metric` (the
   metric name), 20 keys are read by string in `benchmarks/`, and the file
   is digested by the trail and the evidence graph. The alternative
   `test.{metrics, weighted}` avoids the `metric`/`metrics` pair but nests
   a key that 13 outside files read.
3. **Write-only records whose digest is over their own keys:**
   `Job.digest()`, `Workflow.digest()`, framing `Draft.digest`, the
   inference `Link` chain and the `Alert` id. They have no `from_dict` and
   no migration, so each has to become a `Record` with a v1 anchor before
   its keys move. Otherwise a rename silently changes job, workflow and
   alert ids and breaks old chain links. The bundle `Manifest` is also read
   back with `Manifest(**manifest)`, under the bundle HMAC.
4. **`Trial`: `score_mean -> score`, `score_std -> deviation`** (and
   `selected.deviation` in `evaluation.json`) rather than rule 2's
   `score.{mean, std}`. The flat form keeps `trial.score` a number for the
   six benchmark readers and `examples/quickstart.py`. The MLflow metric
   and tag names that `storage/mlflow_store.py` writes from `Trial`
   (`score_std`, `fit_seconds`, `scmle.trial_id`) stay as literals so saved
   MLflow queries keep working.
5. **Exceptions to rule 5 that clashes forced:**
   - `duplicate_rows -> rows.dropped` on `Processing`; shipped is `rows`.
   - `control_rows -> control` on the period records but `rows.control` on
     `abtest.Comparison`.
   - `feature_graph` becomes `derivation` on `Config` and `lineage` on
     explanation `Evidence`, which are two different types.
   - `run_id -> identifier` on `Job`.
   - `request_id -> request` in observability, while the serving wire (D6)
     keeps `request_id`.

   `test_vocabulary`'s rule-5 check needs each of these listed, as the
   approved `run_id`/`check_id` ones are.
