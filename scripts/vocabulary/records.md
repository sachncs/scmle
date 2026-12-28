# Stage B, phase 5, R0: proposed record-key vocabulary

Status: **approved by the owner on 2026-11-18 ("alll approved"), including
the role-based id mapping, `digests.*` nesting, the nine kept names and
`Guardrail.higher_is_worse -> direction`.** R1 to R6 may proceed. Source: `plan/stage_b/phase5_records.md`
sections 1.2 and 5.4 (R0).

## 1. What was counted

Counted the same way as the plan (section 1.2, "the about 300"): every class
under `scmle/` that defines a `from_dict` method; on each, every annotated
class-body field that is not a `ClassVar` and not a leading-underscore name;
a field is multi-word if its name contains `_`. The count was taken with an
AST walk over the working tree as it is now (uncommitted edits included).

| Set | Plan (`d92a5bd7`) | Now |
|---|---|---|
| Distinct multi-word names | 298 | **298** |
| Occurrences | 362 | 362 |
| Files | 50 | 48 (modules moved or deleted since; same names) |

Out of scope for this file (R0 also has to cover them, separately): the other
480 multi-word fields on record classes that only write (`to_dict` without
`from_dict`), the 70 `Config` fields, the `evaluation.json` keys and the 48
stored properties.

## 2. Conventions applied (so the vocabulary is the same across records)

1. **Ids.** A field that refers to another record by id takes that record's
   noun: `run_id -> run`, `check_id -> check`, `detector_id -> detector`,
   `snapshot_id -> snapshot`, `batch_id -> batch`, `set_id -> subset` (its
   type is `Subset`). Lists take the plural: `check_ids -> checks`. A
   record's **own** id becomes `identifier`, because `id` is a builtin
   (`finding_id`, `plan_id`, `node_id`, `claim_id`, `event_id`,
   `envelope_id`, `incident_id`, `dataset_id`).
   *Rule 5 exception by role:* `run_id` is the own id on `performance.Run`
   and `RunManifest` but a reference on `Attestation` and `Incident`;
   `check_id` is the own id on `qualification.Check` but a reference on
   `Trigger`. The proposal maps by role, so `test_vocabulary`'s rule 5 check
   needs these two listed as exceptions. The strict alternative (`run`,
   `check` everywhere) gives `Check.check` and `RunManifest.run`.
2. **Hashes.** Every hash of another object goes under one `digests` object
   keyed by the hashed thing: `data_hash -> digests.data`,
   `model_digest -> digests.model`, `charter_hash -> digests.charter`. This
   is rule 2 applied to a shared suffix. Singletons are nested too, because
   `code_hash`, `dataset_hash` and `evidence_digest` are singletons on some
   kinds and siblings on others, and rule 5 needs one mapping. Every nested
   key needs a `change`/`revert` pair, not just a rename.
3. **Times** (`_at`) become the past participle, following existing fields
   (`created`, `opened`, `expires`, `signed`): `observed_at -> observed`,
   `recorded_at -> recorded`, `started_at -> started`.
   **People** (`_by`) become the agent noun, following `approver` and
   `attestors`: `requested_by -> requester`, `resolved_by -> resolver`,
   `attested_by -> attestor`.
4. **Counts** become the plural noun: `sample_count -> samples`,
   `row_count -> rows`, as the 27 existing `rows` fields and 11 `samples`
   fields already do.
5. **Units** (`_seconds`, `_mb`, `_gb`) leave the name and go into the
   pydantic `Field` description, as the thresholds-as-variables rule asks
   (unit, kind and derivation on every limit).
6. **Rule 1** (drop a prefix that repeats the kind) and **rule 2** (shared
   prefix becomes an object) from the plan. Rule 2 is used for
   `rows.{received, used, dropped}`, `subjects.{...}`, `contrast.{estimate,
   se, interval}`, `requests/limits.{cpu, memory}` (the Kubernetes shape),
   `tolerances.{key, null, link}`, `promotion/rollback.{alpha, delta}` and
   the custody `sets.{exploration, confirmation, embargo, final}`.
7. **Checked by script** (AST of the current tree plus `dir(builtins)`,
   `keyword.kwlist`, `keyword.softkwlist`, `dir(pydantic.BaseModel)`):
   no proposal is a builtin or keyword. No two fields of one record share a
   new top-level name or a nested leaf, and no proposal collides with an
   existing single-word field of the same record. None of these record
   classes holds a pandas, numpy or sklearn object, so no attribute of those
   types can be shadowed. The only stdlib-name proposal is `time`
   (`Interface`, `Offer`); neither module imports `time`.

## 3. Hashes, signatures and chains (migrate from the version-1 form)

Every class with a **Hash, signature or chain** line below has keys that go
into a digest, a MAC, a seal or a hash chain. 58 classes carry one. In summary:

- **Identity, anchored at v1** (the pinned digest must not change):
  `charter_hash` over every charter class (15 classes in `data/charter`,
  plus `Tariff`, `ErrorBudget`, `Tolerance`); `Tariff.digest`; framing
  `Offer.sha`; the admissibility provenance table (`Pedigree`, `Lead`,
  `Attestation`); the lineage graph (`Node`, `Edge`); `Deployment.digest`
  (`BundleRef`, `Resources`, `Probes`); the three `Estimation.digest`;
  `catalog.Source.source_identity` and the `Incident` id. The last two hash
  **dict literals**, so their keys (`acquisition_method`,
  `privacy_classification`, `observed_at`) must stay as literals in the
  hashing code even after the fields are renamed.
- **Integrity, verified on stored bytes before migration:** the custody
  `Manifest` (seal, signature, custody log; it also stores `charter_hash`);
  the claim-ledger chain (`ledger.Test`); the deployment ledger
  (`Attestation`, `Envelope`); HMAC-signed records (`deploy.record.Record`,
  `governance.attestation.Attestation`, `review.Signoff` and its
  `Recomputation`s, `keyring.Wrapper`, the evidence index
  `contracts.evidence.Record`, and the three modality lifecycle records);
  the bundle manifest, which covers `schema.json` (`Interface`) and, still
  to check, the conformal and monitoring members (D5, `BUNDLE_FORMAT`).
- **Readers outside the package:** `scripts/trace_model.py` hard-codes
  `charter_hash`, `cost_model`, `run_id` from this list (R1 and R5 alias
  tables).
- **Certificate stores** (`qualification`, detector `Certification`,
  `Standard`, `Outcome`): no digest over these keys, but `certs` regenerate.

## 4. Kept multi-word (9)

| Name | Reason |
|---|---|
| `schema_version` | Plan section 2 and D2: 8 kinds have a domain field `version`. |
| `p_value` | Rule 3: statistics convention; one word is unclear. |
| `adjusted_p_value` | Follows `p_value`; `adjusted` alone says nothing. |
| `key_id` | `key` alone reads as key material on four signed records (`Attestation`, `Envelope`, `Credential`, `Wrapper`), a security hazard. JWK/JWS call it `kid`. |
| `running_variable` | Regression-discontinuity term a reader searches for; `running` alone is unclear. |
| `c_00`, `c_01`, `c_10`, `c_11` | Cost-matrix notation `C_ij` used in the docstring and in the order of `Tariff.sources`. A nested `costs.{...}` would need four invented leaf words. |

None of the 298 is a D6 exclusion. No library hyperparameters, serving
schema, SBOM, JWT, MLflow or OpenTelemetry keys are on these classes. The
Kubernetes-like `deploy.contract.Resources` and `Probes` are scmle's own
schema, so they are renamed toward the Kubernetes shape and not kept.

## 5. Other findings for the owner

- `data/catalog.py` `Catalog.schema` and `data/readers/registry.py`
  `Observation.schema` shadow `pydantic.BaseModel.schema`, so pydantic warns
  when they are converted. This is not a multi-word key, but lanes B1 and B2
  have to rename them (proposal: `columns` on `Catalog`, `layout` on
  `Observation`) or set `protected_namespaces`.
- `model_version`, `model_digest` and `model_manifest_sha256` fall in
  pydantic's `model_` protected namespace. The renames here remove that.
- `signed` is a bool on `BundleRef`, and the proposal makes it a bool on
  governance `Attestation` too. `keyring.Wrapper.signed_at` is therefore
  mapped to `issued`, so one word keeps one type.
- `Guardrail.higher_is_worse -> direction` changes the type (bool to
  `"higher"`/`"lower"`), so it needs `change` and `revert`, and it sits under
  `charter_hash`. The fallback, if the owner rejects that, is the bool
  adjective `adverse`.

## 6. The vocabulary, by record family

Families follow the R commits. Each table gives one row per occurrence.
"Reason" is filled in for every judgement call.

## R1 governed data: charter, custody, ledgers


### `data/charter/causal.py` `Confounding`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `m_max` | `multiple` | judgement | docstring: the largest multiple `M` the claim must survive |

### `data/charter/causal.py` `Question`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `running_variable` | keep `running_variable` | judgement | regression-discontinuity term a reader searches for; `running` alone is unclear |
| `negative_controls` | `controls` | clear |  |
| `min_share` | `retained` | judgement | smallest share of units that may remain after trimming |

### `data/charter/contracts.py` `AnalysisCharter`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `deployment_population` | `population` | clear |  |
| `gating_checks` | `gates` | judgement | `decision.Gates` is a different class; alternative `gating` |
| `decision_map` | `triggers` | clear | holds `Trigger`s |
| `min_effect` | `effect` | judgement | 'smallest' moves to the description; `Feasibility.power_at_min_effect` refers to it |
| `k_max` | `quota` | judgement | most claims the run may carry into confirmation |
| `error_budget` | `budget` | clear |  |
| `cost_model` | `costs` | judgement | holds a `Tariff`; `scripts/trace_model.py` hard-codes `cost_model` |
| `unit_of_prediction` | `purpose` | judgement | docstring: what a deployed prediction is for; `unit` is taken |

### `data/charter/contracts.py` `AnalysisEstimand`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `prediction_moment` | `moment` | clear | precedent `inference_timestamp -> moment` |
| `intercurrent_events` | `intercurrent` | judgement | ICH E9(R1) estimand term; the adjective is unique and searchable |
| `summary_measure` | `summary` | clear | ICH E9(R1) attribute |

### `data/charter/contracts.py` `SetSizes`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `confirmation_fraction` | `confirmation` | clear |  |
| `embargo_rows` | `embargo` | clear |  |

### `data/charter/contracts.py` `Trigger`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `check_id` | `check` | clear |  |
| `certificate_id` | `certificate` | clear |  |

### `data/charter/decision.py` `Constraint`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_gap` | `gap` | clear |  |
| `min_group` | `minimum` | judgement | rows below which a group is not assessable |

### `data/charter/decision.py` `Experiment`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `assignment_prob` | `assignment` | judgement | probability of the challenger arm |
| `delta_min` | `delta` | judgement | smallest improvement worth acting on |
| `n_max` | `limit` | judgement | most units the experiment may run |
| `alpha_promote` | `promotion` | judgement | alpha level of false promotion |
| `alpha_rollback` | `rollback` | judgement | alpha level of rollback |
| `srm_level` | `srm` | judgement | sample-ratio-mismatch acronym used in A/B testing |

### `data/charter/decision.py` `Gates`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `min_propensity` | `propensity` | clear |  |
| `ess_floor` | `ess` | judgement | Kish effective sample size; acronym the causal literature uses |

### `data/charter/decision.py` `Guardrail`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `higher_is_worse` | `direction` | judgement | needs `change`/`revert` (bool -> 'higher'/'lower'); `direction` is the ledger word |

### `data/charter/decision.py` `Policy`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `treatment_cost` | `cost` | clear |  |
| `calibration_level` | `calibration` | clear |  |
| `off_policy` | `gates` | clear | holds a `Gates` |

### `data/charter/feasibility.py` `Feasibility`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `n_confirmation` | `confirmation` | clear |  |
| `n_required` | `required` | clear |  |
| `power_at_min_effect` | `power` | clear |  |

### `data/charter/ingest.py` `Ingestion`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `max_queries` | `queries` | clear |  |
| `max_rows_scanned` | `scanned` | clear |  |
| `max_seconds` | `seconds` | clear |  |
| `feature_budget` | `features` | judgement | `B_feat`, the cap on synthesized features |
| `delta_rec` | `reconciliation` | judgement | the reconciliation gap (also a recording delay; the docstring says both) |
| `eps_key` | `tolerances.key` | judgement | three `eps_*` thresholds share a prefix: one object (rule 2) |
| `eps_null` | `tolerances.null` | judgement | see `eps_key` |
| `eps_fk` | `tolerances.link` | judgement | share of child values without a parent for a link |

### `data/charter/ingest.py` `TableTotals`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter` (via `Ingestion.reconcile`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `checksum_column` | `column` | clear |  |

### `data/charter/rules.py` `Procedure`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `ledger_rule` | `ledger` | clear |  |
| `confirmation_rule` | `confirmation` | clear |  |
| `failure_policy` | `failure` | clear |  |
| `stability_filter` | `stability` | judgement | boolean; `filter` is a builtin |
| `s_min` | `agreement` | judgement | smallest sign-agreement share |
| `q_min` | `exclusion` | judgement | smallest share of intervals excluding zero |

### `data/charter/uncertainty.py` `Uncertainty`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `cv_plus_max_bytes` | `limit` | judgement | largest serialized size of the CV+ fold models; `bytes` is a builtin |
| `slice_columns` | `slices` | clear |  |
| `coverage_on_confirmation` | `confirmatory` | judgement | boolean adjective: the coverage claim is also tested on `C` |

### `data/custody/manifest.py` `Manifest`

**Hash, signature or chain:** integrity and identity: custody seal `sha256(canonicalise(body()))`, signed; custody log chain; binds `charter_hash`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `embargo_rows` | `embargo` | clear |  |
| `charter_hash` | `digests.charter` | judgement | trail and `scripts/trace_model.py` read this key; R1 alias table needed |
| `data_hash` | `digests.data` | judgement | see `schema_hash` |
| `exploration_ids` | `sets.exploration` | judgement | four id lists share a suffix; nested like `AnalysisCharter.sets`, which frees `embargo` for the row count |
| `confirmation_ids` | `sets.confirmation` | judgement | see `exploration_ids` |
| `embargo_ids` | `sets.embargo` | judgement | see `exploration_ids` |
| `final_test_ids` | `sets.final` | judgement | the codebase calls it the final test set; `holdout` is the ML word but is not used here |
| `row_roots` | `roots` | clear |  |

### `data/ledger/budget.py` `DecisionBudget`

**Hash, signature or chain:** check: built from `Experiment`; hashed only if written to ledger rows.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `alpha_promote` | `promotion` | judgement | alpha level of false promotion |
| `alpha_rollback` | `rollback` | judgement | alpha level of rollback |

### `data/ledger/budget.py` `ErrorBudget`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter` (as `error_budget`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `permutations_b` | `permutations` | clear |  |
| `detector_tolerances` | `tolerances` | clear |  |

### `data/ledger/budget.py` `Tolerance`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter` (via `ErrorBudget`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `detector_id` | `detector` | clear |  |
| `max_false_alarm_rate` | `alarms` | judgement | see `false_alarms` |
| `min_recall_lower_bound` | `recall` | judgement | smallest tolerated Wilson lower bound of recall |

### `data/ledger/controls.py` `Control`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `p95_interval` | `interval` | clear |  |
| `exceedance_p` | `exceedance` | judgement | a p-value; `p_value` stays snake_case but this one reads without it |

### `data/ledger/ledger.py` `Test`

**Hash, signature or chain:** integrity: claim-ledger hash chain (`ledger.digest`) and `ledger.fingerprint(ids, specs)`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `set_id` | `subset` | clear |  |
| `code_hash` | `digests.code` | judgement | see `schema_hash`; singleton on ledger `Test`, nested for rule 5 |

## R2 governed data: framing, admissibility


### `data/admissibility/attestations.py` `Affidavit`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `lead_seconds` | `seconds` | judgement | on `Lead` the name `lead` would repeat the kind |

### `data/admissibility/provenance.py` `Attestation`

**Hash, signature or chain:** identity: provenance table `digest()` (via `Pedigree.attestation`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `name_or_id` | `attestor` | judgement | `attestors` already names the people who attest (`causal.Question`) |

### `data/admissibility/provenance.py` `Lead`

**Hash, signature or chain:** identity: provenance table `digest()` (via `Pedigree.as_of`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `lead_seconds` | `seconds` | judgement | on `Lead` the name `lead` would repeat the kind |

### `data/admissibility/provenance.py` `Pedigree`

**Hash, signature or chain:** identity: provenance table `digest()` over sorted-key JSON.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `written_at` | `stamp` | judgement | holds a `Stamp` (which clock wrote the value), not a time |
| `definition_history` | `definitions` | clear |  |
| `as_of` | `lead` | judgement | holds a `Lead`; 'as of' is not one word |
| `as_of_source` | `provenance` | judgement | holds a `Provenance` |
| `available_at_serving` | `availability` | clear | holds an `Availability` |
| `log_check` | `reconstruction` | clear | holds a `Reconstruction` |

### `data/admissibility/reconciliation.py` `Explanation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `attested_by` | `attestor` | clear |  |

### `data/admissibility/rules.py` `Decision`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `suspicion_kept` | `suspected` | judgement | boolean adjective: a leakage suspicion stays on record |

### `data/framing/costs.py` `Tariff`

**Hash, signature or chain:** identity: `charter_hash` (SHA-256 of `canonicalise(charter.to_dict())`), anchored at v1; nested in `AnalysisCharter` (as `cost_model`); also its own `digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `c_00` | keep `c_00` | judgement | cost-matrix notation C_ij used in the docs and in `sources` order |
| `c_01` | keep `c_01` | judgement | see `c_00` |
| `c_10` | keep `c_10` | judgement | see `c_00` |
| `c_11` | keep `c_11` | judgement | see `c_00` |
| `t_lo` | `low` | clear | codebase word (17 fields) |
| `t_hi` | `high` | clear | codebase word (17 fields) |
| `range_source` | `basis` | clear | holds a `Basis` |

### `data/framing/draft.py` `Offer`

**Hash, signature or chain:** identity: draft `sha` over canonical `to_dict()` (framing registration).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `primary_key` | `key` | judgement | database term; on a framing `Offer` there is no other key |
| `target_time_column` | `time` | judgement | the column holding the target's time |

## R3 contracts


### `contracts/artifacts.py` `Interface`

**Hash, signature or chain:** integrity: bundle `schema.json`, whose checksum is in the HMAC-signed bundle manifest (D5; `BUNDLE_FORMAT`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `known_categories` | `categories` | judgement | sits next to `categorical` (the column list); distinct but close |
| `extra_inputs` | `extras` | clear |  |
| `series_columns` | `derived` | judgement | `series` is taken by the node list; these are the columns the nodes derive |
| `graph_fingerprint` | `digests.graph` | judgement | see `schema_hash` |
| `group_column` | `group` | clear |  |
| `time_column` | `time` | judgement | `time` is a stdlib module, not imported in `contracts/artifacts.py` |
| `optional_inputs` | `optional` | clear |  |

### `contracts/data.py` `Ancestry`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_snapshot` | `snapshot` | clear |  |
| `parent_datasets` | `parents` | clear |  |
| `label_source` | `labelling` | judgement | where labels came from; `labels` would read as the label values |
| `label_generator_version` | `generator` | judgement | holds the generator's version string |
| `annotator_version` | `annotator` | judgement | holds the annotator's version string |
| `adjudication_status` | `adjudication` | clear |  |
| `partition_ids` | `partitions` | clear |  |
| `object_hashes` | `digests` | judgement | already a mapping from object to hash |
| `schema_evolution` | `evolution` | clear |  |

### `contracts/data.py` `Confidentiality`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `contains_pii` | `identifying` | judgement | boolean adjective for 'contains personally identifying information'; `pii` is an acronym |
| `sensitive_fields` | `sensitive` | clear |  |
| `consent_basis` | `consent` | clear |  |
| `retention_period` | `retention` | clear |  |
| `deletion_policy` | `deletion` | clear |  |
| `access_policy` | `access` | clear |  |
| `redaction_required` | `redaction` | judgement | boolean; no adjective fits ('redacted' would claim it is done) |

### `contracts/data.py` `DatasetManifest`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_id` | `identifier` | judgement | the manifest and passport describe the dataset, so this is the record's own id; `id` is a builtin |
| `schema_hash` | `digests.schema` | judgement | every hash of another object goes under one `digests` object keyed by the hashed thing (rule 2 on the shared suffix; rule 5 needs singletons nested too) |
| `data_hash` | `digests.data` | judgement | see `schema_hash` |
| `row_count` | `rows` | clear |  |
| `column_count` | `columns` | clear |  |
| `snapshot_id` | `snapshot` | clear |  |
| `schema_version` | keep `schema_version` | clear | plan section 2 and D2: 8 kinds use `version` for a domain version |

### `contracts/data.py` `Finding`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `id` | `identifier` | clear | the field is `finding_id` but the stored key was `id` |
| `rule_version` | `rule` | judgement | holds a versioned rule name such as `pipeline-observation.v1` |
| `affected_scope` | `scope` | clear |  |

### `contracts/data.py` `Origin`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `acquisition_method` | `acquisition` | clear |  |
| `captured_at` | `captured` | clear |  |
| `sampling_frame` | `sampling` | judgement | `frame` means a DataFrame across this codebase; survey term kept in the docstring |
| `semantic_definitions` | `definitions` | clear |  |
| `extraction_query` | `query` | clear |  |
| `object_prefix` | `prefix` | clear |  |
| `access_policy` | `access` | clear |  |

### `contracts/data.py` `Passport`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_id` | `identifier` | judgement | the manifest and passport describe the dataset, so this is the record's own id; `id` is a builtin |
| `snapshot_id` | `snapshot` | clear |  |
| `sample_count` | `samples` | clear |  |
| `content_hash` | `digests.content` | judgement | see `schema_hash` |
| `schema_version` | keep `schema_version` | clear | plan section 2 and D2: 8 kinds use `version` for a domain version |

### `contracts/evidence.py` `Record`

**Hash, signature or chain:** integrity: signed evidence index (`preimage()` -> `signing.mac`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `criterion_id` | `criterion` | clear |  |
| `raw_inputs` | `inputs` | clear |  |
| `command_or_test` | `command` | judgement | drops 'or test'; a test is run by a command |
| `observed_at` | `observed` | judgement | `observed` is a value (not a time) on `review.Recomputation` and `controls.Control`; different records |

### `contracts/experiments.py` `Plan`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `plan_id` | `identifier` | clear |  |
| `validation_strategy` | `validation` | clear |  |
| `candidate_models` | `candidates` | clear |  |
| `optimization_budget_seconds` | `budget` | judgement | unit moves to the field description |

### `contracts/lineage.py` `Edge`

**Hash, signature or chain:** identity: lineage graph `digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_id` | `source` | clear |  |
| `target_id` | `target` | clear |  |

### `contracts/lineage.py` `Node`

**Hash, signature or chain:** identity: lineage graph `digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `node_id` | `identifier` | clear |  |

### `contracts/performance.py` `Observation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `elapsed_seconds` | `elapsed` | judgement | unit moves to the field description |
| `peak_memory_gb` | `memory` | judgement | 'peak' and the unit move to the field description |
| `sample_count` | `samples` | clear |  |
| `observed_at` | `observed` | judgement | `observed` is a value (not a time) on `review.Recomputation` and `controls.Control`; different records |

### `contracts/performance.py` `Run`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_id` | `identifier` | judgement | the record's own id; elsewhere `run_id` is a reference -> `run` (rule 5 exception by role) |

### `contracts/qualification.py` `Certificate`

**Hash, signature or chain:** certificate stores (certs `all`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `detector_id` | `detector` | clear |  |
| `defect_type` | `defect` | clear |  |
| `clean_rows` | `clean` | clear |  |
| `false_alarms` | `alarms` | judgement | the record counts only false alarms; same word as the rate fields below |
| `seed_path` | `seeds` | judgement | holds a `SeedPath`; `Certification.seeds` already names seeds |

### `contracts/qualification.py` `Check`

**Hash, signature or chain:** certificate stores (certs `all`); no digest of these keys.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `check_id` | `identifier` | judgement | own id; `Trigger.check_id` is a reference -> `check` (rule 5 exception by role) |
| `null_hypothesis` | `null` | clear | same word as ledger `Test.null` |
| `p_value` | keep `p_value` | clear | rule 3: one word unclear; statistics convention |
| `set_id` | `subset` | clear |  |
| `seed_path` | `seeds` | judgement | holds a `SeedPath`; `Certification.seeds` already names seeds |

### `contracts/qualification.py` `Claim`

**Hash, signature or chain:** certificate stores (certs `all`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `claim_id` | `identifier` | clear |  |
| `check_ids` | `checks` | clear |  |
| `adjusted_p_value` | keep `adjusted_p_value` | judgement | `adjusted` alone is unclear; follows `p_value` |

### `contracts/reliability.py` `Evidence`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `evidence_type` | `kind` | clear |  |
| `execution_id` | `execution` | clear |  |
| `artifact_uri` | `uri` | clear |  |
| `artifact_digest` | `digests.artifact` | judgement | see `schema_hash` |
| `observed_outcome` | `outcome` | clear |  |
| `recorded_at` | `recorded` | clear |  |

### `contracts/reliability.py` `Plan`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `expected_safe_outcome` | `outcome` | judgement | type `SafeOutcome` carries 'safe'; 'expected' moves to the description |
| `evidence_requirements` | `requirements` | clear |  |
| `release_blocking` | `blocking` | clear |  |
| `verification_status` | `verification` | clear |  |

## R4 data plumbing: catalog, readers, detectors


### `data/catalog.py` `Catalog`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `data_kind` | `kind` | clear |  |
| `sample_count` | `samples` | clear |  |
| `content_identity` | `digests.content` | judgement | same concept as `content_hash` on `Passport` |
| `release_blockers` | `blockers` | clear |  |
| `schema` | `columns` | clear | `schema` shadows `pydantic.BaseModel.schema` (section 5) |
| `schema_version` | keep `schema_version` | clear | plan section 2 and D2: 8 kinds use `version` for a domain version |

### `data/catalog.py` `Duplication`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `duplicate_rows` | `rows` | clear |  |
| `duplicate_fraction` | `fraction` | clear |  |

### `data/catalog.py` `Field`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `data_type` | `kind` | judgement | `type` and `dtype` avoided (builtin, numpy attribute) |

### `data/catalog.py` `Labeling`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `observed_count` | `observed` | clear |  |
| `missing_count` | `missing` | clear |  |
| `distinct_count` | `distinct` | clear |  |

### `data/catalog.py` `Missingness`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `total_values` | `total` | clear |  |
| `missing_values` | `missing` | clear |  |
| `rows_with_missing` | `incomplete` | judgement | rows with any missing value are incomplete rows |
| `by_field` | `fields` | judgement | mapping field -> missing count; `fields` is not a pydantic v2 BaseModel attribute |

### `data/catalog.py` `Source`

**Hash, signature or chain:** identity: `source_identity` hashes a dict literal with keys `acquisition_method`, `privacy_classification`; keep those literal keys or anchor.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `acquisition_method` | `acquisition` | clear |  |
| `privacy_classification` | `privacy` | clear |  |

### `data/detectors/certificates.py` `Certification`

**Hash, signature or chain:** certificate binding: detector store (certs f5); `code_hash` is the staleness key.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `detector_id` | `detector` | clear |  |
| `code_hash` | `digests.code` | judgement | see `schema_hash`; singleton on ledger `Test`, nested for rule 5 |
| `corpus_hash` | `digests.corpus` | clear |  |

### `data/detectors/certificates.py` `Outcome`

**Hash, signature or chain:** certificate store (certs f5).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `recall_interval` | `recall` | clear |  |
| `false_alarm_interval` | `alarms` | judgement | see `false_alarms` |

### `data/detectors/certificates.py` `Standard`

**Hash, signature or chain:** certificate store (certs f5).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `recall_floor` | `recall` | clear |  |
| `false_alarm_ceiling` | `alarms` | judgement | see `false_alarms` |

### `data/readers/incremental.py` `Checkpoint`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |

### `data/readers/incremental.py` `Event`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `event_id` | `identifier` | clear |  |
| `event_time` | `occurred` | judgement | `event_time` is also a `Stamp` enum value; `occurred` keeps the record readable |
| `ingest_time` | `ingested` | clear |  |

### `data/readers/incremental.py` `EventAcknowledgement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |
| `consumer_group` | `consumer` | judgement | Kafka calls it a consumer group; the docstring keeps the term |
| `event_ids` | `events` | clear |  |

### `data/readers/incremental.py` `Settlement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `seen_event_ids` | `seen` | clear |  |

### `data/readers/registry.py` `Observation`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_id` | `source` | clear |  |
| `source_uri` | `uri` | clear |  |
| `snapshot_id` | `snapshot` | clear |  |
| `schema` | `layout` | clear | `schema` shadows `pydantic.BaseModel.schema` (section 5) |
| `schema_hash` | `digests.schema` | judgement | every hash of another object goes under one `digests` object keyed by the hashed thing (rule 2 on the shared suffix; rule 5 needs singletons nested too) |
| `data_hash` | `digests.data` | judgement | see `schema_hash` |
| `raw_source_hash` | `digests.raw` | judgement | see `schema_hash` |
| `row_count` | `rows` | clear |  |
| `captured_at` | `captured` | clear |  |

### `data/readers/streaming.py` `Acknowledgement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |
| `consumer_group` | `consumer` | judgement | Kafka calls it a consumer group; the docstring keeps the term |
| `batch_id` | `batch` | clear |  |

### `data/readers/streaming.py` `Checkpoint`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |
| `snapshot_sha256` | `digests.snapshot` | judgement | see `schema_hash` |
| `watermark_column` | `column` | clear |  |

### `data/readers/streaming.py` `Commitment`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |
| `batch_id` | `batch` | clear |  |
| `sink_receipt` | `receipt` | clear | `Voucher.receipt` precedent |

### `data/readers/streaming.py` `Settlement`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `committed_batch_ids` | `committed` | clear |  |
| `transaction_evidence` | `commitments` | clear | holds `Commitment`s |

### `data/readers/streaming.py` `Voucher`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_identity` | `source` | clear |  |
| `batch_id` | `batch` | clear |  |

## R5 governance, deploy, monitoring, runners


### `deploy/contract.py` `BundleRef`

**Hash, signature or chain:** identity: `Deployment.digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `model_version` | `version` | judgement | rule 1; also clears pydantic's `model_` protected namespace |

### `deploy/contract.py` `Probes`

**Hash, signature or chain:** identity: `Deployment.digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `liveness_path` | `liveness` | clear |  |
| `readiness_path` | `readiness` | clear |  |
| `period_seconds` | `period` | clear |  |
| `timeout_seconds` | `timeout` | clear |  |
| `failure_threshold` | `threshold` | clear |  |
| `startup_grace_seconds` | `grace` | clear |  |

### `deploy/contract.py` `Resources`

**Hash, signature or chain:** identity: `Deployment.digest()` over canonical `to_dict()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `cpu_request` | `requests.cpu` | judgement | Kubernetes `resources.requests/limits` shape (rule 2) |
| `cpu_limit` | `limits.cpu` | judgement | see `cpu_request` |
| `memory_request_mb` | `requests.memory` | judgement | see `cpu_request`; unit in the description |
| `memory_limit_mb` | `limits.memory` | judgement | see `cpu_request` |
| `scratch_mb` | `scratch` | clear |  |
| `read_only_root` | `immutable` | judgement | Kubernetes `readOnlyRootFilesystem`; adjective |
| `run_as_non_root` | `rootless` | judgement | container term for running without root |
| `max_concurrent_requests` | `concurrency` | clear |  |

### `deploy/livetests.py` `Check`

**Hash, signature or chain:** check: live-test evidence is referenced by digest from `deploy.record.Record.evidence`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `evidence_digest` | `digests.evidence` | judgement | see `schema_hash` |
| `source_commit` | `commit` | clear |  |
| `container_digest` | `digests.container` | clear |  |
| `model_digest` | `digests.model` | clear |  |

### `deploy/record.py` `Record`

**Hash, signature or chain:** integrity: HMAC `signature` over `preimage()`; `digest()` feeds the deployment ledger.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `source_commit` | `commit` | clear |  |
| `model_version` | `version` | judgement | rule 1; also clears pydantic's `model_` protected namespace |
| `model_digest` | `digests.model` | clear |  |
| `container_digest` | `digests.container` | clear |  |
| `config_digest` | `digests.config` | clear |  |
| `requested_by` | `requester` | clear |  |
| `approved_at` | `approved` | clear |  |
| `recorded_at` | `recorded` | clear |  |

### `governance/attestation.py` `Attestation`

**Hash, signature or chain:** integrity: HMAC `attestation_signature` over `preimage()`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_id` | `run` | judgement | a reference to a run names the run; on Run and RunManifest it is the record's own id, see overrides |
| `model_manifest_sha256` | `digests.manifest` | clear |  |
| `provenance_sha256` | `digests.provenance` | clear |  |
| `sbom_sha256` | `digests.sbom` | clear |  |
| `signature_present` | `signed` | clear | `BundleRef.signed` precedent (bool) |
| `attestation_signature` | `signature` | clear |  |

### `governance/deployment_ledger.py` `Attestation`

**Hash, signature or chain:** integrity: HMAC `signature`; deployment-ledger hash chain; `question_hash` from `ledger.digest`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `escalation_id` | `escalation` | clear |  |
| `question_hash` | `digests.question` | judgement | see `schema_hash` |
| `name_or_id` | `attestor` | judgement | `attestors` already names the people who attest (`causal.Question`) |
| `key_id` | keep `key_id` | judgement | `key` alone reads as key material on four signed records; JWK/JWS name this `kid` |

### `governance/deployment_ledger.py` `Envelope`

**Hash, signature or chain:** integrity: HMAC `signature`; deployment-ledger hash chain.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `envelope_id` | `identifier` | clear |  |
| `name_or_id` | `attestor` | judgement | `attestors` already names the people who attest (`causal.Question`) |
| `key_id` | keep `key_id` | judgement | `key` alone reads as key material on four signed records; JWK/JWS name this `kid` |

### `governance/keyring.py` `Credential`

**Hash, signature or chain:** check: keyring file; key ids are bound into every signed record.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `key_id` | keep `key_id` | judgement | `key` alone reads as key material on four signed records; JWK/JWS name this `kid` |
| `created_at` | `created` | clear |  |
| `expires_at` | `expires` | clear |  |
| `state_changed_at` | `changed` | clear |  |
| `replacement_key_id` | `successor` | clear |  |

### `governance/keyring.py` `Wrapper`

**Hash, signature or chain:** integrity: HMAC envelope (`value`).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `key_id` | keep `key_id` | judgement | `key` alone reads as key material on four signed records; JWK/JWS name this `kid` |
| `signed_at` | `issued` | judgement | `signed` is a bool on `BundleRef` and (proposed) governance `Attestation`; a time needs another word |

### `governance/loop.py` `Preregistration`

| Old | New | Confidence | Reason |
|---|---|---|---|
| `reference_risk` | `reference` | judgement | `r_ref`; `risk` would collide in meaning with `r_star` |
| `alpha_alarm` | `alarm` | clear |  |
| `delta_promo` | `promotion.delta` | judgement | promotion and rollback each have alpha and delta: two objects (rule 2) |
| `alpha_promo` | `promotion.alpha` | judgement | see `delta_promo` |
| `alpha_rb` | `rollback.alpha` | judgement | see `delta_promo` |
| `delta_rb` | `rollback.delta` | judgement | see `delta_promo` |
| `r_star` | `target` | judgement | target selective risk |
| `c_max` | `escalation` | judgement | largest escalated share of a batch |
| `alarm_gates_retrain` | `retrain` | judgement | boolean: an alarm may trigger a retrain |
| `outcome_window` | `maturity` | judgement | batches after which a prediction has matured |
| `bypass_rate` | `bypass` | clear |  |
| `loss_bound` | `loss` | clear |  |
| `safe_default` | `fallback` | judgement | action for cases the model must not answer |
| `reply_timeout` | `timeout` | clear |  |
| `min_matured` | `matured` | clear |  |
| `challenger_budget` | `budget` | clear |  |
| `coverage_target` | `coverage` | clear |  |
| `novelty_bound` | `novelty` | clear |  |
| `high_impact_actions` | `critical` | judgement | decision values classed high impact |
| `tighten_step` | `step` | clear |  |
| `initial_tau` | `tau` | clear |  |

### `governance/review.py` `Recomputation`

**Hash, signature or chain:** integrity: inside `Signoff.preimage()` as `claims`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `criterion_id` | `criterion` | clear |  |
| `evidence_uri` | `uri` | clear |  |

### `governance/review.py` `Signoff`

**Hash, signature or chain:** integrity: HMAC `signature` over `preimage()` (dict literal: rename the literal keys only through migration).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `release_id` | `release` | clear |  |
| `source_commit` | `commit` | clear |  |
| `clean_clone_digest` | `digests.clone` | clear |  |
| `reviewer_id` | `reviewer` | clear |  |
| `implementer_ids` | `implementers` | clear |  |
| `environment_digest` | `digests.environment` | clear |  |
| `artifact_digests` | `digests.artifacts` | clear |  |
| `observed_at` | `observed` | judgement | `observed` is a value (not a time) on `review.Recomputation` and `controls.Control`; different records |

### `monitoring/incidents.py` `Incident`

**Hash, signature or chain:** identity: incident id hashes a literal payload with key `observed_at` (keep that literal); journal `event_digest` over all event keys.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `incident_id` | `identifier` | clear |  |
| `target_name` | `target` | clear |  |
| `opened_at` | `opened` | clear |  |
| `observed_at` | `observed` | judgement | `observed` is a value (not a time) on `review.Recomputation` and `controls.Control`; different records |
| `alert_route` | `route` | clear |  |
| `run_id` | `run` | judgement | a reference to a run names the run; on Run and RunManifest it is the record's own id, see overrides |
| `rollback_target` | `rollback` | clear |  |
| `acknowledged_at` | `acknowledged` | clear |  |
| `acknowledged_by` | `acknowledger` | judgement | a dictionary word but rare; alternative is nesting `acknowledgement.{at, by}` |
| `resolved_at` | `resolved` | clear |  |
| `resolved_by` | `resolver` | clear |  |
| `evidence_digest` | `digests.evidence` | judgement | see `schema_hash` |

### `monitoring/reference.py` `Baseline`

**Hash, signature or chain:** check: bundle monitoring member, under the manifest checksum.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `output_name` | `name` | judgement | the output column's name; `Baseline` has no other name |
| `reference_metrics` | `metrics` | clear |  |

### `runners/base.py` `RunManifest`

**Hash, signature or chain:** carrier: stores `project_digest`, the anchored identity of `Job.project`; `scripts/trace_model.py` reads `run_id`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `run_id` | `identifier` | judgement | see `Run.run_id` |
| `spec_digest` | `digests.spec` | clear |  |
| `project_digest` | `digests.project` | clear |  |
| `total_cost` | `cost` | clear |  |
| `result_sha256` | `digests.result` | clear |  |
| `started_at` | `started` | clear |  |
| `ended_at` | `ended` | clear |  |

## R6 evaluation and models


### `evaluation/conformal.py` `ConformalCalibrator`

**Hash, signature or chain:** check: bundle member, under the manifest checksum (D5).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `class_scores` | `conditional` | judgement | per-class (Mondrian) scores; `scores` is taken |

### `evaluation/longitudinal.py` `Estimation`

**Hash, signature or chain:** identity: `digest()` over sorted JSON of `to_dict()` (anchored, E1).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `rows_input` | `rows.received` | judgement | three Estimation kinds; nested because `sequential` also has `subjects_*`; `input` is a builtin |
| `rows_used` | `rows.used` | judgement | see `rows_input` |
| `rows_dropped` | `rows.dropped` | judgement | see `rows_input` |
| `raw_input_fingerprint` | `digests.frame` | judgement | hash of the input frame (`imprint(frame)`); `input` is a builtin |

### `evaluation/parameter_estimation/report.py` `Estimation`

**Hash, signature or chain:** identity: `digest()` over sorted JSON of `to_dict()` (anchored, E1).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `rows_input` | `rows.received` | judgement | three Estimation kinds; nested because `sequential` also has `subjects_*`; `input` is a builtin |
| `rows_used` | `rows.used` | judgement | see `rows_input` |
| `rows_dropped` | `rows.dropped` | judgement | see `rows_input` |
| `raw_input_fingerprint` | `digests.frame` | judgement | hash of the input frame (`imprint(frame)`); `input` is a builtin |

### `evaluation/sequential.py` `Estimation`

**Hash, signature or chain:** identity: `digest()` over sorted JSON of `to_dict()` (anchored, E1).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `contrast_estimate` | `contrast.estimate` | judgement | shared prefix becomes an object (rule 2) |
| `contrast_standard_error` | `contrast.se` | judgement | `se` is the codebase word (9 fields) |
| `contrast_interval` | `contrast.interval` | judgement | see `contrast_estimate` |
| `rows_input` | `rows.received` | judgement | three Estimation kinds; nested because `sequential` also has `subjects_*`; `input` is a builtin |
| `rows_used` | `rows.used` | judgement | see `rows_input` |
| `rows_dropped` | `rows.dropped` | judgement | see `rows_input` |
| `subjects_input` | `subjects.received` | judgement | see `rows_input` |
| `subjects_used` | `subjects.used` | judgement | see `rows_input` |
| `subjects_dropped` | `subjects.dropped` | judgement | see `rows_input` |
| `raw_input_fingerprint` | `digests.frame` | judgement | hash of the input frame (`imprint(frame)`); `input` is a builtin |

### `models/modality_lifecycle/checkpoints.py` `Checkpoint`

**Hash, signature or chain:** integrity: HMAC `signature`.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear |  |
| `observed_dataset_hash` | `digests.observed` | clear |  |
| `package_path` | `package` | clear |  |
| `report_path` | `report` | clear |  |
| `completed_stages` | `completed` | clear |  |
| `stage_digests` | `digests.stages` | clear |  |
| `require_independent_ground_truth` | `independent` | judgement | boolean: an independent ground truth is required |
| `manifest_digest` | `digests.manifest` | clear |  |
| `schema_version` | keep `schema_version` | clear | plan section 2 and D2: 8 kinds use `version` for a domain version |

### `models/modality_lifecycle/curators.py` `Curation`

**Hash, signature or chain:** integrity: HMAC `signature`; content digest checked.

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear |  |
| `sample_count` | `samples` | clear |  |
| `dataset_card` | `card` | clear |  |

### `models/modality_lifecycle/reporting.py` `Record`

**Hash, signature or chain:** integrity: HMAC `signature` (sealed report).

| Old | New | Confidence | Reason |
|---|---|---|---|
| `dataset_hash` | `digests.dataset` | clear |  |
| `stage_evidence` | `evidence` | clear |  |

## 7. Summary

| Family (R commit) | Classes | Distinct names | Occurrences | Clear | Judgement | Kept multi-word |
|---|---|---|---|---|---|---|
| R1 charter, custody, ledgers | 22 | 70 | 73 | 31 | 38 | 1 |
| R2 framing, admissibility | 8 | 19 | 20 | 7 | 8 | 4 |
| R3 contracts | 18 | 77 | 84 | 47 | 27 | 3 |
| R4 catalog, readers, detectors | 19 | 45 | 53 | 31 | 13 | 1 |
| R5 governance, deploy, monitoring, runners | 16 | 86 | 99 | 59 | 26 | 1 |
| R6 evaluation, models | 7 | 23 | 33 | 10 | 12 | 1 |
| **All (distinct across families)** | **90** | **298** | **362** | **173** | **116** | **9** |

Per-family distinct counts add up to more than 298, because names such as
`run_id`, `source_commit` and `schema_version` occur in several families.
Clear and judgement are counted once per distinct name. `run_id` and
`check_id` count as judgement (the role exception). 54 of the 298 become
nested keys (`digests.*`, `rows.*`, `subjects.*`, `contrast.*`,
`requests/limits.*`, `tolerances.*`, `promotion/rollback.*`, `sets.*`),
and each one needs `change` and `revert` rather than a plain rename. 58
classes are flagged for hash, signature or chain migration.

### Decisions the owner should make first

1. Ids: by role (`identifier` for a record's own id, the noun for a
   reference), with two exceptions to rule 5 (`run_id`, `check_id`).
2. Hashes: everything under `digests.*`, singletons included (54 nested
   keys, 30 of them hashes), against flat words that break rule 5 for three
   keys.
3. `key_id` kept for security clarity.
4. The `Tariff` cost matrix `c_00`..`c_11` kept as notation.
5. The sealed custody `Manifest`: id lists go under `sets.*` (mirroring
   `AnalysisCharter.sets`), and `embargo_rows -> embargo`. This is the
   riskiest commit (R1), so a flat alternative is
   `exploration/confirmation/embargo/final` with `embargo_rows -> gap`.
