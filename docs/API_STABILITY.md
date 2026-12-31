# API stability

The project is currently `0.1.0b1`. The package root exports nothing but
`__version__`: every public name is imported from the module that defines it,
for example `scmle.api.project.Project`. There is one name and one import path
for each thing.

The pinned names, by module, are:

* `scmle.api.project.Project`, `scmle.artifacts.results.Run` and
  `scmle.artifacts.bundle.Bundle` for lifecycle, artifacts and inference
  (`Bundle.load(...).predict(...)`);
* `scmle.api.clustering.Segmentation` (`fit`, `evaluate`) for
  clustering, and `scmle.api.erasure` (`Forgetting`, `Retirement`,
  `Deletion`, `Subject`, `Receipt`, `RetiredError`) for erasure;
* `Registration` in `scmle.models.custom` and `Repertoire` (its
  `CATALOG.enrol`) in `scmle.evaluation.metrics`, for extension.

`tests/fixtures/public_api.json` (schema version 2) lists every pinned name
under its module with the digest of its signature, and
`scripts/check_api_compatibility.py` and `tests/unit/test_api_surface.py` check
it. Removing or changing a pinned name requires a changelog entry, a migration
note, and a deliberate versioning decision. Other names in `scmle.pipeline`,
`scmle.data`, `scmle.models` and the other packages are extension surfaces for
advanced users, but their concrete internals are not stable until they are
pinned or documented as a contract.

## Qualification types

The data-qualification records and helpers live below the pinned top-level API
and are extension surfaces until promoted: `scmle.contracts.qualification`
(`Check`, `Claim`, `Certificate`, `Tier`, `Decision`, `Subset`),
`scmle.assurance.ledger.budget` (`Alpha`, the error budget, and the budget functions) and
`scmle.runtime.randomness` (keyed random streams). Rule: new qualification names
are added without touching any entry in `tests/fixtures/public_api.json`, and
a name is pinned only deliberately, with a changelog entry (a review rule) and
a regenerated snapshot (`scripts/check_api_compatibility.py --write`).
`tests/unit/test_qualification_api_rule.py::TestQualificationApiRule::test_no_previously_pinned_name_changed` enforces the first half, and `tests/unit/test_qualification_api_rule.py::TestQualificationApiRule::test_new_types_are_not_package_root_names` that no qualification name is pinned at the package root.

One deliberate change to the pinned surface: `Project` gained the optional
keyword `charter` (default `None`, so every existing call is unchanged) and the
snapshot was regenerated for that single entry. The charter and custody
modules (`scmle.assurance.charter`, `scmle.assurance.custody`) are extension surfaces
like the other qualification modules.

## Leakage screen

The profiler's fixed leakage cutoffs (`LEAK_ASSOCIATION`, `MISSINGNESS_LEAK`,
the `leakage_findings` method and the `"leakage"` string match that drove
`leakage="block"`) are gone. `leakage` (once `leakage_policy`) keeps its
values and meaning at the top level (`Project(...)` and the snapshot in
`tests/fixtures/public_api.json` are unchanged); what blocks is now a typed
result, `Portrait.blockers`, from the permutation screen in
`scmle.assurance.admissibility.screen`. Behaviour changes that users may notice:
in a run every suspect may block, for binary, multiclass and regression
targets alike, whatever the state of the certificates, which are evidence
and decide nothing (an earlier version blocked only on a mechanism with a
passing certificate, which was binary classification alone), the screen
also reports a value recorded only for some outcomes
when most rows are blank, and `Portrait` gained the optional field
`leakage` (default empty) and its `encode` key. The fingerprint keeps its
keys: `target_association` is still computed as a descriptive statistic with
no cutoff, and `risk.leakage_hypotheses` now counts screen suspects instead of
cutoff hits, so stored fingerprints of data that crossed a retired cutoff can
differ in that one count.

`Project` gained the optional keyword `leakage_attestations` (default
`None`, so every existing call is unchanged), `Config` the field of the
same name, and the CLI the flag `--attestations`; the snapshot in
`tests/fixtures/public_api.json` was regenerated for the `Project` entry
alone. In a charter run the leakage test is now the screen above instead of
the earlier cross-fitted skill scan, so a charter run and a run without one
flag the same columns, and a certified suspect is quarantined unless a valid
attestation keeps it.

`Project` gained the optional keywords `baseline_column` and `framing_draft`
(both default `None`, so every existing call is unchanged), `Dataset` the
fields of the same names, and the CLI the flags `--baseline` and
`--draft` on `plan`, `run` and `resume`; `tests/fixtures/public_api.json`
was regenerated for the `Project` entry alone. `scmle claims list` prints
claims registered by hash after the bivariate ones, and `scmle claims verify`
gained one step, present only when a claim was registered.

`Project` gained the optional keyword `ingest_plan` (default `None`),
`Dataset` the field of the same name, and the CLI the flag `--ingest`;
the charter gained the optional field `ingest` (format 7) and a charter
without it keeps its hash. `tests/fixtures/public_api.json` was regenerated
for the `Project` entry alone. Charter format 8 adds the optional
`entity` and `reconcile` sub-blocks of `ingest`
(`scmle.assurance.charter.ingest.Entity`, `Expectation`, extension
surfaces); a format 7 ingest charter keeps its hash and signature.
Charter format 9 adds the optional `subgroups` field of the causal block
(`scmle.assurance.charter.causal.Subgroup`, an extension surface) and the
optional `attestors` and `attestations` fields
(`scmle.assurance.charter.causal.Attestor`, `scmle.causal.identification.attest`);
a format 4 causal charter keeps its hash and signature. The `subgroups` key
of `identification_report.json` gained `gate`, `statement_gate` and a per
hypothesis `certified_size`, and the summary in `causal_claims.json` a `gate`;
`scmle.causal.identification.certified.Gate` and `Gate.decide` are
additions (extension surfaces).

Charter format 10 adds the optional `uncertainty` block
(`scmle.assurance.charter.uncertainty.Uncertainty`, an extension surface; the
snapshot is unchanged); a charter of format 9 or older keeps its hash and
signature.

Charter format 11 adds the optional `coverage_on_confirmation` field (stored
as `confirmatory` since Stage B) of the `uncertainty` block (an extension
surface, `scmle.assurance.charter.uncertainty.Uncertainty`; a format 10 charter
keeps its hash and signature, both pinned). `scmle.assurance.coverage_confirm`,
`coverage.Coverage.undercovered`, `coverage_slices.Gate.read` and `Gate` are additions (extension
surfaces); the per-slice records of `coverage_report.json` gained `flag`,
`flag_p_value` and `flag_certified`, and the slice summary `flagged`,
`flag_margin` and `flag_gate`. `claims verify` gained the step "coverage claim
on C: registered, recomputed, status matches". The snapshot is unchanged.

`scmle.governance.uncertainty_feed.Feed` is an addition (an
extension surface; the snapshot is unchanged).

`scmle.operations.rollout_hook.Hook` and
`Maintainer.revert` are additions (extension surfaces), as
are `Maintainer.delegate` (called by `Hook`; it makes
the bootstrap rules of `review` and `revertible` descriptive, and a
manager without a bound hook behaves as before) and
`Hook.review` and `Hook.revertible`; the
deployment ledger gained the row kinds `rollout_experiment`,
`rollout_assignment` and `rollout_decision`, and a ledger without them loads unchanged.

`Project` gained the optional keyword `baseline_subject` (`frozen_rule`,
the default, or `selected_model`), `Dataset` the field of the same name, and
`plan`, `run` and `resume` the flag `--comparator`; `tests/fixtures/public_api.json`
was regenerated for the `Project` entry alone.

`Project` gained the optional keywords `logged_action_column` and
`propensity_column` (default `None`), `Dataset` the fields of the same names,
and the CLI the flags `--action` and `--propensity`;
`tests/fixtures/public_api.json` was regenerated for the `Project` entry
alone. A charter run with a decision block now also writes `decision_report.json`,
`policy_value.json` and, with a rollout plan, `rollout_design.json` and
`rollout_decisions.jsonl`.

Uncertainty (F12). `Bundle.predict_set` gained the optional argument
`conditional` (default `None`, the previous behaviour). `conformal.json` gained
`conditional` (stored as `class_scores` before Stage B); bundles saved earlier
load and answer pooled queries, and `conditional="class"` raises for them. `ForecastMetric` gained the field
`scale` and the kinds `mase_same_rows` and `mase_insample`. The metric named
`mase` is unchanged and is the same-rows score (the model's error divided by
the no-change error on the evaluation rows); it is not the usual MASE and is
not comparable with published values. Use `proper_scores.Observed.mase` or
`mase_insample` for that: they match the M4 MASE when `season` is the series' M4 frequency (12 monthly, 4 quarterly, 24 hourly, 1 otherwise; docs/LITERATURE_CHECK.md), and the M5 competition published the RMSSE, not MASE. The `interval_coverage` reliability check now
requires coverage of at least 0.88 instead of 0.85.

Closed loop (F13). No entry of the pinned surface changed.
`Watcher.performance` gained the optional arguments `propensity` and
`maturity` (default `None`, the previous behaviour). With a propensity, the
labelled rows are resampled with probability proportional to `1 / propensity`
before the metrics are computed, a seeded approximation of a weighted metric;
with a maturity mask only matured rows count. The retraining step of
`Maintainer` now holds fresh rows out by time (the schema's time column)
or by whole groups when the champion's schema has them, instead of a random
shuffle; plain tables are shuffled as before. `scmle.monitoring.sequential_tests`,
`scmle.monitoring.labels`, `scmle.governance.escalation`,
`scmle.governance.deployment_ledger`, `scmle.governance.never_list`,
`scmle.governance.loop` and the command `scmle loop` are extension surfaces
like the other qualification modules. A `Preregistration` does not let an alarm
retrain unless `retrain` is set, and it should be set only when
`python -m benchmarks.qualification --check loop` lists the detection-delay
gate H2 as passed for the policy's settings (today it is descriptive).
`Registry` gained the optional `guard` and `scope` arguments, the
method `attach` and the optional `guard_detail` of `promote`; without a
guard behaviour is unchanged.

Causal identification (F10). No entry of the pinned surface changed.
`scmle.assurance.charter.contracts.Estimand` gained the optional field
`causal` (`scmle.assurance.charter.causal.Question`, with `Control` and
`Confounding`); it is omitted from the record when unset, so charters of
format 1 to 3 keep their hash and signature, and a charter that carries it is
format 4 (an older wrapper carrying it is refused). `Edict` gained the
member `refuse_claim`. `scmle.causal.identification` (`select`, `aipw`, `did`,
`iv`, `rd`, `synth`, `sensitivity`, `battery`, `tier`, `run`, `certified`) is
an extension surface like the other qualification modules.

Decision layer (F11). `scmle.decision` and `scmle.assurance.charter.decision` are
extension surfaces like the other qualification modules; none of their
names is pinned in `tests/fixtures/public_api.json`. The charter
gained the optional field `decision` (format 5); a charter without it keeps
its hash. `choose_decision_threshold` takes the threshold from the charter's
cost model when the charter has a decision block and the task is binary, even
if `decision.threshold_objective` is `none`; without a block it behaves as
before. `evaluation.json` gained the keys `net_benefit` (null without a block)
and, inside `decision`, `f11`. `scmle.assurance.ledger.budget` gained
`Decision` (then `DecisionBudget`), `enroll` and `watch` (then
`start_rollback_monitor`).

## Deployment contract

`scmle.deploy.contract` is an extension surface, not a top-level export. It
holds the typed deployment spec (`Deployment` with `Image`,
`Bundle`, `Secret`, `Resources`, `Probes`), `Runtime` (whose
`audit` checks a `Deployment` against it) and the `Provider` base class that a runtime
adapter written by a user implements.
The snapshot's `surfaces` block pins the signature of each name above, and
`scripts/check_api_compatibility.py` reports `surface added`, `surface
removed` and `surface contract changed` for it. The spec format is
versioned (`SPEC_FORMAT`); `Deployment.decode` refuses any other format.

## Security surface

`scmle.security.tokens`, `scmle.security.jwt`, `scmle.security.access`
and `scmle.security.audit` are extension surfaces like
`scmle.deploy.contract`: token verification (`jwt.Verifier`,
`tokens.Keystore`, `tokens.Key`, `tokens.Revocations`, `jwt.Principal`),
the request gateway (`Gateway`, `Limiter`, `DeniedError`) and the audit
log (`Log`) are pinned in the snapshot's `surfaces` block. Behaviour changes to existing classes:
`HttpServing` gained the keyword-only `gateway` and refuses a non-loopback
`host` without one; `ModalityHttpServing` kept its constructor, gained
`protect`, and `start` refuses a non-loopback `host` without a gateway.
The deployment ledger gained the row kind `audit`.

## Governed-data surface

`scmle.data.store` (`objectstore`, `snapshot`, `quality`,
`processing`) and `scmle.runtime.retry` are extension surfaces pinned in the
snapshot's `surfaces` block. Pinned
signatures avoid function-valued defaults (a `None` default is resolved in the
body), because a function's repr carries an address and would make the
snapshot differ between runs.

Phase 6 renamed the pinned data-store names to single words, with no alias:

| Old name | New name |
|---|---|
| `snapshot.DataContract` | `snapshot.Contract` |
| `snapshot.ReadLog` | `snapshot.Log` |
| `snapshot.SnapshotReader` | `snapshot.Reader` |
| `snapshot.SnapshotRecord` | `snapshot.Record` |
| `quality.QualityGate` | `quality.Gate` |
| `quality.QualityGateError` | `quality.GateError` |
| `processing.IncrementalProcessor` | `processing.Processor` |

The fields of `processing.Processing` and `quality.Assessment` changed with
them; [RENAMES](RENAMES.md) lists every renamed member.

Phase 6 lane `models` renamed these pinned names, with no alias:

| Old name | New name |
|---|---|
| `parameter_estimation.BayesianPrior` | `parameter_estimation.Prior` |
| `parameter_estimation.ParameterEstimate` | `parameter_estimation.Estimate` |
| `parameter_estimation.estimate_parameters` | `parameter_estimation.Estimator.infer` |
| `longitudinal.PeriodATE` | `longitudinal.Period` |
| `sequential.PeriodDiagnostics` | `sequential.Diagnostics` |
| `sequential.RegimeEstimate` | `sequential.Estimate` |
| `metrics.register_metric` | `metrics.CATALOG.enrol` |
| `custom.register_estimator` | `custom.Registration.register` |
| `custom.unregister_estimator` | `plugins.REGISTRY.withdraw` |
| `modality.ModalitySampleDecoder` | `modality.Decoder` |

Phase 6 lane `pipeline` renamed these pinned names, with no alias:

| Old name | New name |
|---|---|
| `continuous.ContinuousEvaluation` | `continuous.Evaluation` |
| `continuous.RetrainDecision` | `continuous.Decision` |
| `continuous.RetrainPolicy` | `continuous.Policy` |
| `continuous.TrainingHistory` | `continuous.History` |
| `continuous.post_promotion_check` | `continuous.Scorecard.reassess` |
| `notify.WebhookSender` | `notify.Sender` |
| `notify.verify_signature` | `notify.verify` |
| `signals.SignalMonitor` | `signals.Monitor` |
| `signals.SignalThresholds` | `signals.Thresholds` |
| `spool.MetricsSpool` | `spool.Spool` |
| `modality_lifecycle.ExtensionCurator` | `kinds.dossier.Extension` |
| `modality_lifecycle.LifecycleCancelledError` | removed with the lifecycle (below) |
| `definition.CatchUp` | `definition.Backfill` |
| `definition.StepKind` | `definition.Kind` |
| `definition.standard_workflow` | `definition.Workflow.scaffold` |
| `executor.StepContext` | `executor.Context` |

The fields, methods and keywords of `Step`, `Workflow`, `Retries`, `Window`,
`Monitor`, `Thresholds`, `Sender`, `Delivery`, `Measurement`, `Outcome`,
`Runner`, `Extension` and `Predictor` changed with them;
[RENAMES](RENAMES.md) lists
every renamed member.

Phase 6 lane `rest` renamed these pinned names, with no alias:

| Old name | New name |
|---|---|
| `contract.BundleRef` | `contract.Bundle` |
| `contract.ImageRef` | `contract.Image` |
| `contract.SecretRef` | `contract.Secret` |
| `contract.SecretSource` | `contract.Source` |
| `contract.conformance_problems` | `contract.Runtime.audit` |
| `control.ControlPlane` | `control.Platform` |
| `control.RuntimeUnconfirmed` | `control.UnconfirmedError` |
| `release_state.ReleaseRegistry` | `release_state.Registry` |
| `release_state.ReleaseState` | `release_state.State` |
| `release_state.RuntimeDisagrees` | `release_state.DisagreementError` |
| `gate.GateDecision` | `gate.Decision` |
| `gate.ImageScan` | `gate.Scan` |
| `gate.model_digest_of` | `gate.Candidate.fingerprint` |
| `record.read_record` | `record.Record.read` |
| `record.write_record` | `record.Record.write` |
| `livetests.http_fetch` | `livetests.Transport.open` |
| `livetests.run_checks` | `livetests.Session.check` |
| `tokens.RevocationList` | `tokens.Revocations` |
| `tokens.sign_hs256` | `tokens.sign` |
| `access.RateLimiter` | `access.Limiter` |
| `access.gateway_from_environment` | `access.assemble` |
| `access.require_authentication_for` | `access.insist` |
| `objectstore.LocalObjectStore` | `objectstore.Disk` |
| `objectstore.ObjectMeta` | `objectstore.Metadata` |
| `objectstore.RetryingStore` | `retrier.Retrier` |
| `base.CostBudget` | `base.Budget` |
| `base.CostRate` | `base.Rate` |
| `base.RunManifest` | `base.Manifest` |
| `roles.RoleStore` | `roles.Store` |
| `roles.check_distinct` | `roles.Identities.check` |
| `roles.check_separation` | `roles.Role.separate` |
| `checkpoint.CheckpointStore` | `checkpoint.Store` |
| `non_tabular.UnsupportedNonTabularModelError` | `capabilities.UnsupportedError` |
| `predict.load_model` | `bundle.Bundle.load` (`scmle.api.predict` is removed) |
| `project.ModalityProject` | `project.Modality` |

The fields, methods and keywords of `Project` (its configuration keywords,
such as `output_dir`, now `directory`), `Modality`, `Curator`, `Modeler`,
`Scope`, `Estimation`, `Run`, `Bundle`, `Job`, `Manifest`, `Store`,
`Disk`, `Retrier`, `Gateway`, `Verifier` and the deploy contract classes
changed with them, as did `Bundle.export_onnx` (now `Bundle.export`);
[RENAMES](RENAMES.md) lists every renamed member.

The phase 6 close of `scmle/data` renamed the pinned field
`snapshot.Contract.key_columns` to `snapshot.Contract.keys`, with no alias.
The phase 6 close of the models lane renamed the pinned class
`modality.ModalityHttpServing` to `modality.Service`, with no alias, and
`conformal.ConformalCalibrator` (in the signatures of `Bundle`) to
`conformal.Calibrator`.
The phase 6 close of the pipeline lane renamed fields and keywords of the
pinned `continuous.Policy` (`min_outcomes`, `max_age_days`,
`cooldown_batches` are `outcomes`, `staleness`, `cooldown`),
`recovery.Fault` (`local_limits`, `cloud_needs` are `caveats`,
`requirements`), `spool.Spool` (`batch_size` is `size`) and
`definition.Schedule` (`interval_seconds`, `start_epoch`, `catch_up`,
`max_catch_up` are `interval`, `start`, `backfill`, `burst`), with no
alias; the written schedule keys are unchanged.
The phase 6 close of the remaining packages renamed the pinned field
`base.Budget.max_cost` (and its keyword) to `ceiling`, with no alias; the
job record still writes `max_cost`.
Wave B super-round 3 moved these pinned functions onto classes, with no
alias: `metrics.register(name, score_function, greater_is_better,
task_types, response_method, replace)` is
`metrics.CATALOG.enrol(name, function, maximize, kinds, method, replace)`
(`metrics.Repertoire`), and `forecasting.backtest`, `forecasting.run`,
`forecasting.origins`, `forecasting.contenders` and `forecasting.spacing` are
`forecasting.Backtest.roll`, `Backtest.run`, `forecasting.Rolling.origins`,
`forecasting.Spec.contenders` and `Spec.spacing`.
`tests/fixtures/public_api.json` was regenerated for these entries;
[RENAMES](RENAMES.md) lists every member they moved.

Lane 3.5 then moved the configuration's attributes to their stored
single-word names (`Config.data.time_column` is `Config.data.time`,
`Config.config_hash()` is `Config.digest()`, ...) and the last compound
`Project` keywords: `memory_limit_gb` is `limit`, `memory_budget_gb` is
`memory` and `time_as_feature` is `temporal`.
`tests/fixtures/public_api.json` was regenerated for the `Project` entry
alone. The old names are removed, with no alias: an old `Project` keyword
or attribute (also those lane `rest` renamed) raises `TypeError` or
`AttributeError`, and an old configuration field, CLI flag or `gates.toml`
variable is refused. The configuration hash (`Config.digest`) is computed on
the current layout.

## Non-tabular opt-in

Breaking: `scmle.api.project.Modality` now requires the keyword-only
`experimental_opt_in=True`, as `Modeler` already did; without it the
constructor raises `capabilities.UnsupportedError` (it raised
`non_tabular.UnsupportedError`, now removed). `Modality` also gains
`Modality.train(budget)`. `non_tabular.consent(experimental_opt_in,
modality: str)` replaces `consent(experimental_opt_in, capability: Scope)`:
it takes the serialised modality name instead of the scope.
`non_tabular.vet` gains an optional `cancellation` argument (default `None`,
so existing calls are unchanged). `tests/fixtures/public_api.json` was
regenerated for the `Modality` entry, together with
`scmle.evaluation.sequential.Config`, which gained the `trimming` field.

Breaking: `scmle.pipeline.modality_lifecycle` is removed, with no alias.
Its preparers moved to the kinds path and its lifecycle is gone:

| Old name | New name |
|---|---|
| `modality_lifecycle.<Preparer>` (for example `DocumentPreparer`) | `kinds.preparers.<module>.<Class>` (for example `kinds.preparers.document.Document`) |
| `modality_lifecycle.Preparer`, `Batch`, `Partitions` | `kinds.prepared.Preparer`, `Batch`, `Partitions` |
| `modality_lifecycle.Extension` | `kinds.dossier.Extension` |
| `non_tabular.UnsupportedError` | `capabilities.UnsupportedError` |
| `Lifecycle`, `Predictor`, `Record`, `Checkpoint`, `Cancellation`, `AbortedError` | removed |
| `Modality.declaration` | removed |

`Modality.run` now returns a verified `kinds.package.Model`, which
`kinds.package.Model.load(adapter, directory / "model", key)` loads again.
An extension (`modalities.Bespoke`) preparer can no longer be trained:
`Modality` refuses it with `capabilities.UnsupportedError` because no kind
is registered for it (`tests/unit/test_modality_project.py::TestModalityProject::test_modality_project_refuses_an_extension_without_a_kind`); `Curator` still curates it. See
changelog.d/lifecycle.md.

## Sequential estimation

Breaking: in `scmle.evaluation.sequential`, `estimator.select(matrices,
policy)` lost its `periods` argument, since `trimming="crump"` then
trimmed on the first period's propensity alone, with one entry in
`Trimming.thresholds` (the first period); that rule was superseded, as
the next paragraph says. `estimator.compare` takes `(cumulative, fits)`,
the fitted propensity models its sandwich variance needs. See
changelog.d/propensity.md.

Breaking: `estimator.select(matrices, policy, regimes)` takes the target
and comparator treatments, and `trimming="crump"` trims every period on
the regimes' propensities, so `Trimming.thresholds` has one entry per
period. The regime and contrast covariance is now
`sandwich.jackknife(sandwich.Stack(...))`, the HC3 one-step jackknife;
`sandwich.propagate` remains the uncorrected influence. `weighting.solve`
and `weighting.predict` are new. See changelog.d/propensity.md.

Breaking: the regime means and covariance are now the cross-fitted AIPW
of `sequential.augmentation` (`augment`, `audit`, `partition`, `FOLDS`),
with influence-function variance. `weighting.overlap(covariates,
propensity, period, minimum, periods)` refuses only beyond the fit's
sampling error (`weighting.SUPPORT`) and returns the count within it (`tests/unit/test_sequential_aipw.py::TestSequentialAipw::test_a_propensity_confidently_outside_the_support_is_refused`).
`weighting.confound` moved from `estimator`. `estimator.accumulate`
returns per-period overlap counts instead of fits, and
`estimator.compare` takes `cumulative` alone. `weighting.referee` is
removed in favour of `augmentation.audit`. `sequential.sandwich` is no
longer used by `Estimator`. See changelog.d/aipw.md.

## Training runners

`scmle.runners` (`base`, `local`, `spawn`, `roles`, `checkpoint`,
`reproducibility`) is an extension surface pinned like the others; the
entrypoint, project workload and fakes are not pinned.

## Workflow surface

`scmle.workflow.definition` (`Workflow`, `Step`, `Kind`, `Schedule`,
`Backfill`), `executor` (`Executor`) and `schedule` (`Scheduler`) are
extension surfaces pinned like the others.

## Release surfaces

`scmle.deploy.gate` (`admit`, `certify`, `Candidate`, `Decision`, `Scan`,
`fingerprint`), `record` (`Record`), `livetests` (`check`,
`Target`, `CheckResult`, `Response`, `fetch`), `observation`
(`Observation`, `Traffic`), `control` (`Platform`, `confirm`,
`expecting`, `Polling`) and `scmle.deploy.release_state` (`Registry`, `State`,
`Outcome`, `Reconciliation`, `Finding`, `DisagreementError`) are extension
surfaces pinned like the others. The release manifest loader (`release`) is
not pinned. The `deployment` row kind of the
deployment ledger and the `release_state.json` file are additions; existing
ledgers and registries load unchanged.

## Operations surfaces

`scmle.operations.signals` (`Monitor`, `Signal`, `Thresholds`,
`Window`, `Category`, `Status`), `classify` (`Classification`,
`Verdict`), `notify` (`Sender`, `Notifier`, `Signature`,
`Request`, `Delivery`) and `continuous` (`Evaluation`,
`Policy`, `Trigger`, `Decision`, `Indicator`, `Scorecard`, `Holdback`,
`Replacement`, `History`, `Dataset`), `recovery` (`Fault`, `Objective`, `Measurement`,
`Result`, `Runner`) and `spool` (`Spool`, `Flush`) are extension
surfaces pinned like the others. The metrics
registry, the log writer, the cost report and the response desk are not
pinned.

## Trail surface

`scmle.trail` (`builder.Builder`, `chain.Chain`, `chain.Verification`,
`show.Page`, `trace.Finding`) and
the command `scmle trail` are an extension surface pinned like the others.
The trail file format (`format` 1 in `trail.json`), the finding kinds and the
layout of `inputs.json` are documented in [TRAIL](TRAIL.md); a change to them
needs a new `format`. The submodules (`records`, `inputs`, `outcomes`,
`reports`, `trace`, `chain`) are not pinned.

The project will not claim a stable v1 API until its release, compatibility,
security, and operational evidence is complete.

## Bundle migration

Bundle format 10 is the current format. The single-word class and attribute
names of phase 6 (formats 5 to 10), the package layering (format 4) and the
class renames before it (format 3) changed the module path, class name or
attribute stored in every bundle, so a bundle written by an earlier build
(format 9 to 1)
cannot be loaded or migrated: `Bundle.load` refuses it
with an error that says to retrain and save again. A bundle whose pickled
members name a module or class this build does not have is refused the same
way, with `ArtifactError` (`tests/unit/test_unit_bundleparts.py::TestUnitBundleparts::test_unpickle_explains_a_member_from_another_build`). The
loader has no option that reads an earlier format: `allow_legacy_format` was
removed with the other backward-compatibility paths.

## Stored records

Every stored record kind reads one schema version, the one this build
writes. The record migrations (`records.Migration`, `records.History`,
`records.Nested`, each kind's `migrations`, `former` and `LEGACY` layouts),
the version-1 anchors (`Record.anchor`, `Config.anchor` over the
version-1 keys, `Test.anchor`, the custody manifest's version-1 seal),
`scmle records upgrade`, `scmle store adopt` (`Tenancy.adopt`) and the
tracking database's column migration (`Sqlite.migrate`) are removed, with
no alias. A record at another version is refused with `InputError` (or the
kind's `ConfigError`/`ArtifactError`) naming both versions; a tracking
database created without a current column is refused with `ArtifactError`.
Hashes and signatures are computed over the current layout: the
configuration hash, the charter hash and its signature, the custody
manifest seal, the survivor fingerprint, the curation digest, the serving
schema digest, the approval signature and the deployment record and
specification digests changed once and are stable from here.
`records.Spelling` (field names to stored keys, `write` and `read`) and
`records.Version` (`load`, `strip`, `stamp`, `check`) are the layer that
remains.
