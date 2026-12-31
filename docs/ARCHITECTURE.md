# SCMLE architecture

SCMLE is a modular monolith with three planes that stay separate. The design
keeps the public surface small, moves variability behind typed contracts, and
lets concrete implementations evolve without making the orchestrator know
about every model, reader, or serving runtime.

| Plane | Decides / does | Code |
| --- | --- | --- |
| Control | what to do, when and why | `scmle.pipeline` (orchestrator, stages, state machine, planner, search) |
| Execution | transformations, training, tuning, evaluation | `scmle.data`, `scmle.preparation`, `scmle.models`, `scmle.optimization`, `scmle.runtime` |
| Evidence | artifacts, measurements, decisions, provenance | `scmle.artifacts`, `scmle.assurance`, `scmle.storage`, `scmle.monitoring`, `scmle.governance`, `scmle.inference` |

Packages are layered: each imports only the layers below it, and packages on
one row (siblings) do not import each other. The import-linter contract in
`pyproject.toml` enforces the order with no exceptions, and a new package
fails it until it is placed in a row.

| Layer (top first) | Packages |
| --- | --- |
| 1 | `cli`, `rehearsal` (the demo and fault harnesses) |
| 2 | `serving` (prediction servers, service runtime), `workflow` |
| 3 | `operations`, `runners` |
| 4 | `api` |
| 5 | `deploy`, `pipeline` (the run), `security`, `trail` |
| 6 | `governance` |
| 7 | `monitoring` |
| 8 | `artifacts` |
| 9 | `causal`, `decision` |
| 10 | `assurance` (ledger, charter, detectors, custody, coverage, ...), `explainability`, `inference` (scoring) |
| 11 | `evaluation` |
| 12 | `models` |
| 13 | `preparation` (fold-local preprocessing, sampling, task wrappers) |
| 14 | `data` |
| 15 | `storage` (object and experiment stores) |
| 16 | `envelope`, `optimization`, `runtime` (randomness, limits, budgets, workers), `unsupervised` |
| 17 | `certificates`, `contracts`, `durability` |

Modules interact only through the typed contracts in `scmle.contracts`.

## The run

`Orchestrator` walks a tuple of `Stage` objects under a `Tracker`
(`CREATED -> VALIDATING -> PROFILING -> PLANNING -> TRAINING -> SELECTING ->
TESTING -> PACKAGING -> COMPLETED`, with `FAILED`, `CANCELLED`, `BLOCKED` as
exits). Each transition is an event in `events.jsonl` and a row update in the
tracking database. `Tracker` is the tabular table on the one state machine,
`runtime.state.Machine`, which the modality lifecycle and the workflow
executor drive with tables of their own. The pipeline engine
(`pipeline.engine.Pipeline`) orders and runs the stages and hands each
finished one to an `Archive`: the run directory's stage records, the
modality lifecycle's signed checkpoint, or the workflow executor's object
store (`workflow.executor.records.Bucket`).

1. **Ingest** accepts common open tabular formats (CSV/TSV, JSON records,
   newline-delimited JSON, Parquet, Feather/Arrow), pandas/Arrow-compatible
   in-memory tables, and bounded streaming sources. It fingerprints the data
   and maps infinities to missing values (reported as findings).
2. **Profile** resolves the task, splits the data (`Partitioner`) behind a
   `Lockbox`, then classifies columns (`Family`) and raises leakage
   *hypotheses* (value association, outcome-dependent recording) from the
   development rows only.
3. **Plan** asks the `Planner` (a chain of `Refiner`s) for candidates,
   recording every included, rejected and deferred technique.
4. **Train** screens the planned compatible `Model`s within the time
   budget (what was cut is in the plan), then evaluates data
   strategies (`Strategy`), tunes the winners with pruned search, and
   assembles a cross-fitted stack. Every candidate is a complete pipeline
   (preprocessing + estimator) evaluated on the same folds, in parallel via an
   `Executor`, with failure isolation and checkpoints.
5. **Select** ranks by cross-validation (`Selector`) and applies serving
   constraints (size, p95 latency) measured on the running machine.
6. **Test** refits the frozen candidate, optimizes the decision threshold on
   out-of-fold predictions, opens the locked test set exactly once, and runs
   diagnostics (confusion, calibration, thresholds, residuals, permutation
   importance).
7. **Package** writes the signed model bundle (schema, checksums, monitoring
   reference profile), leaderboard, decision log and HTML report.

## Governance

* **Policy checkpoints** (`Reviewer`) gate the run after planning and
  after selection. The selection gate fires *before the test set is opened*.
  Every verdict is a `policy.approved` / `policy.rejected` event.
* **Audit events** record the feature set and exclusions (`features.selected`),
  the split (`split.created`), the frozen selection (`selection.frozen`) and
  the single release of the test set (`test.opened`).
* **Data-access ledger** (`diagnostics/data_access.json`) states what every
  fitted operation could see and *verifies* it against the split manifest.
* **Resource governor** applies CPU / time / memory limits and reports, per
  limit, how it was enforced and what was observed. Under the default
  `enforcement="hard"` every trial runs supervised in its own process and is
  killed at a hard time ceiling or memory limit; after the trials, each
  diagnostic of the final evaluation runs in a served process
  (`scmle.runtime.deadline.Server`) that is killed once it has run
  `diagnostics.MARGIN` times its share plus `summary.STALL_SECONDS`, or at
  the suite's end, and reports `skipped` saying so;
  `enforcement="cooperative"` only stops new trials from starting.
* **Replay verification** (`Project.verify`) classifies a rerun as
  `exact`, `comparable` or `different`.

## Raw-data ingestion

`scmle.assurance.ingest` sits before the single table that the run starts from.
Statistics about tables (counts, distinct counts, keys, inclusion) are
aggregate queries run in the source, because a sample cannot confirm a
universal statement. Rows are pulled only by `profile.Reading.untorn`,
which needs a total order and rejects a read whose snapshot token or rows changed.
Another table is read only through `asof_view.View.visible`, which
returns rows recorded at or before the target row's cutoff; `synthesize`
imports no connector or reader, so it never reads a table except through a
view. What the view cannot know is whether the recorded time is true, so
every feature carries the weakest tier among the tables it reads. Keys,
links and entity matches are statements about the snapshot read, with their
measures; an unlabelled entity resolution is `unverified`. A charter run with
an `ingest` block calls it (`scmle.pipeline.synthesis`); when the block
carries an `entity` sub-block the resolved entity becomes the split's group
column.
The charter run reads SQLite only (`stores.Store.opener`); another
SQL backend is open. DuckDB would run locally without a server, but it is not
a dependency or a CI extra, so none was added.

## Leakage guarantees

* The test partition is held by `Lockbox`; it opens once, with a token
  issued after selection.
* Preprocessing, resampling, calibration and stacking are fitted *inside*
  each training fold because they are part of the candidate estimator.
* Thresholds are chosen from out-of-fold validation predictions only.
* Strategy and ensemble decisions are made on validation folds that keep the
  original distribution.
* Confidence intervals on the test metric resample the independent units of
  observation (rows, whole groups, or contiguous time blocks).
* `tests/leakage` proves it: rewriting the test partition's labels and
  features leaves every trial, fold score and selection unchanged.

Known, documented limit: only the target is looked at before the split (to
resolve the task and, for stratified splits, to choose the test rows).
Profiling, feature selection, leakage detection and the dataset fingerprint
use the development partition alone; `tests/leakage` checks that a leak
present only in the test rows is not a profile finding.

### Leakage screen

Leakage suspicion comes from `scmle.assurance.admissibility.screen`, not from a
fixed cutoff, and it also runs when there is no charter (the development rows
are then all it has). Per candidate column it computes a cross-fitted
held-out skill (AUC, or R^2 for a continuous target) with an exact permutation
p-value, permuting within groups or time blocks when they are known; a
missing-value test against the target (Fisher or chi-square with Cramer's V,
or the permutation scheme with groups); and a record-purity test for a value
captured only for some outcomes. All p-values form one family adjusted by
Benjamini-Yekutieli at `alpha = 0.05` (exact arithmetic). A column is a
*suspect* only if it is significant and the lower confidence bound of its
effect size exceeds the pre-registered ceiling (0.95 for skill, 0.9 for the
association measures); significance alone is not leakage, because strong
legitimate predictors are significant.

Guaranteed: under the null of no association, and conditional on the model and
fold choices, the chance of any false alarm is at most `alpha`, and the false
discovery rate of the significant list is at most `alpha` under arbitrary
dependence between columns. The screen does not tell a legitimate strong
predictor from a leak (that needs provenance), has little power below the
ceiling, and sees a leak spread over several columns only for pairs of
two-level columns, tested jointly while there are no more pairs than
columns; a leak over three or more columns, or over two columns with more
levels, is not seen.

`leakage="block"` (opt-in; the default is `warn`) blocks the run on any
suspect, and on a screen that could not check its columns. The published
certificates (`scmle/assurance/admissibility/screen_certificates.json`, produced by
`python -m benchmarks.qualification.screen_certify --write`) are evidence
about the screen, reported in the notes; they decide nothing. Each run also
screens a copy of its rows with one planted leak of each kind and records
which plants were found, so a clean result says which kinds of leak it would
have missed. Called directly (`Scanner.screen`, without gates), the screen is
descriptive: a suspect is reported with its p-values as a warning and nothing
is blocked.
The result is in `dataset_profile.json` under `leakage`.

## Extension points and polymorphism

Add a focused implementation of a contract; no core edits are needed. The
framework uses polymorphism where it buys a real product capability: model
families, data readers, split strategies, execution backends, diagnostics, and
serving adapters can vary behind the same lifecycle. It intentionally avoids
deep wrapper hierarchies and speculative interfaces; a contract should own a
decision boundary, not merely rename a function call.

| To add | Subclass | Register |
| --- | --- | --- |
| a file format | `tabular.Reader` | `Loader(readers=...)` |
| a column family | `Family` | `columns.Family.kinds` |
| a feature operation | `Operation` | set `name`; `Operation.registry` |
| a synthetic-data generator | `Synthesizer` | `Generator.generator` |
| a validation protocol | `Partitioner` | `splitting.STRATEGIES` |
| a model family | `Model` | `plugins.REGISTRY.enrol(plugins.Kind.ESTIMATORS, ...)`, `Catalog.register` or the `scmle.models` entry point |
| a metric | `Metric` | `plugins.REGISTRY.enrol(plugins.Kind.METRICS, ...)` |
| a data strategy | `Strategy` | subclass with a `name` (`Strategy.registry`) |
| a planning policy | `Refiner` | `Planner(chain=...)` |
| a search algorithm | `Optimizer` | `Optimizer.registry` |
| a selection rule | `Selector` | `Orchestrator(policy=...)` |
| a diagnostic | `Diagnostic` | `suite.run_suite(suite=...)` |
| an executor | `Executor` | `execution.select` |
| a tracker | `Store` | `Orchestrator(tracker=...)` |
| a serving surface | `Server` | direct use |
| a workflow stage | `Stage` | `Orchestrator(stages=...)` or `plugins.REGISTRY.enrol(plugins.Kind.STAGES, ...)` |

Every kind of extension is enrolled in one registry,
`scmle.runtime.plugins.REGISTRY`, under a `plugins.Kind`: `ESTIMATORS`,
`METRICS`, `READERS`, `DETECTORS`, `STAGES` or `TRANSFORMERS`. A package
advertises items through the kind's entry-point group (`plugins.GROUPS`:
`scmle.models`, `scmle.metrics`, `scmle.readers`, `scmle.detectors`,
`scmle.stages`, `scmle.transformers`), and `REGISTRY.discover(kind)` loads,
vets and reports them, so a broken plugin is logged and skipped rather than
raised. The model catalog discovers `scmle.models` itself; enrolled metrics
join the metric catalog and enrolled stages the standard stage sequence. A
`plugins.REGISTRY` is the only enrolment path: the forwarders
`models.registry.adopt`, `extensions` and `deregister` were removed.

An adapter from the `scmle.models` entry point, or an estimator added with
`custom.Registration.register`, must pass `scmle.models.conformance.Audit`
or it is not registered. `Catalog.register` does not run the check; call
`Audit(adapter).comply()` yourself on an adapter you register that way.

## Conventions

Google Python style (80 columns, Google docstrings, module imports), checked
by `ruff` and `mypy`. No identifier, attribute or file name starts with an
underscore (`tests/unit/test_conventions.py`).

## Concurrency

The public API can be called from several threads of one process, including
on the free-threaded build (`tests/unit/test_thread_safety.py`).

* **Registries.** `plugins.REGISTRY` holds one lock for every kind.
  `custom.Registration.register` / `plugins.REGISTRY.withdraw`
  (the `estimators` shelf) and `register_metric`
  (`Repertoire`) check and change under a lock, so a duplicate name has
  exactly one winner. Readers take a snapshot: `Catalog.stock`
  copies the user adapters once, and `Repertoire` replaces its tables
  rather than editing them, so a run that is scoring never sees a metric
  vanish halfway. A registration made while a run is in flight may or may
  not be visible to that run; register before you start.
* **Runs.** Each `Project.run()` owns its context, run directory (made
  with an atomic `mkdir`) and seeded random state, so parallel runs give the
  results a sequential run with the same seed gives. Runs that share an
  `output_dir` share one `experiments.sqlite`, whose connections are
  per call. `launcher.Launcher.preforked` reference-counts its change to
  `VECLIB_MAXIMUM_THREADS` so overlapping trials restore the original value.
* **Prediction.** `Bundle.predict`, `predict_proba` and `score` only
  read the bundle. `remember` (series history) is serialized by
  `history_lock`; `calibrate` and other methods that replace fitted parts are
  setup steps, not safe to run beside predictions.
* **Files.** `durability.disk.latch(path)` gives every writer of one file the
  same re-entrant lock, and `durability.disk.append` appends whole records.
  The model registry store, lifecycle state, incident journal, alert
  journal, prediction log and SQLite schema migration use them. Their
  read-modify-write steps (assign a version, move an alias, chain an
  incident event, dedupe an alert) are one critical section each.
* **Lazy singletons.** `worker.Client.shared()` creates the PyTorch worker
  client once; requests to the worker are serialized by its own lock.

Limits: locks are per process. Separate processes writing one registry,
journal or run directory are not coordinated (SQLite and `os.replace` keep
single files intact, but a read-modify-write can still lose an update).
`Understudy` and `Keyring` are thread safe; the
`Embedder` cache and `optuna` verbosity live in worker or global state that
only a single caller drives. One `Context` is not safe to share between
two threads: give each thread its own. Registry locks are never held while a
user estimator runs, but a `Maintainer.review` holds its state lock for the
whole retrain.

## Confined plugin stages

Stages enrolled through `plugins.REGISTRY` run `Confined`
(`scmle.pipeline.stages.defaults`). In their `describe` and `execute`, and
in the `apply` of every product they make or that a resume restores for
them, they see a `Seal` in place of the locked test set: `mint`, `bind`
and `open` are refused (gate `split.enrolled`), and each refusal is
recorded in the run's custody journal as a `refused` entry before it
raises (`tests/unit/test_plugin_custody.py::TestPluginCustody::test_an_enrolled_stage_cannot_open_the_locked_set`). Their products are a same-named sealed subclass of the product
class, held on the board under the original class. Stages passed with
`Orchestrator(stages=...)` are not confined.
