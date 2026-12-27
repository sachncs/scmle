"""The simulated part of C1: each registered gate's injection.

Faults planted in simulated 400-row tables and synthetic inputs, through
runs and direct gate calls; `benchmarks.evidence.faults` runs them.
"""

import numpy

from benchmarks.evidence.faults import common
from benchmarks.evidence.faults import folds
from benchmarks.evidence.faults import policies
from benchmarks.evidence.faults import sealing
from benchmarks.evidence.faults import sources
from benchmarks.evidence.faults import splits

INJECTIONS: dict[str, common.Injection] = {
    "export.onnx.rows": common.Injection(
        "site",
        "Bundle.export with no held-out rows (verification is the default)",
        common.bind(policies.exported, "unchecked"),
        common.bind(policies.exported, "checked"),
        override=common.bind(policies.exported, "unverified"),
        extra="onnx",
    ),
    "export.onnx.divergence": common.Injection(
        "site",
        "Bundle.export of a model whose first feature is shifted past "
        "float32 resolution, checked on held-out rows",
        common.bind(policies.exported, "offset"),
        common.bind(policies.exported, "checked"),
        override=common.bind(policies.exported, "lenient"),
        extra="onnx",
    ),
    "ingest.cli.unit_verdict": common.Injection(
        "site",
        "scmle ingest with unit customer-month on a customer table",
        common.bind(sources.command, "customer-month"),
        common.bind(sources.command, "customer"),
    ),
    "ingest.stage.run": common.Injection(
        "site",
        "ingest stage with unit customer-month on a customer table",
        common.bind(sources.stage, "customer-month"),
        common.bind(sources.stage, "customer"),
    ),
    "policy.checkpoints": common.Injection(
        "run",
        "a reviewer rejects the plan",
        common.bind(policies.checkpoint, approve=False),
        common.bind(policies.checkpoint, approve=True),
    ),
    "leakage.policy": common.Injection(
        "run",
        "a noisy copy of the target under leakage_policy block",
        common.bind(policies.leak, "block"),
        override=common.bind(policies.leak, "warn"),
    ),
    "admissibility.quarantine_all": common.Injection(
        "site",
        "the only exploration feature is a copy of the target",
        common.bind(policies.admissibility, attest=False),
        override=common.bind(policies.admissibility, attest=True),
    ),
    "data.unlabeled": common.Injection(
        "run",
        "a tenth of the regression target missing, unlabeled block",
        common.bind(policies.unlabeled, "block"),
        override=common.bind(policies.unlabeled, "ignore"),
    ),
    "select.serving_limits": common.Injection(
        "run",
        "max_model_mb 1e-6, three candidates checked",
        common.bind(policies.serving, 1e-6),
        override=common.bind(policies.serving, 1000.0),
    ),
    "select.pareto_front": common.Injection(
        "run",
        "Pareto selection with max_model_mb 1e-6",
        common.bind(policies.serving, 1e-6, pareto=True),
        override=common.bind(policies.serving, 1000.0, pareto=True),
    ),
    "ingest.reconcile": common.Injection(
        "site",
        "extract one row short of the declared totals",
        common.bind(sources.reconcile, 1),
        common.bind(sources.reconcile, 0),
    ),
    "confirm.single_use": common.Injection(
        "site",
        "a second confirmation on the same ledger and sealed set",
        common.bind(sealing.confirmation, 2),
        common.bind(sealing.confirmation, 1),
    ),
    "confirm.unseen": common.Injection(
        "site",
        "a confirmation whose ledger records that every candidate saw C",
        common.bind(sealing.confirmation, 1, seen=True),
        common.bind(sealing.confirmation, 1, seen=False),
    ),
    "confirm.reuse_exhausted": common.Injection(
        "site",
        "a reusable holdout asked one query past its answers",
        common.bind(sealing.reuse, 4),
        common.bind(sealing.reuse, 3),
    ),
    "confirm.reuse_journal": common.Injection(
        "site",
        "a reusable holdout resumed from a journal of other holdout rows",
        common.bind(sealing.rejournal, foreign=True),
        common.bind(sealing.rejournal, foreign=False),
    ),
    "confirm.fold_decided": common.Injection(
        "site",
        "a second decision on a confirmation fold, from a reopened account",
        common.bind(folds.Folds.decided, fault=True),
        common.bind(folds.Folds.decided, fault=False),
    ),
    "confirm.fold_opened": common.Injection(
        "site",
        "a second opening of a confirmation fold, from a reopened account",
        common.bind(folds.Folds.reopened, fault=True),
        common.bind(folds.Folds.reopened, fault=False),
    ),
    "confirm.fold_owner": common.Injection(
        "site",
        "a promotion on a confirmation fold opened for another candidate",
        common.bind(folds.Folds.claimed, fault=True),
        common.bind(folds.Folds.claimed, fault=False),
    ),
    "profile.monotonic_columns": common.Injection(
        "run",
        "monotonic constraint on a categorical column",
        common.bind(policies.monotonic, "region"),
        common.bind(policies.monotonic, "x1"),
    ),
    "profile.target_and_features": common.Injection(
        "run",
        "the only feature is constant",
        policies.featureless,
    ),
    "split.event.folds": common.Injection(
        "site",
        "one censored row among the development rows",
        common.bind(splits.folds, "events", 1),
        common.bind(splits.folds, "events", 10),
    ),
    "split.event.stratify": common.Injection(
        "run",
        "survival table with a single censored row",
        common.bind(splits.survival, 1),
        common.bind(splits.survival, None),
    ),
    "split.group.class_complete_folds": common.Injection(
        "run",
        "the positive class lives in a single group",
        common.bind(splits.grouped, classes=False),
        common.bind(splits.grouped, classes=True),
    ),
    "split.group.partition": common.Injection(
        "run",
        "ranking table with only three queries",
        common.bind(common.planted, "ranking", "queries"),
    ),
    "split.task_supported": common.Injection(
        "run",
        "binary task with validation stratified_events",
        common.bind(splits.strategy, "stratified_events"),
        common.bind(splits.strategy, "stratified"),
    ),
    "split.resident.bind": common.Injection(
        "site",
        "in-process test set bound twice",
        common.bind(sealing.resident, "bind"),
        common.bind(sealing.resident, "none"),
    ),
    "split.resident.open": common.Injection(
        "site",
        "in-process test set opened with a wrong token",
        common.bind(sealing.resident, "open"),
        common.bind(sealing.resident, "none"),
    ),
    "split.enrolled": common.Injection(
        "site",
        "the seal an enrolled stage sees asked to open the test set",
        common.bind(sealing.sealed, "open"),
        common.bind(sealing.sealed, "none"),
    ),
    "split.resident.reopen": common.Injection(
        "site",
        "run resumed after its journal recorded the test set opened",
        common.bind(sealing.custody, "opened"),
        common.bind(sealing.custody, "none"),
    ),
    "split.resident.journal": common.Injection(
        "site",
        "custody journal with a verdict's reviewer rewritten",
        common.bind(sealing.custody, "edited"),
        common.bind(sealing.custody, "none"),
    ),
    "split.resident.records": common.Injection(
        "site",
        "stage record with its seconds rewritten, then read on resume",
        common.bind(sealing.resumed, "edited"),
        common.bind(sealing.resumed, "none"),
    ),
    "split.rolling.partition": common.Injection(
        "run",
        "rolling validation with horizon_rows longer than the series",
        common.bind(splits.rolling, 500),
        override=common.bind(splits.rolling, 10),
    ),
    "split.stratified.folds": common.Injection(
        "site",
        "one minority row among the development rows",
        common.bind(splits.folds, "stratified", 1),
        common.bind(splits.folds, "stratified", 10),
    ),
    "split.test_support": common.Injection(
        "run",
        "a binary class of two rows, both kept for development",
        common.bind(splits.unscored, 2),
        common.bind(splits.unscored, None),
    ),
    "split.stratified.stratify": common.Injection(
        "run",
        "a multiclass class of a single row",
        common.bind(common.planted, "multiclass", "singleton"),
    ),
    "split.temporal.holdout": common.Injection(
        "site",
        "every dated row on one timestamp",
        common.bind(splits.chronology, "tied"),
        common.bind(splits.chronology, "none"),
    ),
    "split.temporal.times": common.Injection(
        "site",
        "a missing time stamp",
        common.bind(splits.chronology, "gap"),
        common.bind(splits.chronology, "none"),
    ),
    "split.temporal.entities": common.Injection(
        "site",
        "three entities declared unseen for five folds",
        common.bind(splits.chronology, "few", "unseen"),
        common.bind(splits.chronology, "none"),
        common.bind(splits.chronology, "few", "known"),
    ),
    "split.temporal.partition": common.Injection(
        "site",
        "six dated rows for five folds",
        common.bind(splits.chronology, "short"),
        common.bind(splits.chronology, "none"),
    ),
    "split.treatment.folds": common.Injection(
        "site",
        "a treatment-outcome cell of one development row",
        common.bind(splits.folds, "treatment", 1),
        common.bind(splits.folds, "treatment", 10),
    ),
    "split.treatment.stratify": common.Injection(
        "run",
        "uplift table with a single treated success",
        common.bind(splits.uplift, rare=True),
        common.bind(splits.uplift, rare=False),
    ),
    "task.resolve": common.Injection(
        "site",
        "a target with no non-missing value",
        common.bind(policies.resolve, "auto", common.series([numpy.nan] * 10)),
        common.bind(policies.resolve, "auto", common.series([0, 1] * 5)),
    ),
    "task.auto": common.Injection(
        "run",
        "auto task on a five-valued integer target",
        common.bind(policies.ambiguous, "auto"),
        override=common.bind(policies.ambiguous, "regression"),
    ),
    "task.classification": common.Injection(
        "run",
        "binary_classification declared on three classes",
        common.bind(common.planted, "multiclass", "binary"),
    ),
    "task.ordinal": common.Injection(
        "run",
        "ordinal_order omits a label of the data",
        common.bind(policies.ordinal, complete=False),
        common.bind(policies.ordinal, complete=True),
    ),
    "task.ranking": common.Injection(
        "run",
        "a negative relevance grade",
        common.bind(policies.ranking, negative=True),
        common.bind(policies.ranking, negative=False),
    ),
    "task.regression": common.Injection(
        "run",
        "regression declared on a text target",
        common.bind(common.planted, "regression", "text"),
    ),
    "task.survival": common.Injection(
        "run",
        "a negative duration",
        common.bind(policies.durations, negative=True),
        common.bind(policies.durations, negative=False),
    ),
    "task.uplift": common.Injection(
        "run",
        "an uplift outcome stored as text",
        common.bind(policies.outcome, textual=True),
        common.bind(policies.outcome, textual=False),
    ),
    "target.columns": common.Injection(
        "run",
        "a multi-label column that is not 0/1",
        common.bind(common.planted, "multilabel", "labels"),
    ),
    "target.events": common.Injection(
        "run",
        "an event column holding 0 and 2",
        common.bind(common.planted, "survival", "events"),
    ),
    "target.treatment": common.Injection(
        "run",
        "every row treated",
        common.bind(common.planted, "uplift", "arm"),
    ),
    "vault.bind": common.Injection(
        "site",
        "sealed test set bound twice",
        common.bind(sealing.vault, "bind"),
        common.bind(sealing.vault, "none"),
    ),
    "vault.open": common.Injection(
        "site",
        "sealed test set opened with a wrong token",
        common.bind(sealing.vault, "open"),
        common.bind(sealing.vault, "none"),
    ),
    "plan.gpu_required": common.Injection(
        "run",
        "resources.gpu required",
        common.bind(policies.gpu, "required"),
        override=common.bind(policies.gpu, "auto"),
    ),
    "plan.monotonic": common.Injection(
        "run",
        "monotonic constraints on a multiclass task",
        common.bind(policies.multiclass, {"x1": 1}),
        override=common.bind(policies.multiclass, {}),
    ),
    "budget.minimum_run": common.Injection(
        "run",
        "a 1 s time budget, below the estimated minimum run",
        common.bind(policies.starved, 1),
        common.bind(policies.starved, common.BUDGET),
    ),
    "estimate.refusal": common.Injection(
        "run",
        "scmle estimate of a slope whose feature has a missing value",
        common.bind(policies.estimate, missing=True),
        common.bind(policies.estimate, missing=False),
    ),
    "train.first_trial": common.Injection(
        "run",
        "the trial window closes after admission at measured preparation, "
        "before the first trial starts",
        common.bind(policies.overrun, spent=True),
        common.bind(policies.overrun, spent=False),
    ),
    "forecast.origins": common.Injection(
        "site",
        "a backtest of five origins over a panel of ten days",
        common.bind(policies.backtest, "short"),
        common.bind(policies.backtest, "none"),
    ),
    "forecast.gather": common.Injection(
        "site",
        "a backtest whose boosted family lags 20 days on a 30-day panel",
        common.bind(policies.backtest, "lagged"),
        common.bind(policies.backtest, "none"),
    ),
    "geospatial.blocks": common.Injection(
        "run",
        "spatial_block validation with every row at one of three places",
        common.bind(splits.tiled, "stacked"),
        common.bind(splits.tiled, "none"),
    ),
    "split.spatial.columns": common.Injection(
        "run",
        "spatial_block validation with the coordinates named east/north",
        common.bind(splits.tiled, "unnamed"),
        common.bind(splits.tiled, "none"),
    ),
    "split.spatial.points": common.Injection(
        "run",
        "spatial_block validation with one latitude missing",
        common.bind(splits.tiled, "gap"),
        common.bind(splits.tiled, "none"),
    ),
    "split.succession.labels": common.Injection(
        "run",
        "grouped_temporal validation with one row's batch missing",
        common.bind(splits.succession, "gap"),
        common.bind(splits.succession, "none"),
    ),
    "split.succession.partition": common.Injection(
        "run",
        "grouped_temporal validation over three batches",
        common.bind(splits.succession, "few"),
        common.bind(splits.succession, "none"),
    ),
    "split.cohorts.purge": common.Injection(
        "run",
        "a dated document listing under temporal validation, every row a "
        "chunk of one document",
        common.bind(splits.cohort, one=True),
        common.bind(splits.cohort, one=False),
    ),
    "split.resident.anchor": common.Injection(
        "site",
        "custody journal with its last entry removed below its head",
        common.bind(sealing.custody, "truncated"),
        common.bind(sealing.custody, "none"),
    ),
    "split.resident.lines": common.Injection(
        "site",
        "custody journal whose last line is cut in half and ended with a "
        "newline, so it is not JSON",
        common.bind(sealing.custody, "garbled"),
        common.bind(sealing.custody, "none"),
    ),
}
