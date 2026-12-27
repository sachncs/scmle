"""The real part of C1: each registered gate's injection on public data.

Faults planted in public tables read from the local caches and reaching
the gate through a run; a gate no run reaches has no injection (`absent`)
and the reason is stored.
"""

import argparse
import pathlib
import tempfile

from benchmarks.evidence.faults import common
from benchmarks.evidence.faults import policies
from benchmarks.evidence.faults import sealing
from benchmarks.evidence.faults import sources
from benchmarks.evidence.faults import splits

CREDIT = "OpenML 29 credit-approval"


CHURNED = "OpenML 40701 churn"


LISTED = "OpenML 42731 house sales by zip code"


BANKED = "OpenML 1461 bank marketing"


MARKET = "a SQLite source of the OpenML 42731 house sales by zip code"


DAILY = "the daily mean price of the OpenML 42731 house sales"


CROWDED = 93
"""Origins of the `origins` fault: a horizon (4 days) apart they need
4 + 92 * 4 + 2 = 374 days, two more than the 372 sale days of `DAILY`."""


SPREAD = 85
"""Days between origins of the `gather` fault: the five origins fit (4 +
4 * 85 + 2 = 346 of 372 days), but the oldest has 28 days up to it, so the
boosted family's first step has 27 rows with a value a day later, below the
two leaves (2 * LEAF = 40 rows) it needs to learn from."""


def backtested(fault: str) -> int:
    """Runs `scmle backtest` on `DAILY`, four days ahead, weekly season.

    Args:
        fault: `crowded` (`CROWDED` origins, the `forecast.origins` fault),
            `spread` (origins `SPREAD` days apart, the `forecast.gather`
            fault) or `none` (five origins one horizon apart).

    Returns:
        The command's exit status.
    """
    from scmle.cli import training

    frame, target, options = common.clean("forecast", "real")
    folder = pathlib.Path(tempfile.mkdtemp(prefix="faults-"))
    frame.to_csv(folder / "daily.csv", index=False)
    planted = {
        "crowded": ["--folds", str(CROWDED)],
        "spread": ["--rolling-horizon", str(SPREAD)],
    }.get(fault, [])
    parser = argparse.ArgumentParser()
    step = training.Backtest()
    step.configure(parser)
    arguments = parser.parse_args(
        [
            str(folder / "daily.csv"),
            "--target",
            target,
            "--time",
            options["timestamp"],
            "--horizon",
            str(options["horizon"]),
            "--period",
            str(options["period"]),
            "--output",
            str(folder / "backtest.json"),
            *planted,
        ]
    )
    return step.execute(arguments)


REAL: dict[str, common.Injection] = {
    "export.onnx.rows": common.Injection(
        "run",
        f"scmle export-onnx of a logistic model of {CREDIT} with no "
        f"held-out rows (verification is the default)",
        common.bind(policies.exported, "unchecked", part="real"),
        common.bind(policies.exported, "checked", part="real"),
        override=common.bind(policies.exported, "unverified", part="real"),
        extra="onnx",
    ),
    "export.onnx.divergence": common.Injection(
        "run",
        f"scmle export-onnx of a logistic model of {CREDIT} whose first "
        "numeric feature is shifted by 1e9, past float32 resolution, "
        "checked on held-out rows",
        common.bind(policies.exported, "offset", part="real"),
        common.bind(policies.exported, "checked", part="real"),
        override=common.bind(policies.exported, "lenient", part="real"),
        extra="onnx",
    ),
    "ingest.cli.unit_verdict": common.Injection(
        "run",
        f"scmle ingest with unit zipcode-month on the zip-code table "
        f"({MARKET})",
        common.bind(sources.command, "zipcode-month", part="real"),
        common.bind(sources.command, "zipcode", part="real"),
    ),
    "ingest.stage.run": common.Injection(
        "run",
        f"signed charter run whose ingest plan declares unit zipcode-month "
        f"on the zip-code table ({MARKET})",
        common.bind(sources.ingesting, "zipcode-month"),
        common.bind(sources.ingesting, "zipcode"),
    ),
    "policy.checkpoints": common.Injection(
        "run",
        f"a reviewer rejects the plan ({CREDIT})",
        common.bind(policies.checkpoint, approve=False, part="real"),
        common.bind(policies.checkpoint, approve=True, part="real"),
    ),
    "leakage.policy": common.Injection(
        "run",
        "a noisy copy of the diabetes target under leakage_policy block",
        common.bind(policies.leak, "block", part="real"),
        override=common.bind(policies.leak, "warn", part="real"),
    ),
    "admissibility.quarantine_all": common.Injection(
        "run",
        f"signed charter run whose only feature copies the {CREDIT} label",
        common.bind(policies.quarantined, attest=False),
        override=common.bind(policies.quarantined, attest=True),
    ),
    "data.unlabeled": common.Injection(
        "run",
        "a tenth of the diabetes target missing, unlabeled block",
        common.bind(policies.unlabeled, "block", part="real"),
        override=common.bind(policies.unlabeled, "ignore", part="real"),
    ),
    "select.serving_limits": common.Injection(
        "run",
        f"max_model_mb 1e-6, three candidates checked ({CREDIT})",
        common.bind(policies.serving, 1e-6, part="real"),
        override=common.bind(policies.serving, 1000.0, part="real"),
    ),
    "select.pareto_front": common.Injection(
        "run",
        f"Pareto selection with max_model_mb 1e-6 ({CREDIT})",
        common.bind(policies.serving, 1e-6, pareto=True, part="real"),
        override=common.bind(
            policies.serving, 1000.0, pareto=True, part="real"
        ),
    ),
    "ingest.reconcile": common.Injection(
        "run",
        f"signed charter run whose reconcile block declares one sale more "
        f"than the source holds ({MARKET})",
        common.bind(sources.ingesting, short=1),
        common.bind(sources.ingesting, short=0),
    ),
    "confirm.single_use": common.Injection(
        "run",
        f"the same signed charter run twice on {CREDIT}",
        common.bind(sealing.rerun, again=True),
        common.bind(sealing.rerun, again=False),
    ),
    "confirm.unseen": common.absent(
        "a frozen candidate's promotion evidence drawn from rows it saw",
        "a run records only the exploration split `X` as seen "
        "(`Ledger.expose`), by every candidate, and no run records an "
        "exposure of `C` or of its row ids, which only the confirmation "
        "opens; the gate is planted only by a direct call",
    ),
    "confirm.reuse_exhausted": common.Injection(
        "run",
        f"a signed thresholdout charter run whose reuse limits allow one "
        f"answer, asked one query per survivor ({BANKED})",
        common.bind(sealing.Exhausted().run, limited=True),
        common.bind(sealing.Exhausted().run, limited=False),
    ),
    "confirm.reuse_journal": common.Injection(
        "run",
        f"a plugin stage leaves a reuse journal of other calls in the run "
        f"directory of a signed thresholdout charter run ({BANKED})",
        common.bind(sealing.replanted, "foreign"),
        common.bind(sealing.replanted, "none"),
    ),
    "confirm.fold_decided": common.absent(
        "a second decision on a confirmation fold of a data identity",
        "no product run decides through the ledger account "
        "(`modes.Account`): its promotions are made by the caller that "
        "holds the frozen candidate, here only the lifecycle benchmark; "
        "the gate is planted only by a direct call",
    ),
    "confirm.fold_opened": common.absent(
        "a second opening of a confirmation fold of a data identity",
        "no product run decides through the ledger account "
        "(`modes.Account`): its promotions are made by the caller that "
        "holds the frozen candidate, here only the lifecycle benchmark; "
        "the gate is planted only by a direct call",
    ),
    "confirm.fold_owner": common.absent(
        "a promotion on a confirmation fold opened for another candidate",
        "no product run decides through the ledger account "
        "(`modes.Account`): its promotions are made by the caller that "
        "holds the frozen candidate, here only the lifecycle benchmark; "
        "the gate is planted only by a direct call",
    ),
    "profile.monotonic_columns": common.Injection(
        "run",
        f"monotonic constraint on categorical A6 ({CREDIT})",
        common.bind(policies.monotonic, "A6", part="real"),
        common.bind(policies.monotonic, "A8", part="real"),
    ),
    "profile.target_and_features": common.Injection(
        "run",
        f"the {CREDIT} label with a constant as its only feature",
        common.bind(policies.featureless, part="real"),
    ),
    "split.event.folds": common.Injection(
        "run",
        f"two customers who stayed, half the rows locked for the test "
        f"({CHURNED} survival)",
        common.bind(splits.stayers, 2, holdout=0.5),
        common.bind(splits.stayers, None, holdout=0.5),
    ),
    "split.event.stratify": common.Injection(
        "run",
        f"a single customer who stayed ({CHURNED} survival)",
        common.bind(splits.stayers, 1),
        common.bind(splits.stayers, None),
    ),
    "split.group.class_complete_folds": common.Injection(
        "run",
        f"the {CREDIT} minority class moved into a single group",
        common.bind(splits.grouped, classes=False, part="real"),
        common.bind(splits.grouped, classes=True, part="real"),
    ),
    "split.group.partition": common.Injection(
        "run",
        f"the sales relabelled into three queries ({LISTED} ranking)",
        common.bind(common.planted, "ranking", "queries", part="real"),
    ),
    "split.task_supported": common.Injection(
        "run",
        f"binary task with validation stratified_events ({CREDIT})",
        common.bind(splits.strategy, "stratified_events", part="real"),
        common.bind(splits.strategy, "stratified", part="real"),
    ),
    "split.enrolled": common.Injection(
        "run",
        f"a stage enrolled under plugin kind `stages` opens the locked test "
        f"set with a guessed token ({CREDIT})",
        common.bind(sealing.peek, "open"),
        common.bind(sealing.peek, "none"),
    ),
    "split.resident.bind": common.Injection(
        "run",
        f"a stage passed in the orchestrator's sequence binds the "
        f"in-process test set before the final evaluation does ({CREDIT})",
        common.bind(sealing.peek, "bind", enrolled=False),
        common.bind(sealing.peek, "none", enrolled=False),
    ),
    "split.resident.open": common.Injection(
        "run",
        f"a stage passed in the orchestrator's sequence opens the "
        f"in-process test set with a guessed token ({CREDIT})",
        common.bind(sealing.peek, "open", enrolled=False),
        common.bind(sealing.peek, "none", enrolled=False),
    ),
    "split.resident.reopen": common.Injection(
        "run",
        f"a completed {CREDIT} run, its evaluation and marker deleted, resumed",
        common.bind(sealing.revisit, "opened"),
        common.bind(sealing.revisit, "none"),
    ),
    "split.resident.journal": common.Injection(
        "run",
        f"a rejected {CREDIT} run resumed after its custody journal's plan "
        "verdict was rewritten",
        common.bind(sealing.revisit, "journal"),
        common.bind(sealing.revisit, "none"),
    ),
    "split.resident.records": common.Injection(
        "run",
        f"a rejected {CREDIT} run resumed after a stage record's seconds "
        "were rewritten",
        common.bind(sealing.revisit, "records"),
        common.bind(sealing.revisit, "none"),
    ),
    "split.rolling.partition": common.Injection(
        "run",
        "rolling validation with horizon_rows longer than the daily mean "
        "price series of OpenML 42731 house sales",
        common.bind(splits.rolling, 500, part="real"),
        override=common.bind(splits.rolling, 10, part="real"),
    ),
    "split.stratified.folds": common.Injection(
        "run",
        f"the {CREDIT} minority class cut to two rows",
        common.bind(splits.scarce, 2),
        common.bind(splits.scarce, None),
    ),
    "split.test_support": common.Injection(
        "run",
        f"the {CREDIT} minority class cut to two rows, both kept for "
        "development under the default test fraction",
        common.bind(splits.unscored, 2, part="real"),
        common.bind(splits.unscored, None, part="real"),
    ),
    "split.stratified.stratify": common.Injection(
        "run",
        "an OpenML 54 vehicle class of a single row",
        common.bind(common.planted, "multiclass", "singleton", part="real"),
    ),
    "split.temporal.holdout": common.Injection(
        "run",
        "the OpenML 42731 house sales of a single sale date",
        common.bind(splits.dated, "tied"),
        common.bind(splits.dated, "none"),
    ),
    "split.temporal.times": common.Injection(
        "run",
        "a missing sale date in OpenML 42731 house sales",
        common.bind(splits.dated, "gap"),
        common.bind(splits.dated, "none"),
    ),
    "split.temporal.entities": common.Injection(
        "run",
        "the OpenML 42731 house sales of three zip codes, each zip code an "
        "entity declared unseen",
        common.bind(splits.dated, "few", "unseen"),
        common.bind(splits.dated, "none"),
        common.bind(splits.dated, "few", "known"),
    ),
    "split.temporal.partition": common.Injection(
        "run",
        "six dated OpenML 42731 house sales",
        common.bind(splits.dated, "short"),
        common.bind(splits.dated, "none"),
    ),
    "split.treatment.folds": common.Injection(
        "run",
        f"two treated customers who left, half the rows locked for the "
        f"test ({CHURNED} uplift)",
        common.bind(splits.churners, 2, holdout=0.5),
        common.bind(splits.churners, None, holdout=0.5),
    ),
    "split.treatment.stratify": common.Injection(
        "run",
        f"a single treated customer who left ({CHURNED} uplift)",
        common.bind(splits.churners, 1),
        common.bind(splits.churners, None),
    ),
    "task.resolve": common.Injection(
        "run",
        "the diabetes target with no non-missing value",
        common.bind(policies.blank, empty=True),
        common.bind(policies.blank, empty=False),
    ),
    "task.auto": common.Injection(
        "run",
        "auto task on the OpenML 40691 wine quality score (integers 3 to 8)",
        common.bind(policies.ambiguous, "auto", part="real"),
        override=common.bind(policies.ambiguous, "regression", part="real"),
    ),
    "task.classification": common.Injection(
        "run",
        "binary_classification declared on the four OpenML 54 vehicle classes",
        common.bind(common.planted, "multiclass", "binary", part="real"),
    ),
    "task.ordinal": common.Injection(
        "run",
        "ordinal_order omits the top OpenML 40691 wine quality score",
        common.bind(policies.ordinal, complete=False, part="real"),
        common.bind(policies.ordinal, complete=True, part="real"),
    ),
    "task.ranking": common.Injection(
        "run",
        f"a negative view grade ({LISTED} ranking)",
        common.bind(policies.ranking, negative=True, part="real"),
        common.bind(policies.ranking, negative=False, part="real"),
    ),
    "task.regression": common.Injection(
        "run",
        f"regression declared on the {CREDIT} text label +/-",
        policies.worded,
    ),
    "task.survival": common.Injection(
        "run",
        f"a negative account length ({CHURNED} survival)",
        common.bind(policies.durations, negative=True, part="real"),
        common.bind(policies.durations, negative=False, part="real"),
    ),
    "task.uplift": common.Injection(
        "run",
        f"the churn outcome stored as yes/no text ({CHURNED} uplift)",
        common.bind(policies.outcome, textual=True, part="real"),
        common.bind(policies.outcome, textual=False, part="real"),
    ),
    "target.columns": common.Injection(
        "run",
        "OpenML 40589 emotions labels shifted by 0.5 (not 0/1)",
        common.bind(common.planted, "multilabel", "labels", part="real"),
    ),
    "target.events": common.Injection(
        "run",
        f"the event column doubled to 0 and 2 ({CHURNED} survival)",
        common.bind(common.planted, "survival", "events", part="real"),
    ),
    "target.treatment": common.Injection(
        "run",
        f"every customer on the international plan ({CHURNED} uplift)",
        common.bind(common.planted, "uplift", "arm", part="real"),
    ),
    "vault.bind": common.Injection(
        "run",
        f"a stage passed in the orchestrator's sequence binds the sealed "
        f"test set of a signed charter run before the final evaluation "
        f"does ({CREDIT})",
        common.bind(sealing.peek, "bind", chartered=True, enrolled=False),
        common.bind(sealing.peek, "none", chartered=True, enrolled=False),
    ),
    "vault.open": common.Injection(
        "run",
        f"a stage passed in the orchestrator's sequence opens the sealed "
        f"test set of a signed charter run with a guessed token ({CREDIT})",
        common.bind(sealing.peek, "open", chartered=True, enrolled=False),
        common.bind(sealing.peek, "none", chartered=True, enrolled=False),
    ),
    "plan.gpu_required": common.Injection(
        "run",
        f"resources.gpu required ({CREDIT})",
        common.bind(policies.gpu, "required", part="real"),
        override=common.bind(policies.gpu, "auto", part="real"),
    ),
    "plan.monotonic": common.Injection(
        "run",
        "monotonic constraints on the OpenML 54 vehicle multiclass task",
        common.bind(policies.multiclass, {"COMPACTNESS": 1}, part="real"),
        override=common.bind(policies.multiclass, {}, part="real"),
    ),
    "budget.minimum_run": common.Injection(
        "run",
        f"a 1 s time budget, below the estimated minimum run ({CREDIT})",
        common.bind(policies.starved, 1, part="real"),
        common.bind(policies.starved, common.BUDGET, part="real"),
    ),
    "estimate.refusal": common.Injection(
        "run",
        "scmle estimate of the diabetes target's slope on bmi, one bmi "
        "value missing",
        common.bind(policies.estimate, missing=True, part="real"),
        common.bind(policies.estimate, missing=False, part="real"),
    ),
    "train.first_trial": common.Injection(
        "run",
        f"the trial window closes after admission at measured preparation, "
        f"before the first trial starts ({CREDIT}; the governor moves the "
        f"run's start back as the first trial asks to start)",
        common.bind(policies.overrun, spent=True, part="real"),
        common.bind(policies.overrun, spent=False, part="real"),
    ),
    "forecast.origins": common.Injection(
        "run",
        f"scmle backtest of {DAILY} with {CROWDED} origins four days "
        "apart, more than its 372 sale days hold",
        common.bind(backtested, "crowded"),
        common.bind(backtested, "none"),
    ),
    "forecast.gather": common.Injection(
        "run",
        f"scmle backtest of {DAILY} with five origins {SPREAD} days apart, "
        "the oldest too early for the boosted family to learn from",
        common.bind(backtested, "spread"),
        common.bind(backtested, "none"),
    ),
    "geospatial.blocks": common.Injection(
        "run",
        f"spatial_block validation with every sale moved to one of three "
        f"sales' places ({LISTED})",
        common.bind(splits.tiled, "stacked", part="real"),
        common.bind(splits.tiled, "none", part="real"),
    ),
    "split.spatial.columns": common.Injection(
        "run",
        f"spatial_block validation with long/lat renamed east/north ({LISTED})",
        common.bind(splits.tiled, "unnamed", part="real"),
        common.bind(splits.tiled, "none", part="real"),
    ),
    "split.spatial.points": common.Injection(
        "run",
        f"spatial_block validation with one sale's latitude missing ({LISTED})",
        common.bind(splits.tiled, "gap", part="real"),
        common.bind(splits.tiled, "none", part="real"),
    ),
    "split.succession.labels": common.Injection(
        "run",
        "grouped_temporal validation of the OpenML 42731 house sales by "
        "sale month, one sale's month missing",
        common.bind(splits.succession, "gap", part="real"),
        common.bind(splits.succession, "none", part="real"),
    ),
    "split.succession.partition": common.Injection(
        "run",
        "grouped_temporal validation of the OpenML 42731 house sales of "
        "three sale months",
        common.bind(splits.succession, "few", part="real"),
        common.bind(splits.succession, "none", part="real"),
    ),
    "split.cohorts.purge": common.Injection(
        "run",
        "the OpenML 42731 house sales written out as a dated document "
        "listing under temporal validation, every sale a chunk of one "
        "document",
        common.bind(splits.cohort, one=True, part="real"),
        common.bind(splits.cohort, one=False, part="real"),
    ),
    "split.resident.anchor": common.Injection(
        "run",
        f"a rejected {CREDIT} run resumed after the last entry of its "
        "custody journal was removed",
        common.bind(sealing.revisit, "truncated"),
        common.bind(sealing.revisit, "none"),
    ),
    "split.resident.lines": common.Injection(
        "run",
        f"a rejected {CREDIT} run resumed after the last line of its "
        "custody journal was cut in half and ended with a newline",
        common.bind(sealing.revisit, "garbled"),
        common.bind(sealing.revisit, "none"),
    ),
}
