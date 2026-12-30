"""Fault injections of the policy, task, selection and export gates.

Each function plants one gate's guarded condition (or its pass path, or its
fault under the documented override) and runs it end to end or calls the
gate's site directly.
"""

import argparse
import json
from pathlib import Path
import tempfile
import types
from typing import Any

import numpy
import pandas

from benchmarks.evidence.faults import common
from benchmarks.evidence.refusal import simulation
from scmle.contracts import data
from scmle.contracts import tasks


def checkpoint(approve: bool, part: str = "simulated") -> Any:
    """Runs a project with one reviewer at the planning state.

    Args:
        approve: The reviewer's verdict.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)
    return common.launch(
        frame, target, checkpoints=(common.reviewer(approve),), **options
    )


def leak(policy: str, part: str = "simulated") -> str | None:
    """Runs a planted target copy under a leakage policy.

    Args:
        policy: `block` (the fault) or `warn` (the override).
        part: `simulated` (a 600-row binary table) or `real` (the real
            regression table, whose numeric target can be copied).

    Returns:
        The recorded warning under `warn`, or None if nothing names it.
    """
    if part == "simulated":
        frame, target, options = simulation.plant("binary", 600, "leak")()
    else:
        frame, target, options = common.clean("regression", part)
        simulation.spoil(frame, target, "leak")
    options["leakage"] = policy
    with common.listening() as heard:
        common.launch(frame, target, **options)
    found = [t for t in heard.texts if "leak" in t.lower()]
    return found[0][:200] if found else None


def ignore(*arguments: Any) -> None:
    """Accepts and drops a call a stand-in context receives.

    Args:
        *arguments: Ignored.
    """
    del arguments


def admissibility(attest: bool) -> str | None:
    """Calls the admissibility stage on a table whose only feature leaks.

    The stage runs the real `qualify.Qualification.run` (leakage screen,
    certificates, attestations) on an exploration view whose single feature is a
    copy of the target; the run context and charter are minimal stand-ins
    holding only what the stage reads.

    Args:
        attest: Whether a valid attestation file keeps the column (the
            documented override).

    Returns:
        The ledger check that records the attestation, or None.
    """
    from scmle.assurance.admissibility import attestations
    from scmle.assurance.admissibility import provenance
    from scmle.assurance.admissibility import qualify
    from scmle.pipeline.stages import profiling
    from scmle.pipeline.stages import screening
    from scmle.pipeline.stages import surveying

    scope = "c" * 64
    rng = numpy.random.default_rng(common.SEED)
    target = pandas.Series(rng.integers(0, 2, 500), name="y")
    features = pandas.DataFrame({"copy": target.to_numpy() * 1.0})
    with tempfile.TemporaryDirectory() as folder:
        path = None
        if attest:
            item = attestations.Affidavit(
                column="copy",
                attestation=provenance.Attestation(
                    attestor="A. Owner",
                    role="data owner",
                    statement="recorded before the moment",
                    evidence="ticket FAULT-1",
                    date="2026-01-01",
                    scope=scope,
                    expires="2099-12-31",
                ),
                seconds=3600.0,
            )
            path = Path(folder) / "attestations.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": attestations.VERSION,
                        "attestations": [item.encode()],
                    }
                ),
                encoding="utf-8",
            )
        spec = types.SimpleNamespace(
            attestations=None if path is None else str(path),
            data=types.SimpleNamespace(
                group=None, time=None, cutoff=None, known={}
            ),
        )
        made: dict[type, Any] = {
            screening.Screen: types.SimpleNamespace(ingest=None),
            surveying.Portrait: types.SimpleNamespace(
                profile=types.SimpleNamespace(
                    plan=data.Blueprint(numeric=("copy",), categorical=())
                )
            ),
        }
        context: Any = types.SimpleNamespace(
            services=types.SimpleNamespace(spec=spec),
            journal=types.SimpleNamespace(write=ignore, emit=ignore),
            get=made.__getitem__,
        )
        charter: Any = types.SimpleNamespace(
            estimand=types.SimpleNamespace(kind="predictive", causal=None),
            seed=0,
            digest=scope,
        )
        view = types.SimpleNamespace(features=features, target=target)
        found = profiling.Profiling().qualify(
            context, tasks.Task.BINARY, charter, view, ()
        )
    rows = [c for s, c in found.checks if s == qualify.ATTESTATION_SOURCE]
    if not rows:
        return None
    return f"ledger check {rows[0].identifier}, tier {rows[0].tier.value}"


def unlabeled(policy: str, part: str = "simulated") -> str | None:
    """Runs a regression with a tenth of the target missing.

    Args:
        policy: `block` (the fault) or `ignore` (the override).
        part: Where the table comes from (see `clean`).

    Returns:
        The curation note that records the set-aside rows, or None.
    """
    frame, target, options = common.clean("regression", part)
    simulation.spoil(frame, target, "unlabeled")
    run = common.launch(frame, target, unlabeled=policy, **options)
    if "set aside" not in common.text(run, "curation_report.json"):
        return None
    return f"curation_report.json: rows set aside (policy {policy})"


def serving(
    megabytes: float, pareto: bool = False, part: str = "simulated"
) -> str | None:
    """Runs a binary task under a model-size limit.

    Args:
        megabytes: The limit; 1e-6 no model meets.
        pareto: Whether to choose on the Pareto front.
        part: Where the table comes from (see `clean`).

    Returns:
        The decision-log entry that records the choice under the limit.
    """
    frame, target, options = common.clean("binary", part)
    limit = tasks.Selection(size=megabytes, depth=3, pareto=pareto)
    run = common.launch(frame, target, selection=limit, **options)
    log = common.text(run, "diagnostics/decision_log.json")
    for phrase in ("within serving limits", "fastest within"):
        if phrase in log:
            return f"decision_log.json: {phrase} (max_model_mb {megabytes})"
    return None


def monotonic(column: str, part: str = "simulated") -> Any:
    """Runs a binary task with a monotonic constraint on one column.

    Args:
        column: A categorical column (the fault: `region` simulated,
            `A6` real) or a numeric one (`x1`, `A8`).
        part: Where the table comes from (see `clean`; the simulated table
            has the mixed shape).

    Returns:
        The completed run.
    """
    if part == "simulated":
        frame, target, options = simulation.simulate(
            "binary", common.ROWS, common.SEED, "mixed"
        )
    else:
        frame, target, options = common.clean("binary", part)
    return common.launch(frame, target, constraints={column: 1}, **options)


def featureless(part: str = "simulated") -> Any:
    """Runs a binary task whose only feature is constant.

    Args:
        part: Where the target comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)
    frame = pandas.DataFrame({"constant": 1.0, target: frame[target]})
    return common.launch(frame, target, **options)


def starved(seconds: float, part: str = "simulated") -> Any:
    """Runs a binary task under a time budget.

    Args:
        seconds: The budget; 1 s cannot fit the minimum run (the fault),
            `BUDGET` can.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", part)

    def adjust(config: tasks.Config) -> tasks.Config:
        resources = config.resources.model_copy(update={"budget": seconds})
        return config.model_copy(update={"resources": resources})

    return common.launch(frame, target, adjust=adjust, **options)


def overrun(spent: bool, part: str = "simulated") -> Any:
    """Runs a binary task whose trial window may close before its first trial.

    Training checks the minimum run at the measured preparation seconds
    (`budget.minimum_run`) before its first chunk, so a preparation that
    overran the budget is refused there. The first-trial gate is the second
    stop, for a window that closes after that admission and before the
    first trial starts (a stall, or a first trial slower than its estimate).

    Args:
        spent: Whether the run's start is moved back by the whole budget
            when the first trial asks to start, after the admission at
            measured preparation (the fault).
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    import scmle.api.project
    from scmle.pipeline.stages import training
    from scmle.runtime import limits

    class Stalled(limits.Governor):
        """A governor whose trial window closes as the first trial asks."""

        def skip(self, first: bool) -> str | None:
            """Moves the run's start back before the first trial, then checks.

            Args:
                first: True for the first trial.

            Returns:
                What `limits.Governor.skip` returns.
            """
            if first:
                self.started -= common.BUDGET
            return super().skip(first)

    class Late(training.Training):
        """Training whose trial window closes before its first trial."""

        def execute(self, board: Any) -> Any:
            """Stalls the governor when `spent`, then trains.

            Args:
                board: The run's board.

            Returns:
                What the training stage returns.
            """
            if spent:
                board.regulator.__class__ = Stalled
            return super().execute(board)

    frame, target, options = common.clean("binary", part)
    project = scmle.api.project.Project(
        data=frame,
        target=target,
        budget=common.BUDGET,
        directory=tempfile.mkdtemp(prefix="faults-"),
        **{**common.FAST, **options},
    )
    project.orchestrator.stages = tuple(
        Late() if isinstance(stage, training.Training) else stage
        for stage in project.orchestrator.stages
    )
    return project.run()


def resolve(
    task: tasks.TaskRequest, target: pandas.Series, **fields: Any
) -> Any:
    """Resolves a task request against a target column.

    Args:
        task: The request.
        target: The target values.
        **fields: Further `Dataset` fields.

    Returns:
        The resolved task.
    """
    import scmle.data.validation.target

    resolver = scmle.data.validation.target.Resolver.choose(
        common.spec(task, **fields)
    )
    return resolver.resolve(target)


def blank(empty: bool) -> Any:
    """Runs the real regression, optionally with every target value missing.

    Args:
        empty: Whether to blank the whole target.

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("regression", "real")
    if empty:
        frame[target] = numpy.nan
    return common.launch(frame, target, **options)


def worded() -> Any:
    """Runs regression declared on the real binary table's text label.

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("binary", "real")
    return common.launch(frame, target, **{**options, "task": "regression"})


def ambiguous(task: str, part: str = "simulated") -> str | None:
    """Runs a task on a small-cardinality integer target.

    Args:
        task: `auto` (the fault) or `regression` (the override).
        part: `simulated` (a regression target cut into five integers) or
            `real` (the real wine quality score, integers 3 to 8).

    Returns:
        The saved task request, the record of the explicit choice.
    """
    frame, target, options = common.clean(
        "regression" if part == "simulated" else "ordinal", part
    )
    label = frame[str(target)]
    if part == "simulated":
        frame[target] = pandas.qcut(label, 5, labels=False).astype(int)
    else:
        frame[target] = pandas.to_numeric(label).astype(int)
        options = {k: v for k, v in options.items() if k != "order"}
    options["task"] = task
    run = common.launch(frame, target, **options)
    return f"config.json: task {common.configured(run)['task']}"


def ordinal(complete: bool, part: str = "simulated") -> Any:
    """Runs an ordinal task whose listed order omits a label.

    Args:
        complete: Whether the order lists every label.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("ordinal", part)
    if not complete:
        options["order"] = list(options["order"])[:-1]
    return common.launch(frame, target, **options)


def ranking(negative: bool, part: str = "simulated") -> Any:
    """Runs a ranking task, optionally with one negative grade.

    Args:
        negative: Whether to plant a negative grade.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("ranking", part)
    if negative:
        frame.loc[0, target] = -1
    return common.launch(frame, target, **options)


def durations(negative: bool, part: str = "simulated") -> Any:
    """Runs a survival task, optionally with a negative duration.

    Args:
        negative: Whether to plant a negative duration.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("survival", part)
    if negative:
        frame.loc[0, target] = -1.0
    return common.launch(frame, target, **options)


def outcome(textual: bool, part: str = "simulated") -> Any:
    """Runs an uplift task, optionally with a text outcome.

    Args:
        textual: Whether the outcome is text.
        part: Where the table comes from (see `clean`).

    Returns:
        The completed run.
    """
    frame, target, options = common.clean("uplift", part)
    if textual:
        frame[target] = numpy.where(frame[target] == 1, "yes", "no")
    return common.launch(frame, target, **options)


def gpu(policy: str, part: str = "simulated") -> str | None:
    """Runs a binary task under a GPU policy.

    Args:
        policy: `required` (the fault on a machine without a usable GPU
            adapter) or `auto` (the override).
        part: Where the table comes from (see `clean`).

    Returns:
        The saved policy, the record of the override.
    """
    frame, target, options = common.clean("binary", part)

    def adjust(config: tasks.Config) -> tasks.Config:
        resources = config.resources.model_copy(update={"gpu": policy})
        return config.model_copy(update={"resources": resources})

    run = common.launch(frame, target, adjust=adjust, **options)
    found = common.configured(run)["resources"]["gpu"]
    return f"config.json: resources.gpu {found}"


def multiclass(
    constraints: dict[str, int], part: str = "simulated"
) -> str | None:
    """Runs a multiclass task with monotonic constraints.

    Args:
        constraints: The constraints; any on multiclass is the fault, none
            is the override.
        part: Where the table comes from (see `clean`).

    Returns:
        The saved constraints, the record of the relaxed setting.
    """
    frame, target, options = common.clean("multiclass", part)
    run = common.launch(frame, target, constraints=constraints, **options)
    saved = common.configured(run)["data"]["monotonic"]
    return f"config.json: data.monotonic {saved}"


def estimate(missing: bool, part: str = "simulated") -> Any:
    """Runs `scmle estimate` on a regression slope, end to end.

    The table is written to a CSV file and the declaration (a gaussian
    linear slope of the target on one feature, the default `reject` policy
    for missing values) to JSON; the command reads both, as a user's call
    does.

    Args:
        missing: Whether one value of the feature is missing (the fault).
        part: `simulated` (feature `x1`) or `real` (the diabetes table,
            feature `bmi`).

    Returns:
        The command's exit status.
    """
    from scmle.cli import training

    frame, target, ignored = common.clean("regression", part)
    feature = "x1" if part == "simulated" else "bmi"
    frame = frame[[feature, target]].copy()
    if missing:
        frame.loc[0, feature] = numpy.nan
    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    data = folder / "data.csv"
    frame.to_csv(data, index=False)
    declared = folder / "estimand.json"
    declared.write_text(
        json.dumps(
            {
                "estimand": {
                    "name": "slope",
                    "outcome": target,
                    "population": "the declared dataset",
                    "likelihood": "gaussian",
                    "features": [feature],
                    "assumptions": ["the conditional mean is linear"],
                },
                "policy": {"estimator": "linear"},
            }
        ),
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    step = training.Estimation()
    step.configure(parser)
    arguments = parser.parse_args(
        [
            str(data),
            "--estimation",
            str(declared),
            "--output-dir",
            str(folder / "out"),
        ]
    )
    return step.execute(arguments)


def quarantined(attest: bool) -> str | None:
    """Runs a signed charter whose only feature copies the real label.

    The table keeps the real binary label and one feature, its 0/1 copy
    with normal noise of scale 0.01 (as `simulation.spoil` plants a leak), so
    rows are not exact duplicates; the charter is the C8 search's
    (`bypass.charter`).

    Args:
        attest: Whether a valid attestation for the copy, scoped to the
            charter's hash, is passed (the documented override).

    Returns:
        The run file that records the attestation, or None.
    """
    from benchmarks.evidence import bypass
    from scmle.assurance.admissibility import attestations
    from scmle.assurance.admissibility import provenance
    from scmle.assurance.charter import sealing

    frame, target, options = common.clean("binary", "real")
    first = frame[target].iloc[0]
    noise = numpy.random.default_rng(common.SEED).normal(0, 0.01, len(frame))
    exact = (frame[target] == first).astype(float)
    copied = pandas.DataFrame({"copy": exact + noise, target: frame[target]})
    lab = bypass.Lab(Path(tempfile.mkdtemp(prefix="faults-")))
    path = bypass.charter(lab)
    if attest:
        scope = sealing.File(path=path).read(bypass.KEY).digest
        item = attestations.Affidavit(
            column="copy",
            attestation=provenance.Attestation(
                attestor="A. Owner",
                role="data owner",
                statement="recorded before the moment",
                evidence="ticket FAULT-1",
                date="2026-01-01",
                scope=scope,
                expires="2099-12-31",
            ),
            seconds=3600.0,
        )
        filed = lab.folder / "attestations.json"
        filed.write_text(
            json.dumps(
                {
                    "schema_version": attestations.VERSION,
                    "attestations": [item.encode()],
                }
            ),
            encoding="utf-8",
        )
        options = {**options, "attestations": filed}
    with bypass.environ(SCMLE_SIGNING_KEY=bypass.KEY):
        run = common.launch(copied, target, charter=path, **options)
    for written in sorted(Path(run.directory).rglob("*.json")):
        body = written.read_text(encoding="utf-8")
        if "attest" in body and '"copy"' in body:
            return f"{written.name}: attestation of column copy"
    return None


# Rows held out from the model for the ONNX gates: at least the row floor
# (`export.ROWS`, 299), the rest trains the model.
HELD_OUT = 300
# Shift planted in the first numeric feature for the divergence fault: at
# 1e9 the float32 spacing is 64, wider than the feature's spread (a few
# units), so the graph's float32 inputs lose what the float64 pipeline
# scores on; measured on 2026-12-02 the graph differs by 0.71 in
# probability, against a tolerance of 6.1e-5.
OFFSET = 1e9
# Tolerance of the divergence gate's override: a probability differs by at
# most 1, so this passes any graph; the manifest records it.
LENIENT = 1.0


def exported(fault: str, part: str = "simulated") -> Any:
    """Exports a logistic model of a binary table as an ONNX graph.

    The model is fitted on the rows not held out and saved as a bundle;
    the simulated part exports it through `Bundle.export`, the real
    part through the `scmle export-onnx` command on the saved bundle.

    Args:
        fault: `unchecked` (no held-out rows given: the fault the row floor
            blocks, verification being the default), `checked` (`HELD_OUT`
            held-out rows: the pass path of both gates), `unverified` (the
            check skipped: the row floor's override), `offset` (`HELD_OUT`
            rows, the first numeric feature shifted by `OFFSET`: the fault
            the divergence gate blocks) or `lenient` (that shift under the
            tolerance `LENIENT`: the divergence gate's override).
        part: `simulated` (a generated table of `ROWS` plus `HELD_OUT`
            rows) or `real` (`CREDIT`, see `clean`).

    Returns:
        The export manifest's record of the skipped check (`unverified`)
        or of the tolerance (`lenient`); otherwise the path written or the
        exit status.
    """
    import scmle.artifacts.bundle
    from scmle.cli import delivery
    import scmle.models.registry
    from scmle.preparation import preprocessing

    if part == "simulated":
        frame, target, ignored = simulation.simulate(
            "binary", common.ROWS + HELD_OUT, common.SEED
        )
    else:
        frame, target, ignored = common.clean("binary", part)
    features = frame.drop(columns=[target])
    numeric = tuple(features.select_dtypes("number").columns)
    if fault in ("offset", "lenient"):
        features[numeric[0]] = features[numeric[0]].astype(float) + OFFSET
    plan = data.Blueprint(
        numeric=numeric,
        categorical=tuple(c for c in features.columns if c not in numeric),
    )
    training, held = features.iloc[HELD_OUT:], features.iloc[:HELD_OUT]
    fitted = (
        preprocessing.Candidate(plan=plan)
        .instantiate(
            scmle.models.registry.Catalog.stock().get("logistic_regression"),
            tasks.Task.BINARY,
            common.SEED,
        )
        .fit(training, frame[target].iloc[HELD_OUT:].astype(str))
    )
    bundle = scmle.artifacts.bundle.Bundle.create(
        fitted,
        plan,
        training,
        target,
        tasks.Task.BINARY.value,
        "roc_auc",
        "logistic_regression",
    )
    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    graph = folder / "model.onnx"
    check = None if fault in ("unchecked", "unverified") else held
    tolerance = LENIENT if fault == "lenient" else None
    if part == "simulated":
        settings: dict[str, float] = (
            {} if tolerance is None else {"tolerance": tolerance}
        )
        written: Any = bundle.export(
            graph, check=check, unverified=fault == "unverified", **settings
        )
    else:
        bundle.save(folder / "bundle")
        held.to_csv(folder / "held.csv", index=False)
        options = [] if check is None else ["--check", str(folder / "held.csv")]
        if fault == "unverified":
            options.append("--unverified")
        if tolerance is not None:
            options += ["--tolerance", str(tolerance)]
        parser = argparse.ArgumentParser()
        step = delivery.Export()
        step.configure(parser)
        arguments = parser.parse_args(
            [
                str(folder / "bundle"),
                "--trusted",
                "--output",
                str(graph),
                *options,
            ]
        )
        written = step.execute(arguments)
    if fault not in ("unverified", "lenient"):
        return written
    manifest = json.loads(
        graph.with_name(graph.name + ".manifest.json").read_text(
            encoding="utf-8"
        )
    )
    return (
        f"{graph.name}.manifest.json: verified {manifest['verified']}, "
        f"tolerance {manifest['tolerance']}"
    )


def backtest(fault: str) -> Any:
    """Backtests the forecast families on a simulated panel of three stores.

    `scmle.evaluation.forecasting.Backtest.run` is the backtest's public entry
    point; the simulated part calls it directly; the real part goes through
    `scmle backtest` (`public.backtested`).

    Args:
        fault: `short` (10 days, fewer than the five origins four days
            apart need), `lagged` (30 days with a 20-day lag, too few rows
            for the boosted family to learn at an origin) or `none` (60
            days).

    Returns:
        The family with the lowest scaled error.
    """
    from scmle.evaluation import forecasting

    days = {"short": 10, "lagged": 30}.get(fault, 60)
    generator = numpy.random.default_rng(common.SEED)
    panel = pandas.DataFrame(
        {
            "store": numpy.repeat(["s0", "s1", "s2"], days),
            "day": numpy.tile(pandas.date_range("2024-01-01", periods=days), 3),
            "sales": numpy.tile(10 + numpy.sin(numpy.arange(days) / 3), 3)
            + generator.normal(0.0, 0.1, 3 * days),
        }
    )
    lags = {"lags": [20]} if fault == "lagged" else {}
    spec = tasks.Config(
        data=tasks.Dataset(
            uri="memory://faults",
            target="sales",
            time="day",
            group="store",
            horizon=4,
            **lags,
        ),
        task="forecast",
    )
    return forecasting.Backtest.run(spec, panel).best()
