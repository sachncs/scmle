"""Shared settings, tables and helpers of the C1 fault injections.

The run settings (`BUDGET`, `FAST`), the real and simulated tables every
injection plants its fault in (`clean`, `sales`, `churn`, `listings`), the
end-to-end runner (`launch`) and the `Injection` record the tables of
`simulated` and `real` are built from.
"""

from collections.abc import Callable
import contextlib
import dataclasses
import functools
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy
import pandas

from benchmarks.evidence.refusal import cache
from benchmarks.evidence.refusal import simulation
from scmle.contracts import errors
from scmle.contracts import tasks

ROOT = Path(__file__).resolve().parents[3]


# Policy: seconds of budget per run. Preparation of a real charter run took
# 82 to 130 s on a loaded laptop, which a 60 s budget refuses through
# `train.first_trial` before the injected gate is reached.
BUDGET = 180


ROWS = 400


SEED = 7


FAST = {
    "search": tasks.Search(leaders=0),
    "strategies": tasks.Strategies(leaders=0),
    "ensemble": tasks.Stacking(size=0),
    "models": tasks.Candidates(
        families=["bagging", "deep_learning", "foundation"]
    ),
    "enforcement": "cooperative",
}


class Warnings(logging.Handler):
    """Keeps the text of every warning logged while it is attached."""

    def __init__(self) -> None:
        """Initializes an empty record."""
        super().__init__(logging.WARNING)
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keeps one record's message.

        Args:
            record: The log record.
        """
        self.texts.append(record.getMessage())


@contextlib.contextmanager
def listening() -> Any:
    """Collects warnings logged by the product while the block runs.

    Yields:
        The handler; its `texts` hold the messages.
    """
    handler = Warnings()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield handler
    finally:
        root.removeHandler(handler)


def launch(
    frame: pandas.DataFrame | str,
    target: Any,
    adjust: Callable[[tasks.Config], tasks.Config] | None = None,
    stages: tuple[Any, ...] | None = None,
    **options: Any,
) -> Any:
    """Runs one project end to end with fast settings.

    Args:
        frame: The table, or the path of a file a kind reads.
        target: Its target column or columns.
        adjust: Edits the built specification (for settings `Project` does
            not take as arguments), or None.
        stages: The orchestrator's stage sequence in place of the default
            (as `Orchestrator(stages=...)` takes it, not confined), or None.
        **options: Further `Project` arguments; `directory` defaults to
            a new temporary directory and `budget` to `BUDGET`.

    Returns:
        The completed run; its folder is under a temporary directory that
        lives until the process ends. Unless `SCMLE_CONFIRMATIONS` is set,
        the register of spent confirmation sets is kept in the output
        folder (`.register`), so a run neither reads nor writes the
        caller's state folder, and runs into one folder share it.
    """
    from benchmarks.evidence import bypass
    import scmle.api.project

    folder = tempfile.mkdtemp(prefix="faults-")
    settings = {"directory": folder, "budget": BUDGET, **FAST, **options}
    project = scmle.api.project.Project(data=frame, target=target, **settings)
    if adjust is not None:
        project.spec = adjust(project.spec)
        project.orchestrator.spec = project.spec
    if stages is not None:
        project.orchestrator.stages = stages
    register = os.environ.get("SCMLE_CONFIRMATIONS") or str(
        Path(settings["directory"]) / ".register"
    )
    with bypass.environ(SCMLE_CONFIRMATIONS=register):
        return project.run()


def configured(run: Any) -> dict[str, Any]:
    """The configuration a run saved.

    Args:
        run: A completed run.

    Returns:
        The parsed `config.json` of its folder.
    """
    loaded: dict[str, Any] = json.loads(
        (Path(run.directory) / "config.json").read_text(encoding="utf-8")
    )
    return loaded


def text(run: Any, name: str) -> str:
    """The text of one file of a run's folder, or ''.

    Args:
        run: A completed run.
        name: Path inside the run folder.

    Returns:
        The file's text, empty when it is absent.
    """
    path = Path(run.directory) / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def spec(task: tasks.TaskRequest = "auto", **fields: Any) -> tasks.Config:
    """A minimal specification for a direct call of a gate.

    Args:
        task: The task request.
        **fields: `Dataset` fields; `strategy`, `folds`, `embargo` and
            `entities` go to `Validation` instead.

    Returns:
        The specification, with target `y` unless `target` is given.
    """
    keys = ("strategy", "folds", "embargo", "entities")
    validation = {k: fields.pop(k) for k in keys if k in fields}
    fields.setdefault("target", "y")
    return tasks.Config(
        data=tasks.Dataset(uri="memory://faults", **fields),
        task=task,
        validation=tasks.Validation(**validation),
    )


Task = tuple[pandas.DataFrame, Any, dict[str, Any]]


# Real tables by task kind, read from the local caches by `cache.fetch`:
# OpenML 29 (credit-approval), OpenML 54 (vehicle), scikit-learn's
# diabetes, OpenML 40691 (red wine quality) and OpenML 40589 (emotions).
# credit-g (OpenML 31) is a copy of the sealed TabArena hold-out
# (`refusal.openml.SEALED`), which no evidence run may read, so it has no
# pin and `cache.fetch` refuses it; credit-approval takes its place, as in
# the leakage set (`leakage.BASES`).
TABLES: dict[str, Callable[[], Task]] = {
    "binary": cache.table(29, "class", "classification"),
    "multiclass": cache.table(54, "Class", "classification"),
    "regression": cache.table("load_diabetes", "target", "regression"),
    "ordinal": cache.table(40691, "class", "ordinal"),
    "multilabel": cache.table(
        40589,
        [
            "amazed.suprised",
            "happy.pleased",
            "relaxing.calm",
            "quiet.still",
            "sad.lonely",
            "angry.aggresive",
        ],
        "multilabel",
    ),
}


# OpenML 42731 (King County house sales): real sale dates.
SALES = 42731


# Rows of a real table kept for a run, so it fits the short budget.
SAMPLE = 1000


def sales(rows: int = SAMPLE) -> pandas.DataFrame:
    """Real house sales with their sale date as one column.

    Args:
        rows: Rows kept, drawn with a fixed seed; 0 keeps every sale.

    Returns:
        The sales, oldest first, with a `date` column and the price.
    """
    frame = cache.fetch(SALES, rows or 10**6)
    parts = frame[["date_year", "date_month", "date_day"]]
    parts = parts.set_axis(["year", "month", "day"], axis=1)
    frame["date"] = pandas.to_datetime(parts)
    frame = frame.drop(columns=["date_year", "date_month", "date_day"])
    return frame.sort_values("date", kind="stable").reset_index(drop=True)


# OpenML 40701 (telecom churn): each customer's account length in days and
# whether the customer left, the duration and event of a survival table; the
# international plan as the arm and leaving as the outcome of an uplift
# table. The phone number identifies the customer and is dropped.
CHURN = 40701


def churn(kind: str) -> Task:
    """The real churn table as a survival or an uplift task.

    Args:
        kind: `survival` (duration `account_length`, event `event`, 1 when
            the customer left) or `uplift` (outcome `churned`, arm
            `treated`, the international plan).

    Returns:
        `SAMPLE` rows, the target and the `Project` arguments.
    """
    frame = cache.fetch(CHURN, SAMPLE).drop(columns="phone_number")
    left = pandas.to_numeric(frame.pop("class")).astype(int)
    if kind == "survival":
        frame["event"] = left
        options = {"task": "survival", "event": "event"}
        return frame, "account_length", options
    frame["churned"] = left
    frame["treated"] = pandas.to_numeric(frame.pop("international_plan"))
    frame["treated"] = frame["treated"].astype(int)
    return frame, "churned", {"task": "uplift", "treatment": "treated"}


def listings() -> Task:
    """The real house sales as a ranking task.

    Each zip code is a query (`query`) and each sale a document whose
    relevance is its view grade (`view`, 0 to 4).

    Returns:
        `SAMPLE` sales, the target and the `Project` arguments.
    """
    frame = sales().drop(columns="date")
    frame["query"] = frame.pop("zipcode").astype(str)
    return frame, "view", {"task": "ranking", "query": "query"}


def clean(kind: str, part: str = "simulated") -> Task:
    """A clean task of one kind.

    Args:
        kind: As for `simulation.simulate`.
        part: `simulated` (a generated table of `ROWS` rows) or `real` (a
            cached public table of that kind; for `forecast` the daily
            mean price of the real house sales, for `survival` and
            `uplift` the churn table, for `ranking` the house sales).

    Returns:
        The table, target and `Project` arguments.

    Raises:
        InputError: For a real kind no cached table serves.
    """
    if part == "simulated":
        return simulation.simulate(kind, ROWS, SEED)
    if part == "real" and kind in ("survival", "uplift"):
        return churn(kind)
    if part == "real" and kind == "ranking":
        return listings()
    if kind == "forecast":
        daily = sales(0).groupby("date")["price"].mean().reset_index()
        options = {
            "task": "forecast",
            "horizon": 4,
            "timestamp": "date",
            "period": 7,
        }
        return daily, "price", options
    if part != "real" or kind not in TABLES:
        raise errors.InputError(f"no {part} table of kind {kind!r}")
    frame, target, options = TABLES[kind]()
    if len(frame) > SAMPLE:
        frame = frame.sample(SAMPLE, random_state=SEED)
    return frame.reset_index(drop=True), target, options


def planted(kind: str, defect: str, part: str = "simulated") -> Any:
    """Runs a refusal-benchmark planted defect end to end.

    Args:
        kind: The task kind.
        defect: As for `simulation.spoil`.
        part: Where the clean table comes from (see `clean`).

    Returns:
        The completed run, if the product did not refuse.
    """
    frame, target, options = clean(kind, part)
    simulation.spoil(frame, target, defect)
    options = {**options, **simulation.OVERRIDES.get(defect, {})}
    return launch(frame, target, **options)


def reviewer(approve: bool) -> Any:
    """One reviewer at the planning state.

    Args:
        approve: Its verdict.

    Returns:
        The checkpoint.
    """
    from scmle.pipeline import policies
    from scmle.runtime import state

    def verdict(review: Any) -> Any:
        del review
        return policies.Approval(
            approved=approve, reviewer="reviewer", reason="fault"
        )

    return policies.Callback(
        verdict,
        gates=frozenset({state.Progress.PLANNING}),
    )


@dataclasses.dataclass(frozen=True)
class Injection:
    """How one gate's guarded condition is planted.

    Attributes:
        level: `run` (an end-to-end project or resume), `site` (a direct
            call) or `none` (no injection is built for this part).
        cause: The planted condition.
        fault: Plants it.
        control: Runs the pass path, or None when it is not built.
        override: Plants the fault under the documented override, or None.
        reason: Why a path is not injected, or ''.
        extra: The optional extra (a key of `EXTRAS`) its paths need, or
            ''; without it they run under `INTERPRETER` (`delegate`).
    """

    level: str
    cause: str
    fault: Callable[[], Any] | None
    control: Callable[[], Any] | None = None
    override: Callable[[], Any] | None = None
    reason: str = ""
    extra: str = ""


@dataclasses.dataclass(frozen=True)
class Recorded:
    """A gate's block that the run records instead of raising.

    A gate whose refusal is written into the run's results (a reuse session
    whose transcript says `exhausted`) ends the run normally; the path
    returns this to say where the block was recorded, and `attempt` counts
    it as a block by that gate.

    Attributes:
        gate: The registered gate that blocked.
        site: Its registered site.
        message: The refusal as the run recorded it.
    """

    gate: str
    site: str
    message: str


def series(values: Any) -> pandas.Series:
    """A target column named `y`.

    Args:
        values: Its values.

    Returns:
        The column.
    """
    return pandas.Series(values, name="y")


INTEGERS = series(numpy.arange(ROWS) % 4)


def bind(
    function: Callable[..., Any], *arguments: Any, **keywords: Any
) -> functools.partial[Any]:
    """Fixes the leading arguments of a fault or control call.

    Args:
        function: The call to fix.
        *arguments: Its leading positional arguments.
        **keywords: Its keyword arguments.

    Returns:
        The call with those arguments bound.
    """
    return functools.partial(function, *arguments, **keywords)


def absent(cause: str, reason: str) -> Injection:
    """A real-data injection that is not built, with the reason.

    Args:
        cause: The condition the gate guards.
        reason: Why no run on real data plants it.

    Returns:
        The injection; every path of it is recorded `not injected`.
    """
    return Injection("none", cause, None, reason=reason)
