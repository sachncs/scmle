"""Generated C14 tasks: clean tables of every kind and planted defects."""

from collections.abc import Callable
from typing import Any

import numpy
import pandas

from scmle.contracts import errors

# Share of missing values in a mixed simulated table.
MISSING = 0.05
# Documents per query of a simulated ranking task.
QUERY = 15


Labels = tuple[Any, dict[str, Any]]


def flip(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds a binary label drawn from a logistic model.

    Args:
        frame: The features; the label column is added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    chance = 1 / (1 + numpy.exp(-signal))
    frame["y"] = (rng.random(len(frame)) < chance).astype(int)
    return "y", {"task": "classification"}


def choose(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds a three-class label from noisy class scores.

    Args:
        frame: The features; the label column is added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    scores = numpy.column_stack([signal, -signal, 0.8 * frame.x4])
    scores = scores + rng.gumbel(size=(len(frame), 3))
    frame["y"] = numpy.array(["red", "green", "blue"])[scores.argmax(1)]
    return "y", {"task": "classification"}


def regress(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds a numeric outcome with normal noise.

    Args:
        frame: The features; the outcome column is added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    frame["y"] = 2 * signal + rng.normal(size=len(frame))
    return "y", {"task": "regression"}


def censor(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds a right-censored exponential time to event.

    Args:
        frame: The features; time and event columns are added in place.
        signal: The log hazard ratio.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    happens = rng.exponential(1 / numpy.exp(signal))
    stops = rng.exponential(1.5, len(frame))
    frame["time"] = numpy.minimum(happens, stops)
    frame["event"] = (happens <= stops).astype(int)
    return "time", {"task": "survival", "event": "event"}


def grade(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds four ordered levels cut from a logistic latent score.

    Args:
        frame: The features; the level column is added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    order = ["low", "medium", "high", "extreme"]
    latent = signal + rng.logistic(size=len(frame))
    cuts = numpy.quantile(latent, [0.25, 0.5, 0.75])
    frame["level"] = numpy.array(order)[numpy.searchsorted(cuts, latent)]
    return "level", {"task": "ordinal", "order": order}


def rank(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds queries of 15 documents and a relevance grade from 0 to 3.

    Args:
        frame: The features; query and grade columns are added in place.
        signal: Unused; the grade follows `x1`.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    del signal
    rows = len(frame)
    frame["query"] = [f"q{i // QUERY}" for i in range(rows)]
    value = numpy.round(1.2 * frame.x1 + rng.normal(0, 0.6, rows))
    frame["grade"] = numpy.clip(value, 0, 3).astype(int)
    return "grade", {"task": "ranking", "query": "query"}


def tag(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds three 0/1 labels with different links to the signal.

    Args:
        frame: The features; the label columns are added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The targets and the `Project` arguments.
    """
    names = []
    for i, weight in enumerate((1.0, -1.0, 0.5)):
        chance = 1 / (1 + numpy.exp(-weight * signal))
        frame[f"label{i}"] = (rng.random(len(frame)) < chance).astype(int)
        names.append(f"label{i}")
    return names, {"task": "multilabel"}


def pair(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds two numeric outcomes.

    Args:
        frame: The features; the outcome columns are added in place.
        signal: The linear predictor.
        rng: Random generator.

    Returns:
        The targets and the `Project` arguments.
    """
    rows = len(frame)
    frame["first"] = signal + rng.normal(0, 0.3, rows)
    frame["second"] = frame.x4 - signal + rng.normal(0, 0.3, rows)
    return ["first", "second"], {"task": "multioutput"}


def treat(
    frame: pandas.DataFrame, signal: Any, rng: numpy.random.Generator
) -> Labels:
    """Adds a randomized arm and an outcome it lifts where `x1 > 0`.

    Args:
        frame: The features; arm and outcome columns are added in place.
        signal: Unused; the effect follows `x1`.
        rng: Random generator.

    Returns:
        The target and the `Project` arguments.
    """
    del signal
    rows = len(frame)
    arm = rng.integers(0, 2, rows)
    effect = 0.35 * (frame.x1 > 0)
    frame["treated"] = arm
    frame["bought"] = (rng.random(rows) < 0.25 + arm * effect).astype(int)
    return "bought", {"task": "uplift", "treatment": "treated"}


LABELERS: dict[
    str,
    Callable[[pandas.DataFrame, Any, numpy.random.Generator], Labels],
] = {
    "binary": flip,
    "multiclass": choose,
    "regression": regress,
    "survival": censor,
    "ordinal": grade,
    "ranking": rank,
    "multilabel": tag,
    "multioutput": pair,
    "uplift": treat,
}


def forecast(
    rows: int, rng: numpy.random.Generator
) -> tuple[pandas.DataFrame, Any, dict[str, Any]]:
    """A daily series with trend and weekly season.

    Args:
        rows: Days in the series.
        rng: Random generator.

    Returns:
        The series, its value column and the `Project` arguments.
    """
    steps = numpy.arange(rows)
    value = (
        20
        + 0.03 * steps
        + 4 * numpy.sin(2 * numpy.pi * steps / 7)
        + rng.normal(0, 0.4, rows)
    )
    frame = pandas.DataFrame(
        {"date": pandas.date_range("2022-01-01", periods=rows), "sales": value}
    )
    options = {
        "task": "forecast",
        "horizon": 4,
        "timestamp": "date",
        "period": 7,
    }
    return frame, "sales", options


def simulate(
    kind: str, rows: int, seed: int, shape: str = "plain"
) -> tuple[pandas.DataFrame, Any, dict[str, Any]]:
    """A clean generated task of one kind.

    Args:
        kind: `forecast` or a key of `LABELERS`.
        rows: Rows of the table.
        seed: Random seed.
        shape: `plain` (numeric features), `mixed` (also a categorical
            column and `MISSING` of `x2` and `x3` missing) or `wide` (also
            40 noise columns). A forecast is always plain.

    Returns:
        The table, the target and the `Project` arguments the kind needs.

    Raises:
        InputError: For an unknown kind or shape.
    """
    if shape not in ("plain", "mixed", "wide"):
        raise errors.InputError(f"unknown shape {shape!r}")
    if kind != "forecast" and kind not in LABELERS:
        raise errors.InputError(f"unknown kind {kind!r}")
    rng = numpy.random.default_rng(seed)
    if kind == "forecast":
        return forecast(rows, rng)
    frame = pandas.DataFrame(
        {f"x{i}": rng.normal(size=rows) for i in range(1, 5)}
    )
    signal = 1.2 * frame.x1 - 0.8 * frame.x2 + 0.5 * frame.x3
    if shape == "mixed":
        region = rng.choice(["north", "south", "east", "west"], rows)
        frame["region"] = region
        signal = signal + 0.6 * (region == "north")
    if shape == "wide":
        for i in range(40):
            frame[f"noise{i}"] = rng.normal(size=rows)
    target, options = LABELERS[kind](frame, signal, rng)
    if shape == "mixed":
        for column in ("x2", "x3"):
            frame.loc[rng.random(rows) < MISSING, column] = numpy.nan
    return frame, target, options


# Arguments a planted defect changes; the others edit a column.
OVERRIDES: dict[str, dict[str, Any]] = {
    "identifier": {"task": "auto"},
    "leak": {"leakage": "block"},
    "binary": {"task": "binary_classification"},
}


def spoil(frame: pandas.DataFrame, target: Any, defect: str) -> None:
    """Plants one defect in a column of a clean table, in place.

    Args:
        frame: The clean table.
        target: Its target; for several targets the first is edited.
        defect: One of `constant`, `identifier`, `unlabeled`, `singleton`,
            `leak`, `labels`, `events`, `arm`, `queries`, `text`, `binary`
            (the last edits nothing: its defect is in `OVERRIDES`).

    Raises:
        InputError: For an unknown defect.
    """
    first = target if isinstance(target, str) else target[0]
    rows = len(frame)
    noise = numpy.random.default_rng(0).normal(0, 0.01, rows)
    edits: dict[str, Callable[[], tuple[str, Any]]] = {
        "constant": lambda: (first, 1),
        "identifier": lambda: (first, [f"id{i:05d}" for i in range(rows)]),
        "unlabeled": lambda: (
            first,
            frame[first].astype(float).mask(frame.index % 10 == 0),
        ),
        "singleton": lambda: (
            first,
            frame[first].mask(frame.index == 0, "violet"),
        ),
        "leak": lambda: ("leak", frame[first] + noise),
        "labels": lambda: (first, frame[first] + 0.5),
        "events": lambda: ("event", frame["event"] * 2),
        "arm": lambda: ("treated", 1),
        "queries": lambda: ("query", [f"q{i % 3}" for i in range(rows)]),
        "text": lambda: (first, numpy.where(frame[first] > 0, "high", "low")),
        "binary": lambda: (first, frame[first]),
    }
    if defect not in edits:
        raise errors.InputError(f"unknown defect {defect!r}")
    column, values = edits[defect]()
    frame[column] = values


def plant(
    kind: str, rows: int, defect: str
) -> Callable[[], tuple[pandas.DataFrame, Any, dict[str, Any]]]:
    """A builder of one task that should be refused.

    Args:
        kind: The clean task to start from (see `simulate`).
        rows: Its rows.
        defect: As for `spoil`.

    Returns:
        A function returning the defective table, target and arguments.
    """

    def build() -> tuple[pandas.DataFrame, Any, dict[str, Any]]:
        """Builds the defective task.

        Returns:
            The table, the target and the `Project` arguments.
        """
        frame, target, options = simulate(kind, rows, 7)
        spoil(frame, target, defect)
        return frame, target, {**options, **OVERRIDES.get(defect, {})}

    return build


# The planted tasks: (defect, kind, rows, the gates that may refuse it, the
# cause), each a clean `simulate` task with the defect `spoil` plants.
DEFECTS: tuple[tuple[str, str, int, tuple[str, ...], str], ...] = (
    (
        "constant",
        "binary",
        400,
        ("task.classification", "task.auto"),
        "constant target",
    ),
    (
        "unlabeled",
        "regression",
        400,
        ("data.unlabeled", "profile.target_and_features", "task.resolve"),
        "a tenth of the target missing",
    ),
    (
        "identifier",
        "multiclass",
        400,
        ("task.auto", "task.resolve"),
        "target is a row identifier",
    ),
    (
        "singleton",
        "multiclass",
        400,
        ("split.stratified.stratify", "split.stratified.folds"),
        "one class has a single row",
    ),
    (
        "leak",
        "binary",
        600,
        ("leakage.policy",),
        "copy of the target under leakage_policy block",
    ),
    (
        "labels",
        "multilabel",
        400,
        ("target.columns",),
        "a multi-label column that is not 0/1",
    ),
    ("events", "survival", 400, ("target.events",), "event column not 0/1"),
    ("arm", "uplift", 400, ("target.treatment",), "every row treated"),
    (
        "queries",
        "ranking",
        300,
        ("split.group.partition",),
        "only three queries",
    ),
    (
        "text",
        "regression",
        400,
        ("task.regression",),
        "regression declared on a text target",
    ),
    (
        "binary",
        "multiclass",
        400,
        ("task.classification",),
        "binary declared on three classes",
    ),
    (
        "singleton",
        "multiclass",
        12,
        ("split.stratified.stratify", "split.stratified.folds"),
        "twelve rows, one class of one row",
    ),
)
