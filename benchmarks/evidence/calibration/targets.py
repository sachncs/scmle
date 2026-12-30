"""Bootstrap worlds of the C3 calibration for the tasks beyond rows of a table.

`resampling` covers the binary, multiclass and regression tasks. Here each
other task's metrics get one world, pre-registered before any
measurement. Every world draws the five Gaussian features of
`coverage.PLAN` (`signal` is their `coverage` weighting, `SLOPES` the
weighting of a fixed, deliberately imperfect `Predictor`), and the product
interval is run as the diagnostic suite runs it (`suite.Suite.run`, which
keeps a failure as the report's `error`):

* survival: event times exponential with hazard `exp(signal)`, censored by
  an independent exponential of rate `CENSOR`; the predictor's risk is
  `features @ SLOPES` and its survival `exp(-exp(risk) t)`.
* ordinal: `LEVELS` levels cut from `signal` plus logistic noise at `CUTS`;
  the predictor cuts its own score at the same points.
* ranking: queries of `DOCUMENTS` documents, relevance 0, 1 or 2 cut from
  `signal` plus Gaussian noise at `GRADES`; the product is given the
  queries as groups, so it resamples whole queries. Most relevant
  documents are ranked first there, so MRR sits at its bound of 1 in most
  trials and `resampling.Blocks.edge` gives its conservative exact
  interval: that check promises only a bound. MRR is also measured on a
  sparse world, the same draw cut at `SPARSE`, where the top document is
  often irrelevant and the bootstrap itself is calibrated.
* uplift: a randomized treatment of chance one half, a binary outcome with
  logit `signal + treated * EFFECT * x0`; the predictor's uplift is its
  score.
* multilabel: two labels, logits `signal` and `x1 - signal`; the predictor
  thresholds its two scores at zero.
* multioutput: two outputs, `signal` and `x1 - signal`, each with unit
  Gaussian noise; the predictor gives its two scores.
* forecast: a stationary AR(1) of correlation `resampling.PHI` and mean
  `MEAN`, the current value and the next `HORIZON` values; the predictor is
  the AR(1) forecast. The rows are a series, so the product resamples
  blocks.

Evaluation rows are `coverage.TEST_ROWS`. The truth is the mean of the
metric over `CHUNKS` fresh draws of `concordance.MAX_CONCORDANCE_ROWS`
rows each (the most the concordance index scores unthinned); it is
computed only when the product gave an interval.
"""

from collections.abc import Callable
from typing import Any

import numpy
import pandas
from scipy import special
import sklearn
from sklearn import base

from benchmarks.evidence import coverage
from benchmarks.evidence.calibration import resampling
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import concordance
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.evaluation import ranking
from scmle.pipeline import suite

# The predictor's weights: equal weights of the same total as the world's
# `linspace(1.0, 0.2)`, so it ranks well but not perfectly.
SLOPES = numpy.full(coverage.FEATURES, 0.6)
# Censoring rate: with hazard exp(signal), signal of variance 2.2, about
# 38 percent of the rows are censored (0.378 in 100,000 draws), a common
# share that keeps the censoring weights of the survival metrics bounded.
CENSOR = 0.5
LEVELS = 4
# Cut points of the ordinal latent (the signal plus a unit logistic, sd
# 2.3): its quartiles are near -1.5, 0 and 1.5, so each level holds about
# a quarter of the rows (0.24 to 0.26 in 100,000 draws).
CUTS = numpy.array([-1.5, 0.0, 1.5])
# Documents per query: twice the cutoff of the @10 metrics
# (`ranking.CUTOFF`), so precision and recall at 10 are not trivial.
DOCUMENTS = 2 * ranking.CUTOFF
# Relevance cut points of the ranking latent (signal plus unit noise, sd
# 1.8): about 40 percent irrelevant, 40 percent relevant and 20 percent
# highly relevant, so nearly every query has a relevant document to
# rank.
GRADES = numpy.array([-0.5, 1.5])
# Relevance cut points of the sparse ranking world: 1.034 and 1.649 latent
# standard deviations (sd sqrt(2.2 + 1) = 1.789), so about 15 percent of
# documents are relevant and 5 percent highly relevant. A query of
# `DOCUMENTS` then has no relevant document with chance 0.85^20 = 0.04 (MRR
# skips it), its true MRR is about 0.82 (0.8168 on 100,000 rows) and a
# 300-row sample sits at MRR 1 in about 1 percent of trials (5 of 400), so
# the bound interval of `resampling.Blocks.edge` hardly enters the coverage.
SPARSE = numpy.array([1.85, 2.95])
# The uplift slope on x0: a treatment effect of about 0.1 on the chance
# scale per unit of x0, zero on average, so the predictor's ranking (its
# score loads x0 at 0.6) carries some but not all of it.
EFFECT = 0.5
# The chance of treatment: a balanced randomized trial.
ASSIGNED = 0.5
MEAN = 5.0
HORIZON = 2
# 25 chunks of 4,000 rows: the 100,000 fresh rows of `coverage.FRESH_ROWS`.
CHUNKS = coverage.FRESH_ROWS // concordance.MAX_CONCORDANCE_ROWS
# Role columns the product's scorers read from the features.
EVENT = "event"
QUERY = "query"
TREATMENT = "treatment"
VALUE = "value"
SECOND = "y1"
TARGETS = ("y0", SECOND)
# The tasks with a world here, as `tasks.Task` values.
TASKS = (
    tasks.Task.SURVIVAL,
    tasks.Task.ORDINAL,
    tasks.Task.RANKING,
    tasks.Task.UPLIFT,
    tasks.Task.MULTILABEL,
    tasks.Task.MULTIOUTPUT,
    tasks.Task.FORECAST,
)
# Every (task, metric) pair of the stock catalog for those tasks.
METRICS = tuple(
    (task, metric.name)
    for task in TASKS
    for metric in metrics.DEFAULT_METRICS
    if task in metric.tasks
)


class Predictor(base.BaseEstimator):  # type: ignore[misc]  # scikit-learn is untyped
    """A fixed model of one task, with the role columns its scorers read.

    It is a scikit-learn estimator, as the product's models are, so the
    scorers that ask scikit-learn for its type (ordinal accuracy) accept
    it.

    Attributes:
        task: The task it predicts for.
        classes_: The ordinal levels (ordinal only).
    """

    def __init__(self, task: tasks.Task) -> None:
        """Sets the role attributes the task's scorers read.

        Args:
            task: One of `TASKS`.
        """
        self.task = task
        roles: dict[tasks.Task, dict[str, Any]] = {
            tasks.Task.SURVIVAL: {"event_column": EVENT},
            tasks.Task.RANKING: {"query_column": QUERY},
            tasks.Task.UPLIFT: {"treatment_column": TREATMENT},
            tasks.Task.MULTILABEL: {"target_columns": TARGETS},
            tasks.Task.MULTIOUTPUT: {"target_columns": TARGETS},
            tasks.Task.FORECAST: {
                "target_columns": TARGETS,
                "value_column": VALUE,
            },
        }
        for name, value in roles.get(task, {}).items():
            setattr(self, name, value)
        if task is tasks.Task.ORDINAL:
            self.classes_ = numpy.arange(LEVELS)

    def score(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The predictor's linear score of each row."""
        values = features[list(coverage.PLAN.numeric)].to_numpy(float)
        return numpy.asarray(values @ SLOPES)

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Risk, level, relevance, uplift, labels, outputs or forecasts."""
        found = self.score(features)
        if self.task is tasks.Task.ORDINAL:
            return numpy.searchsorted(CUTS, found)
        if self.task is tasks.Task.MULTILABEL:
            second = features["x1"].to_numpy() - found
            return (numpy.column_stack([found, second]) > 0).astype(int)
        if self.task is tasks.Task.MULTIOUTPUT:
            return numpy.column_stack([found, features["x1"] - found])
        if self.task is tasks.Task.FORECAST:
            gap = features[VALUE].to_numpy() - MEAN
            return MEAN + numpy.column_stack(
                [gap * resampling.PHI**step for step in range(1, HORIZON + 1)]
            )
        return found

    def predict_survival(
        self, features: pandas.DataFrame, times: numpy.ndarray
    ) -> numpy.ndarray:
        """Exponential survival of unit baseline hazard at each time."""
        rate = numpy.exp(self.score(features))
        return numpy.exp(-numpy.outer(rate, numpy.asarray(times)))


def survive(
    values: numpy.ndarray,  # noqa: ARG001 -- every draw of `DRAWS` takes it
    signal: numpy.ndarray,
    rng: numpy.random.Generator,
) -> tuple[dict[str, Any], numpy.ndarray]:
    """Censored exponential event times: the event column and durations."""
    events = rng.exponential(1.0 / numpy.exp(signal))
    stops = rng.exponential(1.0 / CENSOR, len(signal))
    return {EVENT: (events <= stops).astype(int)}, numpy.minimum(events, stops)


def grade(
    values: numpy.ndarray,  # noqa: ARG001 -- every draw of `DRAWS` takes it
    signal: numpy.ndarray,
    rng: numpy.random.Generator,
    cuts: numpy.ndarray = GRADES,
) -> tuple[dict[str, Any], numpy.ndarray]:
    """Queries of `DOCUMENTS` documents and their relevance grades.

    Args:
        values: The features; not read.
        signal: The world's signal of each row.
        rng: Source of randomness.
        cuts: The relevance cut points, `GRADES` or `SPARSE`.

    Returns:
        The query column and the relevance grades.
    """
    latent = signal + rng.standard_normal(len(signal))
    queries = numpy.arange(len(signal)) // DOCUMENTS
    return {QUERY: queries}, numpy.searchsorted(cuts, latent)


def treat(
    values: numpy.ndarray, signal: numpy.ndarray, rng: numpy.random.Generator
) -> tuple[dict[str, Any], numpy.ndarray]:
    """A randomized treatment and the binary outcome it shifts."""
    treated = (rng.uniform(size=len(signal)) < ASSIGNED).astype(int)
    logits = signal + treated * EFFECT * values[:, 0]
    outcome = rng.uniform(size=len(signal)) < special.expit(logits)
    return {TREATMENT: treated}, outcome.astype(int)


def label(
    values: numpy.ndarray, signal: numpy.ndarray, rng: numpy.random.Generator
) -> tuple[dict[str, Any], numpy.ndarray]:
    """Two binary labels; the second is a feature column, as the product."""
    second = values[:, 1] - signal
    draws = rng.uniform(size=(len(signal), 2))
    found = draws < special.expit(numpy.column_stack([signal, second]))
    return {SECOND: found[:, 1].astype(int)}, found[:, 0].astype(int)


def output(
    values: numpy.ndarray, signal: numpy.ndarray, rng: numpy.random.Generator
) -> tuple[dict[str, Any], numpy.ndarray]:
    """Two noisy outputs; the second is a feature column, as the product."""
    noise = rng.standard_normal((len(signal), 2))
    return {SECOND: values[:, 1] - signal + noise[:, 1]}, signal + noise[:, 0]


def forecast(
    values: numpy.ndarray,  # noqa: ARG001 -- every draw of `DRAWS` takes it
    signal: numpy.ndarray,
    rng: numpy.random.Generator,
) -> tuple[dict[str, Any], numpy.ndarray]:
    """A series' current value and its next `HORIZON` values."""
    path = MEAN + resampling.series(rng, len(signal) + HORIZON, 1)[:, 0]
    rows = len(signal)
    return (
        {VALUE: path[:rows], SECOND: path[2 : rows + 2]},
        path[1 : rows + 1],
    )


def level(
    values: numpy.ndarray,  # noqa: ARG001 -- every draw of `DRAWS` takes it
    signal: numpy.ndarray,
    rng: numpy.random.Generator,
) -> tuple[dict[str, Any], numpy.ndarray]:
    """Ordinal levels cut from the signal plus logistic noise."""
    return {}, numpy.searchsorted(CUTS, signal + rng.logistic(size=len(signal)))


DRAWS: dict[
    tasks.Task,
    Callable[
        [numpy.ndarray, numpy.ndarray, numpy.random.Generator],
        tuple[dict[str, Any], numpy.ndarray],
    ],
] = {
    tasks.Task.SURVIVAL: survive,
    tasks.Task.ORDINAL: level,
    tasks.Task.RANKING: grade,
    tasks.Task.UPLIFT: treat,
    tasks.Task.MULTILABEL: label,
    tasks.Task.MULTIOUTPUT: output,
    tasks.Task.FORECAST: forecast,
}


def simulate(
    task: tasks.Task,
    rng: numpy.random.Generator,
    rows: int,
    cuts: numpy.ndarray = GRADES,
) -> tuple[pandas.DataFrame, pandas.Series]:
    """Draws rows of a task's world.

    Args:
        task: One of `TASKS`.
        rng: Source of randomness.
        rows: Rows to draw; for ranking, a multiple of `DOCUMENTS`.
        cuts: The ranking world's relevance cut points (`GRADES` or
            `SPARSE`); not read for other tasks.

    Returns:
        The features (with the role columns the task's scorers read) and
        the primary target.
    """
    values = rng.standard_normal((rows, coverage.FEATURES))
    signal = values @ numpy.linspace(1.0, 0.2, coverage.FEATURES)
    if task is tasks.Task.RANKING:
        roles, target = grade(values, signal, rng, cuts)
    else:
        roles, target = DRAWS[task](values, signal, rng)
    found = resampling.frame(values)
    for name, column in roles.items():
        found[name] = column
    return found, pandas.Series(target)


def plan(task: tasks.Task) -> data.Blueprint:
    """The feature plan the product would hold for the task's columns."""
    return data.Blueprint(
        numeric=coverage.PLAN.numeric
        + ((VALUE,) if task is tasks.Task.FORECAST else ()),
        categorical=(),
        event=EVENT if task is tasks.Task.SURVIVAL else None,
        query=QUERY if task is tasks.Task.RANKING else None,
        treatment=TREATMENT if task is tasks.Task.UPLIFT else None,
        value=VALUE if task is tasks.Task.FORECAST else None,
        targets=TARGETS
        if task
        in (tasks.Task.MULTILABEL, tasks.Task.MULTIOUTPUT, tasks.Task.FORECAST)
        else (),
    )


def unit(task: tasks.Task) -> str:
    """The resampling unit the product must report for a task's world."""
    if task is tasks.Task.RANKING:
        return "groups"
    return "blocks" if task is tasks.Task.FORECAST else "rows"


def truth(
    task: tasks.Task,
    metric: Any,
    rng: numpy.random.Generator,
    cuts: numpy.ndarray = GRADES,
) -> float:
    """The predictor's metric, the mean over `CHUNKS` fresh draws."""
    model = Predictor(task)
    found = []
    for ignored in range(CHUNKS):
        fresh, target = simulate(
            task, rng, concordance.MAX_CONCORDANCE_ROWS, cuts
        )
        found.append(float(metric.score(model, fresh, target, None)))
    return float(numpy.mean(found))


def measure(
    rng: numpy.random.Generator,
    task: tasks.Task,
    name: str,
    cuts: numpy.ndarray = GRADES,
) -> dict[str, Any]:
    """The bootstrap interval of a task's metric, as the suite runs it.

    Args:
        rng: Source of randomness.
        task: One of `TASKS`.
        name: A metric of the task.
        cuts: The ranking world's relevance cut points (`GRADES` or
            `SPARSE`).

    Returns:
        `covered`; `error` with the product's failure when the suite
        recorded one; nothing when the product gave no interval (the field
        is then counted against it).

    Raises:
        BlockedError: When the product reports a resampling unit other than
            the world's (`unit`): the trial would then calibrate another
            procedure, so it stops the measurement.
    """
    seed = int(rng.integers(resampling.OFFSET, 2**31))
    metric = metrics.CATALOG.resolve(name, task)
    features, target = simulate(task, rng, coverage.TEST_ROWS, cuts)
    inputs = diagnostics.Input(
        estimator=Predictor(task),
        features=features,
        target=target,
        task=task,
        metric=metric,
        plan=plan(task),
        seed=seed,
        groups=features[QUERY] if task is tasks.Task.RANKING else None,
        temporal=task is tasks.Task.FORECAST,
    )
    with sklearn.config_context():
        coverage.prepare()
        report = suite.Suite(members=(bootstrap.Uncertainty(),)).run(inputs)
        found = report[bootstrap.Uncertainty.name]
        if "error" in found:
            return {"error": str(found["error"])}
        interval = found[f"ci_{bootstrap.Uncertainty.confidence}"]
        if interval is None:
            return {}
        if found.get("resampling_unit") != unit(task):
            raise errors.BlockedError(
                f"the {task.value} world resampled "
                f"{found.get('resampling_unit')}, not {unit(task)}"
            )
        value = truth(task, metric, rng, cuts)
    return {"covered": float(interval[0] <= value <= interval[1])}
