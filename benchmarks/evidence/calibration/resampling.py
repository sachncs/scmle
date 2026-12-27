"""Bootstrap worlds of the C3 calibration: every metric, every unit.

`resample` runs one trial of `coverage.run`, the task-default metric on its
families. `measure` runs the same trial for any metric on a `World`,
pre-registered here before any measurement:

* `binary_rows`, `regression_rows`: `coverage.simulate`'s worlds, for the
  metrics that are not their task's default.
* `multiclass_rows`: three classes with softmax probabilities linear in the
  five Gaussian features (`LOADINGS`), for log loss (the multiclass
  default) and every other multiclass metric.
* `binary_groups`, `regression_groups`, `multiclass_groups`: the same
  worlds with `coverage.GROUPS` entities of `coverage.GROUP_ROWS` rows,
  each entity shifting the signal (every non-reference class logit, for
  multiclass) by its own Gaussian intercept of standard deviation
  `coverage.GROUP_SPREAD`; the product is given the entities, so it
  resamples whole groups.
* `temporal_regression`, `temporal_binary`, `temporal_multiclass`: the rows
  are a stationary series, every feature and the noise (or a latent state
  on the logits) an AR(1) of correlation `PHI`, and the product is told so
  (`temporal`), so it resamples contiguous blocks.

`METRICS` is every (world, metric) pair of the stock catalog's binary,
multiclass and regression metrics, except the defaults `coverage.run`
already calibrates (`DEFAULTS`).

The truth is the metric of the fitted model on `coverage.FRESH_ROWS` fresh
rows of the same world (for a series, one long stretch of it; for groups,
fresh entities).
"""

import dataclasses
import math
from typing import Any

import numpy
import pandas
from scipy import signal
from scipy import special
import sklearn

from benchmarks.evidence import coverage
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.models import registry
from scmle.preparation import preprocessing

# Bootstrap trials reuse `coverage.run` and `coverage.simulate`, seeded from
# OFFSET up, so they never meet that module's 0..1677 development trials.
OFFSET = 2**20
# The lag-one correlation of every series. The variance of a mean of an
# AR(1) is (1 + PHI) / (1 - PHI) = 3 times that of independent rows, so a
# row bootstrap would be visibly too narrow; the product's blocks of
# sqrt(300) = 17 rows span a correlation that has decayed to PHI^17 < 1e-5.
PHI = 0.5
# The standard deviation of the latent AR(1) state on the logit of the
# temporal binary world: as large as the unit noise of the regression
# world, so the labels stay serially dependent given the features.
STATE = 1.0
# Class loadings of the multiclass world, features by classes: class 0 is
# the reference, class 1 loads as `coverage.simulate`'s binary world and
# class 2 the reverse of it with the sign flipped, so by the symmetry of
# Gaussian features classes 1 and 2 are equally common and none is rare.
LOADINGS = numpy.column_stack(
    [
        numpy.zeros(coverage.FEATURES),
        numpy.linspace(1.0, 0.2, coverage.FEATURES),
        -numpy.linspace(0.2, 1.0, coverage.FEATURES),
    ]
)


@dataclasses.dataclass(frozen=True)
class World:
    """A simulated world of the bootstrap interval.

    Attributes:
        task: The task its target makes.
        temporal: Whether its rows are a series the product resamples in
            blocks.
        grouped: Whether its rows are clustered by entity, which the
            product is given and resamples whole.
    """

    task: tasks.Task
    temporal: bool = False
    grouped: bool = False

    @property
    def unit(self) -> str:
        """The resampling unit the product must report."""
        if self.grouped:
            return "groups"
        return "blocks" if self.temporal else "rows"


WORLDS = {
    "binary_rows": World(tasks.Task.BINARY),
    "regression_rows": World(tasks.Task.REGRESSION),
    "multiclass_rows": World(tasks.Task.MULTICLASS),
    "binary_groups": World(tasks.Task.BINARY, grouped=True),
    "regression_groups": World(tasks.Task.REGRESSION, grouped=True),
    "multiclass_groups": World(tasks.Task.MULTICLASS, grouped=True),
    "temporal_regression": World(tasks.Task.REGRESSION, temporal=True),
    "temporal_binary": World(tasks.Task.BINARY, temporal=True),
    "temporal_multiclass": World(tasks.Task.MULTICLASS, temporal=True),
}
# The (world, metric) pairs `coverage.run` calibrates as its families'
# task defaults (`bootstrap.<family>` scenarios).
DEFAULTS = frozenset(
    {
        ("binary_rows", "roc_auc"),
        ("regression_rows", "rmse"),
        ("binary_groups", "roc_auc"),
    }
)
# Every other (world, metric) pair of the stock catalog, in catalog order.
METRICS = tuple(
    (world, metric.name)
    for world, shape in WORLDS.items()
    for metric in metrics.DEFAULT_METRICS
    if shape.task in metric.tasks and (world, metric.name) not in DEFAULTS
)


def resample(rng: numpy.random.Generator, family: str) -> dict[str, float]:
    """One trial of the bootstrap metric interval (`coverage.run`).

    It runs under `coverage.prepare`'s scikit-learn settings, as that
    module's own trials do, inside a context that restores the caller's
    settings, so no other scenario runs under them.
    """
    with sklearn.config_context():
        coverage.prepare()
        found = coverage.run(family, int(rng.integers(OFFSET, 2**31)))
    return {"covered": float(found["hit"])}


def series(
    rng: numpy.random.Generator, rows: int, columns: int
) -> numpy.ndarray:
    """Independent stationary AR(1) series of unit variance.

    Args:
        rng: Source of randomness.
        rows: Length of each series.
        columns: Number of series.

    Returns:
        A rows by columns array; each column starts from the stationary
        law and has lag-one correlation `PHI`.
    """
    start = rng.standard_normal((1, columns))
    shocks = math.sqrt(1 - PHI**2) * rng.standard_normal((rows, columns))
    found, ignored = signal.lfilter(
        [1.0], [1.0, -PHI], shocks, axis=0, zi=PHI * start
    )
    return numpy.asarray(found)


def frame(values: numpy.ndarray) -> pandas.DataFrame:
    """Features under the column names of `coverage.PLAN`."""
    return pandas.DataFrame(values, columns=list(coverage.PLAN.numeric))


def entities(
    rng: numpy.random.Generator, rows: int, columns: int
) -> tuple[pandas.Series, numpy.ndarray]:
    """Entities of `coverage.GROUP_ROWS` rows and their intercepts.

    Args:
        rng: Source of randomness.
        rows: Rows to draw, a multiple of `coverage.GROUP_ROWS`.
        columns: Intercepts per entity.

    Returns:
        The entity of each row and each row's intercepts, rows by
        columns, Gaussian of standard deviation `coverage.GROUP_SPREAD`.
    """
    count = rows // coverage.GROUP_ROWS
    shifts = coverage.GROUP_SPREAD * rng.standard_normal((count, columns))
    labels = numpy.repeat(numpy.arange(count), coverage.GROUP_ROWS)
    return pandas.Series(labels), shifts[labels]


def categorize(
    rng: numpy.random.Generator, logits: numpy.ndarray
) -> pandas.Series:
    """Draws one class per row from softmax probabilities of its logits."""
    chances = special.softmax(logits, axis=1)
    draws = rng.uniform(size=(len(logits), 1))
    labels = (draws > numpy.cumsum(chances, axis=1)).sum(axis=1)
    return pandas.Series(numpy.minimum(labels, logits.shape[1] - 1))


def simulate(
    world: str, rng: numpy.random.Generator, rows: int
) -> tuple[pandas.DataFrame, pandas.Series, pandas.Series | None]:
    """Draws rows from a world.

    Args:
        world: A key of `WORLDS`.
        rng: Source of randomness.
        rows: Rows to draw; for a grouped world, a multiple of
            `coverage.GROUP_ROWS`.

    Returns:
        Features, target and, for a grouped world, the entity of each row
        (None otherwise).

    Raises:
        InputError: For an unknown world.
    """
    if world not in WORLDS:
        raise errors.InputError(f"unknown world {world!r}")
    if world in coverage.FAMILIES:
        return coverage.simulate(world, rng, rows)
    shape = WORLDS[world]
    if shape.temporal:
        return trend(shape.task, rng, rows)
    weights = numpy.linspace(1.0, 0.2, coverage.FEATURES)
    values = rng.standard_normal((rows, coverage.FEATURES))
    if world == "multiclass_rows":
        return frame(values), categorize(rng, values @ LOADINGS), None
    labels, shifts = entities(rng, rows, LOADINGS.shape[1])
    if shape.task is tasks.Task.MULTICLASS:
        logits = values @ LOADINGS
        logits[:, 1:] += shifts[:, 1:]
        return frame(values), categorize(rng, logits), labels
    signal = values @ weights + shifts[:, 0]
    if shape.task is tasks.Task.REGRESSION:
        outcome = signal + coverage.NOISE * rng.standard_normal(rows)
        return frame(values), pandas.Series(outcome), labels
    drawn = rng.uniform(size=rows) < special.expit(signal)
    return frame(values), pandas.Series(drawn.astype(int)), labels


def trend(
    task: tasks.Task, rng: numpy.random.Generator, rows: int
) -> tuple[pandas.DataFrame, pandas.Series, None]:
    """Draws a stretch of a temporal world's series.

    Args:
        task: The world's task.
        rng: Source of randomness.
        rows: Rows to draw.

    Returns:
        Features and target (no entities): AR(1) features; the noise of a
        regression, or a latent AR(1) state of standard deviation `STATE`
        on the binary logit (on each non-reference class logit for
        multiclass, one independent state per class).
    """
    weights = numpy.linspace(1.0, 0.2, coverage.FEATURES)
    values = series(rng, rows, coverage.FEATURES)
    if task is tasks.Task.MULTICLASS:
        logits = values @ LOADINGS
        logits[:, 1:] += STATE * series(rng, rows, LOADINGS.shape[1] - 1)
        return frame(values), categorize(rng, logits), None
    drift = series(rng, rows, 1)[:, 0]
    if task is tasks.Task.REGRESSION:
        outcome = values @ weights + coverage.NOISE * drift
        return frame(values), pandas.Series(outcome), None
    logits = values @ weights + STATE * drift
    labels = rng.uniform(size=rows) < special.expit(logits)
    return frame(values), pandas.Series(labels.astype(int)), None


def measure(
    rng: numpy.random.Generator, world: str, name: str
) -> dict[str, Any]:
    """The bootstrap interval of a metric on a world, as `coverage.run`.

    It runs under `coverage.prepare`'s scikit-learn settings inside a
    context that restores the caller's.

    Args:
        rng: Source of randomness.
        world: A key of `WORLDS`.
        name: A metric of the world's task.

    Returns:
        `covered`, or nothing when the product gave no interval (the field
        is then counted against it).

    Raises:
        BlockedError: When the product reports a resampling unit other than
            the world's (groups for entities, blocks for a series, rows
            otherwise): the trial
            would then calibrate another procedure. It is not a refusal by
            the product (not a ValueError), so it stops the measurement.
    """
    seed = int(rng.integers(OFFSET, 2**31))
    shape = WORLDS[world]
    regression = shape.task is tasks.Task.REGRESSION
    with sklearn.config_context():
        coverage.prepare()
        adapter = registry.Catalog.stock().get(
            "ridge" if regression else "logistic_regression"
        )
        features, target, ignored = simulate(world, rng, coverage.TRAIN_ROWS)
        model = preprocessing.Candidate(plan=coverage.PLAN).instantiate(
            adapter, shape.task, seed
        )
        model.fit(features, target)
        features, target, groups = simulate(world, rng, coverage.TEST_ROWS)
        metric = metrics.CATALOG.resolve(name, shape.task)
        inputs = diagnostics.Input(
            estimator=model,
            features=features,
            target=target,
            task=shape.task,
            metric=metric,
            plan=coverage.PLAN,
            seed=seed,
            groups=groups,
            temporal=shape.temporal,
        )
        report = bootstrap.Uncertainty().compute(inputs)
        unit = report.get("resampling_unit")
        if unit != shape.unit:
            raise errors.BlockedError(
                f"the {world} world resampled {unit}, not {shape.unit}"
            )
        interval = report[f"ci_{bootstrap.Uncertainty.confidence}"]
        fresh, truth, ignored = simulate(world, rng, coverage.FRESH_ROWS)
        value = float(metric.score(model, fresh, truth, inputs.positive))
    if interval is None:
        return {}
    return {"covered": float(interval[0] <= value <= interval[1])}
