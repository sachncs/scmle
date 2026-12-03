"""Bootstrap worlds of the C3 calibration: every metric, rows and blocks.

`resample` runs one trial of `coverage.run`, the task-default metric on its
families. `measure` runs the same trial for any metric on a `World`,
pre-registered here before any measurement:

* `binary_rows`, `regression_rows`: `coverage.simulate`'s worlds, for the
  metrics that are not their task's default.
* `multiclass_rows`: three classes with softmax probabilities linear in the
  five Gaussian features (`LOADINGS`), for log loss (the multiclass
  default) and every other multiclass metric.
* `temporal_regression`, `temporal_binary`: the rows are a stationary
  series, every feature and the noise (or a latent state on the logit) an
  AR(1) of correlation `PHI`, and the product is told so (`temporal`), so
  it resamples contiguous blocks.

The truth is the metric of the fitted model on `coverage.FRESH_ROWS` fresh
rows of the same world (for a series, one long stretch of it).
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
    """

    task: tasks.Task
    temporal: bool = False

    @property
    def unit(self) -> str:
        """The resampling unit the product must report: blocks or rows."""
        return "blocks" if self.temporal else "rows"


WORLDS = {
    "binary_rows": World(tasks.Task.BINARY),
    "regression_rows": World(tasks.Task.REGRESSION),
    "multiclass_rows": World(tasks.Task.MULTICLASS),
    "temporal_regression": World(tasks.Task.REGRESSION, temporal=True),
    "temporal_binary": World(tasks.Task.BINARY, temporal=True),
}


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
    found, _ = signal.lfilter(
        [1.0], [1.0, -PHI], shocks, axis=0, zi=PHI * start
    )
    return numpy.asarray(found)


def frame(values: numpy.ndarray) -> pandas.DataFrame:
    """Features under the column names of `coverage.PLAN`."""
    return pandas.DataFrame(values, columns=list(coverage.PLAN.numeric))


def simulate(
    world: str, rng: numpy.random.Generator, rows: int
) -> tuple[pandas.DataFrame, pandas.Series]:
    """Draws rows from a world.

    Args:
        world: A key of `WORLDS`.
        rng: Source of randomness.
        rows: Rows to draw.

    Returns:
        Features and target.

    Raises:
        InputError: For an unknown world.
    """
    if world not in WORLDS:
        raise errors.InputError(f"unknown world {world!r}")
    if world in coverage.FAMILIES:
        drawn = coverage.simulate(world, rng, rows)
        return drawn[0], drawn[1]
    weights = numpy.linspace(1.0, 0.2, coverage.FEATURES)
    if world == "multiclass_rows":
        values = rng.standard_normal((rows, coverage.FEATURES))
        chances = special.softmax(values @ LOADINGS, axis=1)
        draws = rng.uniform(size=(rows, 1))
        labels = (draws > numpy.cumsum(chances, axis=1)).sum(axis=1)
        labels = numpy.minimum(labels, LOADINGS.shape[1] - 1)
        return frame(values), pandas.Series(labels)
    values = series(rng, rows, coverage.FEATURES)
    drift = series(rng, rows, 1)[:, 0]
    if world == "temporal_regression":
        outcome = values @ weights + coverage.NOISE * drift
        return frame(values), pandas.Series(outcome)
    logits = values @ weights + STATE * drift
    labels = rng.uniform(size=rows) < special.expit(logits)
    return frame(values), pandas.Series(labels.astype(int))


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
            the world's (blocks for a series, rows otherwise): the trial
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
        features, target = simulate(world, rng, coverage.TRAIN_ROWS)
        model = preprocessing.instantiate(
            coverage.PLAN, adapter, shape.task, seed
        )
        model.fit(features, target)
        features, target = simulate(world, rng, coverage.TEST_ROWS)
        metric = metrics.CATALOG.resolve(name, shape.task)
        inputs = diagnostics.Input(
            model,
            features,
            target,
            shape.task,
            metric,
            coverage.PLAN,
            seed,
            temporal=shape.temporal,
        )
        report = bootstrap.Uncertainty().compute(inputs)
        unit = report.get("resampling_unit")
        if unit != shape.unit:
            raise errors.BlockedError(
                f"the {world} world resampled {unit}, not {shape.unit}"
            )
        interval = report[f"ci_{bootstrap.Uncertainty.confidence}"]
        fresh, truth = simulate(world, rng, coverage.FRESH_ROWS)
        value = float(metric.score(model, fresh, truth, inputs.positive))
    if interval is None:
        return {}
    return {"covered": float(interval[0] <= value <= interval[1])}
