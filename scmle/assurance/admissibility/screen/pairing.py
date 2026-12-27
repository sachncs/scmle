"""The skill a column could reach under any pairing with the outcome.

A permutation test reads the outcome only through its pairing with the
rows; the column, the folds and how many rows each class holds are the same
under every permutation. A bound read from those alone (`peak`) is the same
for the observed outcome and every permuted one, so leaving out of the
family each column whose bound is at or below the skill ceiling chooses the
family before the pairing is seen: the permutation p-values of the others
stay exact, and the Benjamini-Yekutieli step over them keeps its level. A
column left out cannot be a suspect (its skill, for the observed pairing as
for any other, is at most the ceiling), and fewer hypotheses lower the
permutations a rejection needs (`permutation.resamples`).
"""

import dataclasses

import numpy
import pandas

from scmle.assurance.admissibility.screen.fitting import Problem
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES

# Most folds whose vertex allocations `survey` enumerates: 2**12 subsets
# times 12 folds is about 49,000 sums per class; with more folds the least
# pair count is taken as 0, so no column is left out (the bound is only
# ever loosened).
VERTICES = 12


@dataclasses.dataclass(frozen=True)
class Orbit:
    """What every pairing of an outcome with the rows keeps.

    Attributes:
        least: Per scored class, the fewest (positive, negative) pairs
            inside the held-out folds over every pairing:
            `min sum_f P_f (n_f - P_f)` with `sum_f P_f` the class's rows.
        most: An upper bound of that count over every pairing and scored
            class (`N n_max - N^2 / K`, by Cauchy-Schwarz).
        sizes: Rows of each held-out fold.
        joint: Whether every class is scored (one-vs-rest above two
            classes), so the classes share the rows off a column's
            commonest value.
    """

    least: numpy.ndarray
    most: float
    sizes: numpy.ndarray
    joint: bool


def survey(problem: Problem) -> Orbit:
    """Counts what every pairing of the outcome keeps.

    `sum_f P_f (n_f - P_f)` is concave in the class's rows per fold `P_f`,
    which range over `0 <= P_f <= n_f` with a fixed sum, so its least value
    is at a vertex: every fold empty or full of the class but one, which
    holds the rest. The vertices are enumerated (`VERTICES`).

    Args:
        problem: The encoded outcome (classes) and its folds.

    Returns:
        The orbit's counts; no class counts for a regression.
    """
    sizes = numpy.array([len(split[1]) for split in problem.splits], "int64")
    if problem.task == "regression":
        return Orbit(numpy.zeros(0), 0.0, sizes, joint=False)
    totals = numpy.bincount(
        problem.y.astype("int64"), minlength=problem.classes
    )
    joint = problem.classes > BINARY_CLASSES
    scored = totals if joint else totals[1:2]
    folds = len(sizes)
    if folds > VERTICES:
        least = numpy.zeros(len(scored))
    else:
        masks = (numpy.arange(2**folds)[:, None] >> numpy.arange(folds)) & 1
        filled = masks @ sizes
        least = numpy.full(len(scored), numpy.inf)
        for fold in range(folds):
            rest = scored[:, None] - filled[None, :]
            valid = (masks[:, fold] == 0)[None, :] & (rest >= 0)
            valid &= rest <= sizes[fold]
            counts = numpy.where(valid, rest * (sizes[fold] - rest), numpy.inf)
            least = numpy.minimum(least, counts.min(axis=1))
    biggest = float(sizes.max()) if folds else 0.0
    most = float((scored * biggest - scored**2 / max(folds, 1)).max())
    return Orbit(least.astype("float64"), most, sizes, joint)


def peak(series: pandas.Series, problem: Problem, orbit: Orbit) -> float:
    """Bounds from above the skill of one column under every pairing.

    In held-out fold `f` of `n_f` rows, let the column's commonest value
    hold all but `z_f` rows. A class with `P` rows there, `c` of them at
    that value, has at least `c (n_f - z_f - c)` tied pairs, and
    `P - z_f <= c <= P` gives `c (n_f - z_f - c) >= P (n_f - P) - z_f n_f`.
    Pooled over the folds the class's ties `T` are at least `F - Z`, with
    `F = sum_f P_f (n_f - P_f)` its pairs and `Z = sum_f z_f n_f`, so its
    tie bound (`fitting.reach`) `1 - T / (2 F)` is at most
    `1/2 + Z / (2 F)`, and at most `1/2 + Z / (2 least)`. When every class
    is scored they share the `z_f` rows: with `d_k = P_k - c_k`,
    `c_k (n_f - z_f - c_k) >= F_k - d_k n_f - P_k z_f`, and
    `sum_k d_k = z_f`, `sum_k P_k = n_f`, so the ties of all classes are at
    least `sum_k F_k - 2 Z`, and the mean of the classes' bounds is at most
    `1 - (sum_k least_k - 2 Z) / (2 K most)`. Both read only the column, the
    folds and the class counts, which no permutation changes.

    Args:
        series: One candidate column (or a pair spelled as one).
        problem: The outcome, task and folds.
        orbit: The counts every pairing keeps (`survey`).

    Returns:
        The bound (at most 1); infinity for a regression or when some
        pairing could leave a scored class with no pair in the folds.
    """
    if problem.task == "regression" or not numpy.all(orbit.least > 0):
        return numpy.inf
    codes = pandas.factorize(series, use_na_sentinel=False)[0]
    spread = 0.0
    for split, size in zip(problem.splits, orbit.sizes, strict=True):
        commonest = numpy.bincount(codes[split[1]]).max() if size else 0
        spread += float(size) * float(size - commonest)
    alone = numpy.minimum(1.0, 0.5 + spread / (2.0 * orbit.least))
    found = float(alone.mean())
    if orbit.joint:
        classes = len(orbit.least)
        shared = max(0.0, float(orbit.least.sum()) - 2.0 * spread)
        found = min(found, 1.0 - shared / (2.0 * classes * orbit.most))
    return found
