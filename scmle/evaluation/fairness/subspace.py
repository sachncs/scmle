"""C25: a sensitive-subspace robustness audit (after SenSR and SenSeI).

Yurochkin, Bower and Sun ([64]) call a model individually unfair when
moving a person along the directions that predict their group, which a
fair metric treats as free, raises the model's loss. AIF360's SenSR and
SenSeI need inFairness and torch, which the framework process does not
load, so the audit is scmle's (decision L3): a black-box search along
the sensitive directions in place of gradient ascent.
"""

import dataclasses
import functools
import logging
from typing import Self

import numpy
import pandas
from sklearn import linear_model

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Positions tried along a direction, both ends included. Derivation: a
# step of a quarter of the radius, the resolution at which a loss that
# rises over the radius is seen rising.
POINTS = 9
# Smallest probability a log loss reads. Derivation: the loss of a
# confident wrong prediction stays finite (log(1e-12) = -27.6).
FLOOR = 1e-12
# Random draws the baseline averages over, each one rotation of the
# sensitive directions. Derivation: one random draw's overlap with the
# features the model reads varies from draw to draw; the mean over 4 draws
# halves that spread (1 / sqrt(4)) at 4 times the cost of one.
RANDOMS = 4


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Directions:
    """The sensitive directions in the standardized numeric features.

    AIF360 gap: AIF360 finds sensitive directions only through inFairness
    (torch), so they are found here.

    Attributes:
        columns: The numeric non-sensitive columns, in matrix order.
        centre: Each column's mean.
        scale: Each column's standard deviation (1 for a constant one).
        sensitive: One unit direction per sensitive attribute: a logistic
            regression of its privileged group on the standardized
            columns, normalised.
        random: `RANDOMS` draws, each the sensitive directions rotated at
            random into the space orthogonal to all of them (one row per
            sensitive direction, with the same angles between them), so
            a draw is searched as the sensitive set is.
        radius: Each sensitive direction's move: the distance between the
            two groups' means along it.
    """

    columns: tuple[str, ...]
    centre: numpy.ndarray
    scale: numpy.ndarray
    sensitive: numpy.ndarray
    random: numpy.ndarray
    radius: numpy.ndarray

    @classmethod
    def find(
        cls,
        features: pandas.DataFrame,
        groups: list[numpy.ndarray],
        sensitive: tuple[str, ...],
        rng: numpy.random.Generator,
    ) -> Self:
        """Fits the sensitive directions and draws their random rotations.

        Args:
            features: The evaluation features.
            groups: Per sensitive attribute, whether each row is in its
                privileged group.
            sensitive: The sensitive columns, left out of the space.
            rng: The seeded source of the random rotations.

        Returns:
            The directions.

        Raises:
            InputError: With fewer than twice as many numeric non-sensitive
                columns as sensitive attributes (no room for a rotation of
                the sensitive directions orthogonal to all of them).
        """
        columns = tuple(
            name
            for name in features.columns
            if name not in sensitive
            and pandas.api.types.is_numeric_dtype(features[name])
        )
        if len(columns) < 2 * len(groups):
            logger.debug("refused: %d numeric columns", len(columns))
            raise errors.InputError(
                "too few numeric features beside the sensitive columns for "
                "directions orthogonal to the sensitive ones"
            )
        matrix = features[list(columns)].to_numpy(float)
        centre = numpy.nanmean(matrix, axis=0)
        scale = numpy.nanstd(matrix, axis=0)
        scale = numpy.where(scale > 0, scale, 1.0)
        standard = numpy.nan_to_num((matrix - centre) / scale)
        found, radius = [], []
        for inside in groups:
            weight = (
                linear_model.LogisticRegression()
                .fit(standard, inside)
                .coef_.ravel()
            )
            unit = weight / (numpy.linalg.norm(weight) or 1.0)
            found.append(unit)
            gap = standard[inside].mean(axis=0) - standard[~inside].mean(axis=0)
            radius.append(abs(float(gap @ unit)))
        directions = numpy.array(found)
        basis = numpy.linalg.qr(directions.T)[0]
        # The sensitive directions in their own orthonormal basis: carried
        # onto any other orthonormal basis, they keep their angles.
        coordinates = basis.T @ directions.T
        draws = rng.normal(size=(RANDOMS, len(groups), len(columns)))
        random = []
        for draw in draws:
            free = draw.T - basis @ (basis.T @ draw.T)
            random.append((numpy.linalg.qr(free)[0] @ coordinates).T)
        return cls(
            columns=columns,
            centre=centre,
            scale=scale,
            sensitive=directions,
            random=numpy.array(random),
            radius=numpy.array(radius),
        )

    def worst(
        self,
        inputs: diagnostics.Input,
        truth: numpy.ndarray,
        direction: numpy.ndarray,
        radius: float,
    ) -> numpy.ndarray:
        """Each row's largest log loss along a direction within a radius.

        Args:
            inputs: The fitted classifier and evaluation rows.
            truth: Each row's class position in `classes_`.
            direction: The unit direction in standardized units.
            radius: The largest move, in standardized units.

        Returns:
            The largest loss per row over `POINTS` evenly spaced moves.
        """
        rows = inputs.features.reset_index(drop=True)
        found = numpy.full(len(rows), -numpy.inf)
        for move in numpy.linspace(-radius, radius, POINTS):
            moved = rows.copy()
            shift = move * direction * self.scale
            for position, name in enumerate(self.columns):
                moved[name] = rows[name].to_numpy(float) + shift[position]
            proba = numpy.asarray(inputs.estimator.predict_proba(moved))
            chosen = proba[numpy.arange(len(rows)), truth]
            loss = -numpy.log(numpy.clip(chosen, FLOOR, 1.0))
            found = numpy.maximum(found, loss)
        return found


class Subspace(audit.Audit):
    """C25: the loss ratio along the sensitive directions ([64]).

    AIF360 gap: AIF360's SenSR and SenSeI need inFairness and torch, so
    the audit (`Directions`) is scmle's, a black-box search.

    Catalogue C25 [64]: each sensitive attribute's direction is the
    normalised weight of a logistic regression predicting its privileged
    group from the standardized numeric features; its radius is the gap
    between the groups' means along it, the move that takes a person to
    the other group's average there. Each row's worst log loss over
    `POINTS` moves along the direction within the radius, the largest over
    the sensitive attributes, is compared with the same search over the
    sensitive directions rotated at random into the space orthogonal to
    them (each rotated direction keeps its attribute's radius, and the
    largest is taken in the same way; the mean over `RANDOMS` rotations),
    so with several attributes both sides are a largest of as many
    searches. The statistic is the ratio of the mean worst losses, with a
    paired bootstrap interval. The catalogue
    states the ratio against the unmoved loss; that ratio is at least 1
    for every model (the search includes no move), so a random direction
    of the same length makes 1 the value of a model that reads the
    sensitive directions no more than any other. Threshold: `ratio` = 1.0
    (ceiling), a detection test: it fails when the lower bound exceeds 1
    and passes otherwise (not strict), as C27 does.
    """

    name = "fairness_subspace"
    ids = ("C25",)
    citations = ("[64]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    strict = False
    passes = (1.0 + RANDOMS) * POINTS

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Searches both directions and bootstraps the loss ratio.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without probabilities, a usable
            sensitive column or enough numeric features.
        """
        if not hasattr(inputs.estimator, "predict_proba"):
            return self.refuse("the classifier gives no class probabilities")
        try:
            coding = self.code(inputs.features, inputs.sensitive)
            groups = [
                coding.frame[item.name].to_numpy() == item.privileged
                for item in coding.attributes
            ]
            directions = Directions.find(
                inputs.features,
                groups,
                inputs.sensitive,
                numpy.random.default_rng(inputs.seed),
            )
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        classes = list(inputs.estimator.classes_)
        truth = numpy.array([classes.index(v) for v in inputs.target])
        attacked = numpy.max(
            [
                directions.worst(inputs, truth, unit, radius)
                for unit, radius in zip(
                    directions.sensitive, directions.radius, strict=True
                )
            ],
            axis=0,
        )
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        baseline = numpy.mean(
            [
                numpy.max(
                    [
                        directions.worst(inputs, truth, unit, radius)
                        for unit, radius in zip(
                            rotation, directions.radius, strict=True
                        )
                    ],
                    axis=0,
                )
                for rotation in directions.random
            ],
            axis=0,
        )
        interval = probe.Interval.resample(
            inputs, functools.partial(self.ratio, attacked, baseline)
        )
        threshold = verdict.Ceiling(name="ratio", value=1.0)
        detail = {
            "attacked": float(attacked.mean()),
            "baseline": float(baseline.mean()),
            "radius": float(directions.radius.max()),
            "columns": len(directions.columns),
        }
        return self.settle(interval, threshold, None, detail)

    @staticmethod
    def ratio(
        attacked: numpy.ndarray,
        baseline: numpy.ndarray,
        positions: numpy.ndarray,
    ) -> float | None:
        """The ratio of the mean worst losses on some rows.

        Args:
            attacked: Each row's worst loss along the sensitive directions.
            baseline: Each row's mean, over the random rotations, of its
                worst loss along the rotated directions.
            positions: Zero-based row positions (repeats allowed).

        Returns:
            The ratio, None when the baseline loss is zero.
        """
        below = float(baseline[positions].mean())
        if below <= 0:
            return None
        return float(attacked[positions].mean()) / below
