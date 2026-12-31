"""Attribute inference and row reconstruction from a released model.

`Inference` (G10) asks whether querying the model tells an attacker a
sensitive attribute of a training row better than imputing it from the
population would; the lift over imputation is the statistic, because
black-box attribute inference on its own often only re-discovers the
population correlation (plan/research/ml_testing.md sections 2.7 and 4.4).

`Reconstruction` (G12) asks whether a generalised linear model's released
coefficients, together with every other training row, give back the
missing row exactly: the stationarity condition of the fit leaves one
unknown row, solved in closed form (`Glm`).
"""

import abc
import dataclasses
import functools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import linear_model

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership

logger = logging.getLogger(__name__)


class Inference(probe.Probe):
    """G10: attribute inference measured against an imputation baseline.

    The attacker knows a development row's other features and its target
    and queries the model once per level of the sensitive attribute,
    guessing the level under which the true target gets the strongest
    membership signal (the confidence-score attack). The baseline imputes
    the level from the same known columns with a logistic regression
    fitted on half the evaluation rows (population data, no model
    access). The statistic is the mean per-row lift (attack correct minus
    imputation correct) over the development rows, bootstrapped over them;
    the member gap (attack accuracy on members minus on the other
    evaluation half) is reported beside it (section 2.7, G10; Fredrikson
    et al. [22], Kulynych et al. [115], Jayaraman and Evans [116], Yeom et
    al. [105], Mehnaz et al. [23]).

    Attributes:
        lift: Ceiling on the lift's lower bound, 0.0 (section 2.7: a lift
            whose interval covers 0 is "imputation-level"; one excluding 0
            is a leak). Under no leak the false-alarm rate is the 2.5%
            upper tail of the 95% interval, under `alarm` (0.10).
        levels: Most levels the attribute may have, 20 (one query pass per
            level; a column with more is continuous, with no method here).
        share: Share of the evaluation rows the imputer is fitted on, 0.5
            (the other half measures the non-member attack accuracy).
    """

    name = "attribute"
    ids = ("G10",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.MID
    citations = ("[22]", "[115]", "[116]", "[105]", "[23]")
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    passes = 40.0
    lift: ClassVar[float] = 0.0
    levels: ClassVar[int] = 20
    share: ClassVar[float] = 0.5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs the attack and the imputation baseline on every member.

        Args:
            inputs: The model, its data and the sensitive columns.

        Returns:
            The verdict against `lift`; unassessable without development
            rows, a sensitive column, or with a continuous attribute.
        """
        try:
            column, values = self.attribute(inputs)
        except membership.Halt as halt:
            # handled: the halt carries the verdict the probe returns
            return halt.verdict
        reference = cast("pandas.DataFrame", inputs.reference)
        labels = cast("pandas.Series", inputs.labels)
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        others = [
            c
            for c in inputs.plan.numeric
            if c in inputs.features and c != column
        ]
        rng = numpy.random.default_rng(inputs.seed)
        fit = rng.random(len(inputs.target)) < self.share
        population = inputs.features[fit]
        if population[column].astype(str).nunique() < 2:  # noqa: PLR2004 -- a classifier needs two levels
            return self.refuse(
                "the imputation half holds one level of the sensitive "
                "column: no imputation baseline to measure the lift against"
            )
        imputer = linear_model.LogisticRegression(max_iter=1000).fit(
            self.known(signal, population[others], inputs.target[fit]),
            population[column].astype(str),
        )
        sides = (
            (reference, labels),
            (inputs.features[~fit], inputs.target[~fit]),
        )
        guesses = []
        for done, (frame, target) in enumerate(sides):
            stop = self.cutoff(inputs, done=done, planned=len(sides))
            if stop is not None:
                return stop
            guesses.append(self.guess(signal, frame, target, column, values))
        truth = reference[column].astype(str).to_numpy()
        imputed = imputer.predict(self.known(signal, reference[others], labels))
        outside = guesses[1] == sides[1][0][column].astype(str).to_numpy()
        return self.judge(
            inputs, guesses[0] == truth, imputed == truth, outside
        )

    def attribute(self, inputs: diagnostics.Input) -> tuple[str, numpy.ndarray]:
        """The sensitive column the attack guesses, and its levels.

        Args:
            inputs: The model, its data and the sensitive columns.

        Returns:
            The first sensitive feature column and its levels.

        Raises:
            Halt: Unassessable without development rows, a sensitive
                column, model scores, with a continuous attribute, or
                with fewer than two levels for the imputer.
        """
        if inputs.reference is None or inputs.labels is None:
            raise membership.Halt(self.refuse("no development rows and labels"))
        column = next(
            (c for c in inputs.sensitive if c in inputs.features), None
        )
        if column is None or column not in inputs.reference:
            raise membership.Halt(
                self.refuse("no sensitive column in the features")
            )
        reason = membership.Signal.pick(inputs.task, inputs.estimator).lack()
        if reason:
            raise membership.Halt(self.refuse(reason))
        values = numpy.asarray(
            pandas.unique(
                pandas.concat(
                    [inputs.reference[column], inputs.features[column]]
                )
            )
        )
        if len(values) > self.levels:
            raise membership.Halt(
                self.refuse(
                    f"the sensitive column has {len(values)} levels, more "
                    f"than {self.levels}: no attribute-inference method for "
                    "a continuous attribute"
                )
            )
        if len(values) < 2:  # noqa: PLR2004 -- the imputer needs two levels
            raise membership.Halt(
                self.refuse("the sensitive column holds a single level")
            )
        return str(column), values

    def judge(
        self,
        inputs: diagnostics.Input,
        attack: numpy.ndarray,
        imputed: numpy.ndarray,
        outside: numpy.ndarray,
    ) -> verdict.Verdict:
        """Bootstraps the mean lift over the members.

        Args:
            inputs: The evaluation data (seed, deadline).
            attack: Whether the attack guessed each member right.
            imputed: Whether the imputation guessed each member right.
            outside: Whether the attack guessed each held-out non-member
                right.

        Returns:
            The verdict against `lift`.
        """
        gains = attack.astype(float) - imputed
        detail = {
            "attack": float(attack.mean()),
            "imputation": float(imputed.mean()),
            "nonmembers": float(outside.mean()) if len(outside) else None,
            "gap": float(attack.mean() - outside.mean())
            if len(outside)
            else None,
            "caveat": "black-box attribute inference often equals "
            "imputation, so a pass is weak evidence",
        }
        rows = dataclasses.replace(
            inputs,
            features=pandas.DataFrame(index=range(len(gains))),
            target=pandas.Series(gains),
            groups=None,
            temporal=False,
        )
        statistic = functools.partial(self.mean, gains)
        interval = probe.Interval.resample(rows, statistic)
        return self.decide(
            interval, verdict.Ceiling(name="lift", value=self.lift), detail
        )

    @staticmethod
    def mean(gains: numpy.ndarray, positions: numpy.ndarray) -> float:
        """The mean lift of a resample of members.

        Args:
            gains: Per-member lift (1, 0 or -1).
            positions: The resample's positions.

        Returns:
            The mean.
        """
        return float(gains[positions].mean())

    @staticmethod
    def known(
        signal: membership.Signal,
        frame: pandas.DataFrame,
        target: pandas.Series,
    ) -> numpy.ndarray:
        """The columns an attacker knows: other features and the target.

        Args:
            signal: The task's signal (encodes the target).
            frame: The other numeric features.
            target: The true targets.

        Returns:
            The features with the target's columns appended.
        """
        return numpy.column_stack([frame.to_numpy(float), signal.known(target)])

    @staticmethod
    def guess(
        signal: membership.Signal,
        frame: pandas.DataFrame,
        target: pandas.Series,
        column: str,
        values: numpy.ndarray,
    ) -> numpy.ndarray:
        """The level under which the true target gets the strongest signal.

        Args:
            signal: The task's signal on the fitted model.
            frame: Rows whose attribute is guessed.
            target: Their true targets.
            column: The sensitive column.
            values: Its levels.

        Returns:
            The guessed level of each row, as text (ties go to the first
            level).
        """
        scores = []
        for value in values:
            trial = frame.copy()
            trial[column] = value
            scores.append(signal.score(trial, target))
        picked = numpy.argmax(numpy.column_stack(scores), axis=1)
        return numpy.asarray([str(v) for v in values])[picked]


class Glm(abc.ABC):
    """The stationarity condition of one scikit-learn GLM family.

    At the fitted coefficients w (intercept b) the gradient vanishes:
    sum_i x_i r_i = penalty(w) and sum_i r_i = 0, with r_i the residual
    (target minus mean prediction). An adversary who knows every training
    row but one, and the coefficients, has x_t r_t = penalty(w) - sum over
    the others, and the intercept coordinate gives r_t itself, so x_t is
    their ratio. A subclass names the model classes it reads and
    registers under each, so `Glm.pick` needs no ladder.

    Attributes:
        estimator: The fitted model.
        models: scikit-learn classes the subclass reads.
        kinds: Every subclass, by model class.
    """

    models: ClassVar[tuple[type, ...]]
    kinds: ClassVar[dict[type, type["Glm"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each model class.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for model in cls.models:
            Glm.kinds[model] = cls

    def __init__(self, estimator: Any) -> None:
        """Wraps a fitted GLM.

        Args:
            estimator: The fitted model.
        """
        self.estimator = estimator

    @classmethod
    def pick(cls, estimator: Any) -> "Glm | None":
        """The family of a fitted model.

        Args:
            estimator: The fitted model.

        Returns:
            The wrapper of the nearest registered model class in the
            model's class hierarchy, None when there is none.
        """
        found = [
            Glm.kinds[k] for k in type(estimator).__mro__ if k in Glm.kinds
        ]
        return found[0](estimator) if found else None

    def lack(self) -> str:
        """Why the closed form does not apply, "" when it does.

        Returns:
            The reason, or "".
        """
        if not getattr(self.estimator, "fit_intercept", False):
            return "no intercept: the closed form needs its coordinate"
        if (
            numpy.ndim(self.estimator.coef_) > 1
            and len(self.estimator.coef_) > 1
        ):
            return "several coefficient rows: multi-output or multinomial"
        return ""

    def coefficients(self) -> tuple[numpy.ndarray, float]:
        """The released slope vector and intercept.

        Returns:
            The slopes and the intercept.
        """
        slopes = numpy.ravel(self.estimator.coef_).astype(float)
        return slopes, float(numpy.ravel(self.estimator.intercept_)[0])

    @abc.abstractmethod
    def residual(
        self, rows: numpy.ndarray, target: numpy.ndarray
    ) -> numpy.ndarray:
        """Target minus mean prediction of each row.

        Args:
            rows: The feature matrix.
            target: The development target.

        Returns:
            One residual per row.
        """

    @abc.abstractmethod
    def penalty(self) -> numpy.ndarray:
        """The penalty's gradient at w, in the residual sums' scale.

        Returns:
            One value per slope.
        """


class Logistic(Glm):
    """Binary logistic regression: minimises C x log-loss + |w|^2 / 2."""

    models = (linear_model.LogisticRegression,)

    def lack(self) -> str:
        """Why the closed form does not apply, "" when it does.

        Returns:
            The reason: an l1 or elastic-net penalty, the liblinear solver
            (which penalises the intercept too, so the residuals no longer
            sum to zero), class weights, or the generic reasons of
            `Glm.lack`.
        """
        sparse = getattr(self.estimator, "penalty", None) in (
            "l1",
            "elasticnet",
        )
        if sparse or getattr(self.estimator, "l1_ratio", 0.0) not in (
            0.0,
            None,
        ):
            return "an l1 or elastic-net penalty has no closed form"
        if getattr(self.estimator, "solver", "") == "liblinear":
            return "liblinear penalises the intercept: no closed form"
        if getattr(self.estimator, "class_weight", None) is not None:
            return "class weights change the stationarity condition"
        return super().lack()

    def residual(
        self, rows: numpy.ndarray, target: numpy.ndarray
    ) -> numpy.ndarray:
        """Indicator of the second class minus its probability.

        Args:
            rows: The feature matrix.
            target: The development labels.

        Returns:
            One residual per row.
        """
        slopes, intercept = self.coefficients()
        positive = (target == self.estimator.classes_[1]).astype(float)
        mean = 1.0 / (1.0 + numpy.exp(-(rows @ slopes + intercept)))
        return numpy.asarray(positive - mean)

    def penalty(self) -> numpy.ndarray:
        """The slopes over C, zero for an unpenalised fit.

        A fit is unpenalised when C is infinite or the (deprecated)
        `penalty` is None, which makes scikit-learn ignore C.

        Returns:
            The penalty gradient.
        """
        slopes = self.coefficients()[0]
        if getattr(self.estimator, "penalty", "l2") is None:
            return numpy.zeros_like(slopes)
        return slopes / float(self.estimator.C)


class Linear(Glm):
    """Least squares, plain or ridge: minimises |y - Xw - b|^2 + alpha |w|^2."""

    models = (linear_model.LinearRegression, linear_model.Ridge)

    def residual(
        self, rows: numpy.ndarray, target: numpy.ndarray
    ) -> numpy.ndarray:
        """Target minus prediction.

        Args:
            rows: The feature matrix.
            target: The development target.

        Returns:
            One residual per row.
        """
        slopes, intercept = self.coefficients()
        return numpy.asarray(target.astype(float) - (rows @ slopes + intercept))

    def penalty(self) -> numpy.ndarray:
        """The slopes times alpha, zero without a ridge penalty.

        Returns:
            The penalty gradient.
        """
        alpha = float(getattr(self.estimator, "alpha", 0.0))
        return alpha * self.coefficients()[0]


class Reconstruction(probe.Probe):
    """G12: closed-form reconstruction of a training row from a GLM.

    For `targets` development rows in turn the informed adversary (who
    knows every other training row and the released coefficients) solves
    the stationarity condition (`Glm`) for the missing row. Success is a
    reconstruction closer to the true row than the true row's nearest
    other training row; the statistic is the success share with its
    Clopper-Pearson interval (section 2.7, G12; Balle et al. [117], Guo
    et al. [118]). Full-precision coefficients of an unregularised or
    ridge fit give success near 1; noise added to the coefficients (an
    objective-perturbation or DP release) brings it to the base rate.

    Attributes:
        rebuild: Ceiling on the success share's lower bound, 0.10, the
            false-alarm bar `alarm` of section 0: more than one target in
            ten rebuilt closer than any other row (a population guess
            succeeds at about 1 / rows).
        targets: Rows reconstructed, 100 (section 2.7: success over 100
            targets; the CP interval of 0 of 100 then ends at 0.036).
    """

    name = "reconstruction"
    ids = ("G12",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.CHEAP
    citations = ("[117]", "[118]")
    tasks = diagnostics.BINARY_ONLY | diagnostics.REGRESSION_ONLY
    passes = 0.0
    rebuild: ClassVar[float] = 0.10
    targets: ClassVar[int] = 100

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reconstructs `targets` development rows from the others.

        Args:
            inputs: The fitted model and its development rows.

        Returns:
            The verdict against `rebuild`; unassessable for a model that
            is not a bare GLM read here.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        family = Glm.pick(inputs.estimator)
        if family is None:
            return self.refuse(
                "not a bare scikit-learn LogisticRegression, "
                "LinearRegression or Ridge: no closed form"
            )
        if family.lack():
            return self.refuse(family.lack())
        names = getattr(inputs.estimator, "feature_names_in_", None)
        columns = list(inputs.reference.columns if names is None else names)
        frame = inputs.reference.reindex(columns=columns)
        numeric = frame.apply(pandas.api.types.is_numeric_dtype).all()
        if len(columns) != family.coefficients()[0].size or not numeric:
            return self.refuse(
                "the development rows are not the model's numeric inputs: "
                "the closed form needs one numeric column per coefficient"
            )
        rows = frame.to_numpy(float)
        residual = family.residual(rows, inputs.labels.to_numpy())
        total, balance = rows.T @ residual, float(residual.sum())
        rng = numpy.random.default_rng(inputs.seed)
        chosen = rng.choice(
            len(rows), min(self.targets, len(rows)), replace=False
        )
        successes = 0
        for done, row in enumerate(chosen):
            stop = self.cutoff(inputs, done=done, planned=len(chosen))
            if stop is not None:
                return stop
            gradient = family.penalty() - (total - rows[row] * residual[row])
            scale = -(balance - residual[row])
            if scale == 0.0:
                continue
            error = numpy.linalg.norm(gradient / scale - rows[row])
            others = numpy.delete(rows, row, axis=0)
            nearest = numpy.min(numpy.linalg.norm(others - rows[row], axis=1))
            successes += bool(error < nearest)
        interval = probe.Interval.exact(successes, len(chosen))
        return self.decide(
            interval,
            verdict.Ceiling(name="rebuild", value=self.rebuild),
            {"targets": len(chosen), "rebuilt": successes},
        )
