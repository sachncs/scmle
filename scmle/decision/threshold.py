"""Cost-sensitive thresholding with a calibration gate.

For a calibrated probability `p = P(y = 1 | x)` the expected cost of acting
is `(1 - p) c_FP` and of not acting `p c_FN`, so acting is optimal iff

    p >= t* = c_FP / (c_FP + c_FN).

That is optimal only if `p` is calibrated. This module therefore checks
calibration on development data first, with a binned chi-square test (equal
count bins; the statistic compares observed events to the sum of the
predicted probabilities, with the Bernoulli variance, and has `bins` degrees
of freedom because the probabilities are out of fold). If the check rejects,
a Platt recalibration fitted on development data is tried and re-checked on
cross-fitted recalibrated probabilities; if that also fails the grid search of
`scmle.models.thresholds` runs and the result is `unverified`. The false-alarm
rate of the check (gate A1c) and the excess cost of the rule (gate A1) are
measured by the certificates in `f11_certificates.json`; the rule is
`attested` only while both are current for this code and passed
(`fingerprint`), and is `unverified` otherwise, with the reason recorded.
Nothing here reads the final evaluation set.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import optimize
from scipy import stats

from scmle.assurance.charter import contracts
from scmle.assurance.detectors import hashing
from scmle.assurance.framing import costs
import scmle.certificates
from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.decision import netbenefit
from scmle.models import thresholds
from scmle.runtime import randomness

if TYPE_CHECKING:
    import pandas

logger = logging.getLogger(__name__)

BINS = 10
FOLDS = 5
CLIP = 1e-6
STORE = "f11_certificates.json"
GATES = ("A1", "A1c")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample:
    """Validated probabilities and 0/1 labels of equal length.

    Attributes:
        risk: Predicted probabilities, in [0, 1].
        labels: Labels, 0.0 or 1.0, aligned with `risk`.
    """

    risk: NDArray[numpy.float64]
    labels: NDArray[numpy.float64]

    @classmethod
    def pair(cls, p: ArrayLike, y: ArrayLike) -> "Sample":
        """Validates probabilities and labels.

        Args:
            p: Predicted probabilities.
            y: Labels, 0 or 1.

        Returns:
            The probabilities and the labels as float arrays.

        Raises:
            ValueError: If the shapes differ, or a probability is not finite
                or lies outside [0, 1]. Labels that are not a non-empty
                one-dimensional array of 0 and 1 are rejected by
                `costs.Outcomes.dichotomous` with a `ValueError`.
        """
        risk = numpy.asarray(p, dtype=float)
        labels = costs.Outcomes.dichotomous(y, "y")
        if risk.shape != labels.shape:
            logger.debug("refused probabilities and labels of unequal length")
            raise errors.InputError("p and y must have the same length")
        if (
            not numpy.isfinite(risk).all()
            or (risk < 0).any()
            or (risk > 1).any()
        ):
            logger.debug("refused probabilities outside [0, 1]")
            raise errors.InputError("p must lie in [0, 1]")
        return cls(risk=risk, labels=labels)

    def crossfit(self, seed: int) -> NDArray[numpy.float64]:
        """Recalibrated probabilities where each row's map never saw its label.

        Rows are split at random into `FOLDS` folds; the map applied to a
        fold is fitted on the other folds.

        Args:
            seed: Seed of the fold assignment.

        Returns:
            The cross-fitted probabilities, one per row, in input order.
        """
        risk, labels = self.risk, self.labels
        rng = randomness.Stream(
            seed=seed, component="decision.threshold.folds", index=0
        ).spawn()
        fold = rng.permutation(len(risk)) % FOLDS
        out = numpy.empty_like(risk)
        for k in range(FOLDS):
            held = fold == k
            out[held] = Recalibrator.fit(risk[~held], labels[~held]).apply(
                risk[held]
            )
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Calibration:
    """Result of the binned calibration test.

    Attributes:
        statistic: The chi-square statistic.
        degrees: Its degrees of freedom.
        p_value: Upper-tail probability.
        level: The level the check was run at.
        calibrated: Whether the check did not reject.
    """

    statistic: float
    degrees: int
    p_value: float
    level: float
    calibrated: bool

    @classmethod
    def hosmer(
        cls, p: ArrayLike, y: ArrayLike, level: float = 0.01, bins: int = BINS
    ) -> "Calibration":
        """Binned chi-square test that `E[y | p] = p`.

        Args:
            p: Out-of-fold probabilities.
            y: Labels.
            level: Level of the test, in (0, 1).
            bins: Equal-count bins by probability.

        Returns:
            The check: its statistic, `bins` degrees of freedom, upper-tail
            p-value, `level` and whether the p-value reached `level`
            (`calibrated`).

        Raises:
            ValueError: If `level` is not strictly between 0 and 1, or there
                are fewer than `5 * bins` rows. Invalid `p` or `y`, or `bins`
                below 2, are also rejected with a `ValueError` by
                `Sample.pair` and `qualification.Field.count`.
        """
        sample = Sample.pair(p, y)
        risk, labels = sample.risk, sample.labels
        if not 0.0 < level < 1.0:
            logger.debug("refused a calibration level outside (0, 1)")
            raise errors.InputError("level must be strictly between 0 and 1")
        qualification.Field(name="bins").count(bins, minimum=2)
        if len(risk) < 5 * bins:
            logger.debug("refused %d rows for %d bins", len(risk), bins)
            raise errors.InputError("too few rows for the calibration check")
        order = numpy.argsort(risk, kind="stable")
        statistic = 0.0
        for part in numpy.array_split(order, bins):
            expected = float(risk[part].sum())
            variance = float((risk[part] * (1.0 - risk[part])).sum())
            observed = float(labels[part].sum())
            statistic += (observed - expected) ** 2 / max(variance, 1e-12)
        value = float(stats.chi2.sf(statistic, bins))
        return cls(
            statistic=statistic,
            degrees=bins,
            p_value=value,
            level=level,
            calibrated=value >= level,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recalibrator:
    """Platt scaling `sigmoid(a + b logit(p))`, fitted on development data.

    Attributes:
        intercept: The intercept `a`.
        slope: The slope `b` on the logit of the probability.
    """

    intercept: float
    slope: float

    @classmethod
    def fit(cls, p: ArrayLike, y: ArrayLike) -> "Recalibrator":
        """Maximum-likelihood Platt scaling (two parameters, no penalty).

        Args:
            p: Probabilities to recalibrate; clipped to `[CLIP, 1 - CLIP]`.
            y: Labels, 0 or 1.

        Returns:
            The fitted intercept and slope.

        Raises:
            ValueError: If `p` or `y` is invalid (`Sample.pair`).
        """
        sample = Sample.pair(p, y)
        clipped = numpy.clip(sample.risk, CLIP, 1.0 - CLIP)
        loss = Likelihood(
            feature=numpy.log(clipped / (1.0 - clipped)), labels=sample.labels
        )
        fitted = optimize.minimize(
            loss.value,
            numpy.array([0.0, 1.0]),
            jac=loss.gradient,
            method="BFGS",
        )
        return cls(intercept=float(fitted.x[0]), slope=float(fitted.x[1]))

    def apply(self, p: ArrayLike) -> NDArray[numpy.float64]:
        """Recalibrates probabilities.

        Args:
            p: Probabilities; clipped to `[CLIP, 1 - CLIP]` first.

        Returns:
            The recalibrated probabilities, same shape as `p`.
        """
        risk = numpy.clip(numpy.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
        score = self.intercept + self.slope * numpy.log(risk / (1.0 - risk))
        result: NDArray[numpy.float64] = 1.0 / (1.0 + numpy.exp(-score))
        return result


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Likelihood:
    """Negative Bernoulli log-likelihood of a Platt map on fixed data.

    Attributes:
        feature: The logit of each clipped probability.
        labels: Labels, 0.0 or 1.0, aligned with `feature`.
    """

    feature: NDArray[numpy.float64]
    labels: NDArray[numpy.float64]

    def value(self, theta: NDArray[numpy.float64]) -> float:
        """The negative log-likelihood at `theta`.

        Args:
            theta: Intercept and slope.

        Returns:
            The summed negative log-likelihood.
        """
        score = theta[0] + theta[1] * self.feature
        return float(
            numpy.sum(numpy.logaddexp(0.0, score) - self.labels * score)
        )

    def gradient(self, theta: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """The gradient of `value` at `theta`.

        Args:
            theta: Intercept and slope.

        Returns:
            The derivatives by intercept and by slope.
        """
        score = theta[0] + theta[1] * self.feature
        residual = 1.0 / (1.0 + numpy.exp(-score)) - self.labels
        return numpy.array([residual.sum(), (residual * self.feature).sum()])


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Threshold:
    """A frozen decision rule: act iff the (recalibrated) probability >= t.

    Attributes:
        threshold: The cut on the (recalibrated) probability.
        path: `bayes`, `recalibrated` or `grid`.
        recalibrator: The Platt map when `path` is `recalibrated`.
    """

    threshold: float
    path: str
    recalibrator: Recalibrator | None = None

    @staticmethod
    def breakeven(alarm: float, miss: float) -> float:
        """Returns the Bayes threshold `t* = c_FP / (c_FP + c_FN)`.

        Args:
            alarm: Cost of a false positive; positive.
            miss: Cost of a false negative; positive.

        Returns:
            The probability above which acting has the lower expected cost,
            in (0, 1).

        Raises:
            ValueError: If either cost is not positive. A cost that is not a
                finite number is rejected by `qualification.Field.finite`
                with a `ValueError`.
        """
        fp = qualification.Field(name="alarm").finite(alarm)
        fn = qualification.Field(name="miss").finite(miss)
        if fp <= 0 or fn <= 0:
            logger.debug("refused a cost that is not positive")
            raise errors.InputError("alarm and miss must both be positive")
        return fp / (fp + fn)

    def span(
        self,
        p: NDArray[numpy.float64],
        y: NDArray[numpy.float64],
        model: costs.Tariff,
        points: int = 41,
    ) -> tuple[float, float] | None:
        """Span of `t` in the chartered range where the rule beats both.

        Args:
            p: Raw probabilities.
            y: Labels, 0 or 1.
            model: The cost model giving the chartered range of `t`.
            points: Number of grid points across the range.

        Returns:
            The first and last grid value of the longest run of thresholds at
            which the rule's net benefit exceeds both treating everyone and
            treating no one, or None if there is none.
        """
        acts = self.act(p)
        grid = numpy.linspace(model.low, model.high, points)
        good = numpy.array(
            [
                costs.Outcomes(y).benefit(acts, t)
                > max(costs.Outcomes(y).everyone(t), 0.0)
                for t in grid
            ]
        )
        return netbenefit.Grid(thresholds=grid).stretch(good)

    def act(self, p: ArrayLike) -> NDArray[numpy.float64]:
        """Applies the rule.

        Args:
            p: Raw probabilities.

        Returns:
            1.0 where the (recalibrated) probability reaches the threshold,
            otherwise 0.0, one per input.
        """
        risk = numpy.asarray(p, dtype=float)
        if self.recalibrator is not None:
            risk = self.recalibrator.apply(risk)
        return (risk >= self.threshold).astype(float)

    @property
    def uncalibrated(self) -> float | None:
        """The equivalent cut on the raw probability, or None.

        A Platt map with a positive slope is increasing, so acting when the
        recalibrated probability reaches `t` is acting when the raw one
        reaches the returned cut. A non-increasing map has no such cut.
        """
        r = self.recalibrator
        if r is None:
            return self.threshold
        if r.slope <= 0:
            return None
        score = numpy.log(self.threshold / (1.0 - self.threshold))
        return float(1.0 / (1.0 + numpy.exp(-(score - r.intercept) / r.slope)))

    @property
    def digest(self) -> str:
        """The hash identifying the frozen rule (not its actions)."""
        r = self.recalibrator
        label = f"{self.path}|{r.intercept!r}|{r.slope!r}" if r else self.path
        return netbenefit.Examiner.digest(label, self.threshold)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholding:
    """What the thresholding step produced on development data.

    Attributes:
        rule: The frozen rule.
        tier: `attested` when every cost came from a person and the Bayes
            or recalibrated path ran, otherwise `unverified`.
        check: The calibration check on the raw probabilities.
        recheck: The check on cross-fitted recalibrated probabilities, or
            None when the raw probabilities passed.
        cost: Mean cost per row of the rule on the development rows.
        interval: Bootstrap interval of that cost (cluster bootstrap
            when clusters are given).
        stable: First and last value of the longest run of grid points
            of `t` inside the chartered range at which the rule's development
            net benefit beats treating all and treating none, or None.
        warrant: Whether the certificates of gates A1 and A1c let the
            rule be `attested`, and why; None when not read.
    """

    rule: Threshold
    tier: str
    check: Calibration
    recheck: Calibration | None
    cost: float
    interval: tuple[float, float]
    stable: tuple[float, float] | None
    warrant: scmle.certificates.Warrant | None = None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "expected_cost": "cost",
            "cost_interval": "interval",
            "stable_range": "stable",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            The threshold, path, rule hash, tier, both checks, expected
            cost, cost interval, stable range and the certificate warrant,
            with tuples as lists.
        """
        return self.spelling.write(
            {
                "threshold": self.rule.threshold,
                "path": self.rule.path,
                "rule_hash": self.rule.digest,
                "tier": self.tier,
                "check": dataclasses.asdict(self.check),
                "recheck": (
                    None
                    if self.recheck is None
                    else dataclasses.asdict(self.recheck)
                ),
                "expected_cost": self.cost,
                "cost_interval": list(self.interval),
                "stable_range": (
                    None if self.stable is None else list(self.stable)
                ),
                "certificate": (
                    None
                    if self.warrant is None
                    else dataclasses.asdict(self.warrant)
                ),
            }
        )

    @staticmethod
    def bound(
        y: NDArray[numpy.float64],
        acts: NDArray[numpy.float64],
        model: costs.Tariff,
        clusters: ArrayLike | None,
        replicates: int,
        seed: int,
    ) -> tuple[float, float]:
        """95% percentile interval of the mean cost per row.

        Args:
            y: Labels, 0 or 1.
            acts: Actions of the rule, 0 or 1, aligned with `y`.
            model: The cost model giving the cost of each (action, outcome).
            clusters: Cluster label per row, or None to resample rows.
            replicates: Number of bootstrap replicates.
            seed: Seed of the bootstrap stream.

        Returns:
            The 2.5% and 97.5% quantiles of the bootstrapped mean cost per
            row. With clusters, whole clusters are resampled. Clusters that
            are not one-dimensional are rejected with a `ValueError` by
            `netbenefit.Clusters.factorize`.
        """
        cell = numpy.where(
            acts == 1.0,
            numpy.where(y == 1.0, model.c_11, model.c_10),
            numpy.where(y == 1.0, model.c_01, model.c_00),
        )
        groups = netbenefit.Clusters.factorize(clusters).codes
        rng = randomness.Stream(
            seed=seed, component="decision.threshold.cost", index=0
        ).spawn()
        if groups is None:
            draws = rng.integers(0, len(cell), size=(replicates, len(cell)))
            means = cell[draws].mean(axis=1)
        else:
            size = int(numpy.max(groups)) + 1
            sums = numpy.bincount(groups, weights=cell, minlength=size)
            rows = numpy.bincount(groups, minlength=size).astype(float)
            picks = rng.integers(0, size, size=(replicates, size))
            means = sums[picks].sum(axis=1) / rows[picks].sum(axis=1)
        return float(numpy.quantile(means, 0.025)), float(
            numpy.quantile(means, 0.975)
        )

    @classmethod
    def operate(
        cls,
        p: ArrayLike,
        y: ArrayLike,
        model: costs.Tariff,
        *,
        level: float = 0.01,
        clusters: ArrayLike | None = None,
        replicates: int = 500,
        seed: int = 0,
    ) -> "Thresholding":
        """Chooses the operating threshold on development data only.

        If the probabilities pass a calibration check, the rule is the Bayes
        threshold of the cost model. Otherwise the probabilities are
        recalibrated with Platt scaling when a cross-fitted recheck passes
        and the slope is positive; failing that, the threshold is the
        cost-minimising cut found on a grid. A grid rule, a cost model with
        unverified entries, or gates A1 and A1c without a current, passing
        certificate (`fingerprint`) is labelled `unverified`; otherwise the
        tier is `attested`.

        Args:
            p: Out-of-fold development probabilities.
            y: Development labels, 0 or 1.
            model: The chartered cost model.
            level: Significance level, in (0, 1), of the calibration checks.
            clusters: Entity labels when the split is grouped, so the cost
                interval resamples whole entities; None resamples rows.
            replicates: Bootstrap replicates for the cost interval.
            seed: Seed of the cross-fitting and of the bootstrap.

        Returns:
            The frozen rule with its tier, calibration checks, expected
            cost, cost interval and stable threshold range (None if there is
            none).

        Raises:
            ValueError: If an input is invalid (`Sample.pair`,
                `Calibration.hosmer`, `Threshold.breakeven`).
        """
        sample = Sample.pair(p, y)
        risk, labels = sample.risk, sample.labels
        first = Calibration.hosmer(risk, labels, level)
        recheck = None
        target = Threshold.breakeven(model.alarm, model.miss)
        if first.calibrated:
            rule = Threshold(threshold=target, path="bayes")
        else:
            recheck = Calibration.hosmer(sample.crossfit(seed), labels, level)
            platt = Recalibrator.fit(risk, labels)
            if recheck.calibrated and platt.slope > 0:
                rule = Threshold(
                    threshold=target, path="recalibrated", recalibrator=platt
                )
            else:
                pricing = thresholds.Costs(alarm=model.alarm, miss=model.miss)
                cut = pricing.argmax(risk, labels.astype(bool))[0]
                rule = Threshold(threshold=cut, path="grid")
        acts = rule.act(risk)
        warrant = scmle.certificates.Shelf(name=STORE).examine(
            cls.fingerprint()
        )
        tier = (
            "attested"
            if rule.path != "grid" and not model.unreviewed and warrant.gating
            else "unverified"
        )
        logger.info("threshold rule took the %s path, %s", rule.path, tier)
        return cls(
            rule=rule,
            tier=tier,
            check=first,
            recheck=recheck,
            cost=costs.Outcomes(labels).price(acts, model),
            interval=cls.bound(labels, acts, model, clusters, replicates, seed),
            stable=rule.span(risk, labels, model),
            warrant=warrant,
        )

    @classmethod
    def fingerprint(cls) -> dict[str, str]:
        """Hashes the package code each certified gate of the rule rests on.

        The harness must store these as each gate's `method_hash` in
        `f11_certificates.json` for the certificate to be read as current.

        Returns:
            Gate key (`GATES`) to the code hash of its package code.
        """
        return {
            "A1": hashing.Code(
                objects=(
                    cls.operate,
                    Calibration.hosmer,
                    Recalibrator.fit,
                    Likelihood,
                    Sample.crossfit,
                    Threshold,
                )
            ).digest(),
            "A1c": hashing.Code(objects=(Calibration.hosmer,)).digest(),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Chooser:
    """Chooses a classifier's binary decision threshold on development data.

    Attributes:
        fitted: The selected classifier refit on the development rows (a
            scikit-learn classifier: its second class, `classes_[1]`, is the
            positive one).
        charter: The charter with a decision layer and cost model, or None.
        seed: Seed of the chartered rule's calibration check.
    """

    fitted: Any
    charter: contracts.Charter | None
    seed: int

    def freeze(
        self,
        probabilities: NDArray[numpy.float64],
        actual: NDArray[numpy.bool_],
        rows: int,
    ) -> tuple[Any, records.Layout]:
        """Wraps the classifier in the chartered cost model's frozen threshold.

        The rule is chosen on out-of-fold development probabilities only and
        is frozen (`Thresholding.operate`): the cost model's Bayes cut if the
        probabilities pass the calibration check, a recalibrated cut if they
        pass after recalibration, otherwise a cut searched on a grid. A
        recalibrating rule is expressed as the equivalent cut on the raw
        probability, so the served classifier needs no extra stage.

        Args:
            probabilities: Out-of-fold development probabilities.
            actual: Whether each of those rows is of the positive class.
            rows: Number of validation rows, recorded in the description.

        Returns:
            The thresholded classifier and a description holding the
            objective, the raw threshold, the number of validation rows, the
            rule's own record (`f11`) and the cost model's hash.

        Raises:
            ScmleError: If there is no charter, the charter has no decision
                layer or cost model, or the chosen rule has no raw threshold.
        """
        charter = self.charter
        layer = None if charter is None else charter.decision
        model = None if charter is None else charter.costs
        if charter is None or layer is None or model is None:
            logger.debug("refused a charter without a decision layer")
            raise errors.ScmleError("the charter has no decision layer")
        chosen = Thresholding.operate(
            probabilities,
            actual.astype(float),
            model,
            level=layer.model.calibration,
            replicates=charter.budget.permutations,
            seed=self.seed,
        )
        cut = chosen.rule.uncalibrated
        if cut is None:
            logger.debug("refused a rule with no raw threshold")
            raise errors.ScmleError("the chosen rule has no raw threshold")
        description = {
            "objective": "chartered_cost",
            "threshold": cut,
            "validation_rows": rows,
            "f11": chosen.encode(),
            "cost_model_hash": model.digest,
        }
        return thresholds.Classifier.around(self.fitted, cut), description

    def choose(
        self,
        build: Callable[[], models.Estimator],
        rows: "tuple[pandas.DataFrame, pandas.Series]",
        folds: Sequence[tuple[Sequence[int], Sequence[int]]],
        settings: tasks.Threshold,
    ) -> tuple[Any, records.Layout]:
        """Chooses the binary decision threshold on development data only.

        Each validation row is scored by a model built afresh (`build`) and
        fitted without it, so the final test rows are never read. A
        charter's cost model takes precedence over the settings' objective
        (`freeze`); otherwise the threshold maximises the settings'
        objective on the out-of-fold probabilities.

        Args:
            build: Factory of the unfitted selected classifier.
            rows: The development features and labels.
            folds: `(fit positions, validation positions)` pairs.
            settings: The objective and the misclassification costs.

        Returns:
            The classifier wrapped with the threshold, and a description of
            the decision: objective, threshold and validation rows, plus the
            validation score (objective) or the rule's record (charter).
        """
        features, target = rows
        probabilities, positions = thresholds.Folds(pairs=folds).heldout(
            build, features, target
        )
        positive = self.fitted.classes_[1]
        actual = (target.iloc[positions] == positive).to_numpy()
        if self.charter is not None:
            return self.freeze(probabilities, actual, len(positions))
        objective = thresholds.Objective.named(
            settings.objective, alarm=settings.alarm, miss=settings.miss
        )
        cut, score = objective.argmax(probabilities, actual)
        description = {
            "objective": settings.objective,
            "threshold": cut,
            "validation_score": score,
            "validation_rows": len(positions),
        }
        return thresholds.Classifier.around(self.fitted, cut), description
