"""Survival estimators: they learn from a duration and an event indicator.

Every estimator here follows one contract: `fit(features, duration, event=...)`
where `event` is 1 when the event was observed and 0 when the row was censored
(the follow-up ended first), `predict` returns a risk score (larger means the
event is expected sooner) and `predict_survival` returns the probability of
still being event-free at each requested time.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
from scipy import optimize
from sklearn import base
from sklearn import ensemble

logger = logging.getLogger(__name__)

BINS = 12
"""Default number of time intervals of `Boosting`."""

CAP = 300_000
"""Most person-interval records `Boosting` fits on; above it a random subset
of rows is drawn, so memory and time stay bounded whatever the row count."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Curve:
    """A right-continuous step function of time, such as a survival curve.

    Attributes:
        moments: Sorted jump times.
        levels: Value just after each jump time.
    """

    moments: numpy.ndarray
    levels: numpy.ndarray

    @classmethod
    def estimate(cls, duration: Any, event: Any) -> Self:
        """The Kaplan-Meier survival curve.

        Args:
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored.

        Returns:
            The curve over the distinct event times, holding the survival
            probability just after each.
        """
        time = numpy.asarray(duration, dtype=float)
        seen = numpy.asarray(event, dtype=bool)
        moments, happened = numpy.unique(time[seen], return_counts=True)
        ordered = numpy.sort(time)
        risk = len(ordered) - numpy.searchsorted(ordered, moments, "left")
        survival: numpy.ndarray = numpy.cumprod(1.0 - happened / risk)
        return cls(moments=moments, levels=survival)

    def at(self, times: Any, before: float) -> numpy.ndarray:
        """The value of the step function at each time.

        Args:
            times: Times at which to evaluate the function.
            before: Value before the first jump time.

        Returns:
            Array with one value per entry of `times`.
        """
        position = numpy.searchsorted(
            self.moments, numpy.asarray(times, dtype=float), "right"
        )
        padded = numpy.concatenate([[before], self.levels])
        found: numpy.ndarray = padded[position]
        return found


class Survival(base.RegressorMixin, base.BaseEstimator, abc.ABC):  # type: ignore[misc]  # scikit-learn ships no type information
    """Base class: `predict` is a risk score, `predict_survival` a curve."""

    @abc.abstractmethod
    def fit(self, features: Any, duration: Any, event: Any = None) -> Self:
        """Fits on durations and event indicators.

        Args:
            features: Covariate matrix.
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored; None means
                every row had the event.

        Returns:
            This fitted estimator.
        """

    @abc.abstractmethod
    def predict(self, features: Any) -> numpy.ndarray:
        """Risk score per row; larger means the event is expected sooner.

        Args:
            features: Covariate matrix.

        Returns:
            Array of shape `(n_rows,)` of risk scores.
        """

    @abc.abstractmethod
    def predict_survival(self, features: Any, times: Any) -> numpy.ndarray:
        """Probability of no event yet, shape `(rows, len(times))`.

        Args:
            features: Covariate matrix.
            times: Times at which to evaluate survival.

        Returns:
            Array of shape `(n_rows, len(times))` of survival probabilities.
        """

    @staticmethod
    def observed(duration: numpy.ndarray, event: Any) -> numpy.ndarray:
        """The event indicator as booleans, every row an event when absent.

        Args:
            duration: Follow-up time of each row, which sets the row count.
            event: 1 where the event was observed, 0 where censored, or None.

        Returns:
            Boolean array, one entry per row of `duration`.
        """
        if event is None:
            return numpy.ones(len(duration), dtype=bool)
        return numpy.asarray(event, dtype=bool)


class Marginal(Survival):
    """Ignores the features and predicts the population curve.

    Attributes:
        curve_: The Kaplan-Meier curve of the training rows.
    """

    def fit(self, features: Any, duration: Any, event: Any = None) -> Self:  # noqa: ARG002 -- fit signature of the survival estimators
        """Fits the Kaplan-Meier curve.

        Args:
            features: Covariate matrix.
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored; None means
                every row had the event.

        Returns:
            This fitted estimator.
        """
        time = numpy.asarray(duration, dtype=float)
        self.curve_ = Curve.estimate(time, self.observed(time, event))
        return self

    def predict(self, features: Any) -> numpy.ndarray:
        """Same risk for every row, so the ordering is no better than chance.

        Args:
            features: Matrix whose row count sets the output length.

        Returns:
            Array of zeros of shape `(n_rows,)`.
        """
        return numpy.zeros(features.shape[0])

    def predict_survival(self, features: Any, times: Any) -> numpy.ndarray:
        """The population curve repeated for each row.

        Args:
            features: Covariate matrix.
            times: Times at which to evaluate survival.

        Returns:
            Array of shape `(n_rows, len(times))` of survival probabilities.
        """
        curve = self.curve_.at(times, 1.0)
        return numpy.tile(curve, (features.shape[0], 1))


class Hazards(Survival):
    """Cox proportional hazards with a ridge penalty.

    The log hazard is linear in the features. Coefficients maximise the
    penalised partial likelihood (ties handled by the Breslow convention);
    the baseline hazard follows from the Breslow estimator.

    Attributes:
        penalty: Ridge strength on the coefficients.
        coefficients_: Fitted coefficients.
        baseline_: Cumulative baseline hazard, a step function of time.
        scale_: The largest training linear predictor, which the stored
            baseline is multiplied by `exp` of.
    """

    def __init__(self, penalty: float = 1.0) -> None:
        """Initializes the model.

        Args:
            penalty: Ridge strength; larger shrinks coefficients harder.
        """
        self.penalty = penalty

    def fit(self, features: Any, duration: Any, event: Any = None) -> Self:
        """Maximises the penalised partial likelihood.

        Args:
            features: Covariate matrix.
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored; None means
                every row had the event.

        Returns:
            This fitted estimator.
        """
        matrix = numpy.asarray(features, dtype=float)
        time = numpy.asarray(duration, dtype=float)
        seen = self.observed(time, event)
        order = numpy.argsort(time, kind="stable")
        matrix, time, seen = matrix[order], time[order], seen[order]
        first = numpy.searchsorted(time, time, side="left")
        fitted = optimize.minimize(
            self.objective,
            numpy.zeros(matrix.shape[1]),
            args=(matrix, seen, first),
            jac=True,
            method="L-BFGS-B",
        )
        self.coefficients_ = fitted.x
        eta = matrix @ self.coefficients_
        weight = numpy.exp(eta - eta.max())
        tail = numpy.cumsum(weight[::-1])[::-1][first]
        moments = numpy.unique(time[seen])
        increments = []
        for moment in moments:
            happened = (seen & (time == moment)).sum()
            risk = tail[numpy.searchsorted(time, moment, "left")]
            increments.append(happened / risk)
        self.scale_ = float(eta.max())
        self.baseline_ = Curve(moments=moments, levels=numpy.cumsum(increments))
        logger.debug(
            "Cox model fitted on %d row(s), %d event time(s)",
            len(time),
            len(moments),
        )
        return self

    def objective(
        self,
        beta: numpy.ndarray,
        matrix: numpy.ndarray,
        seen: numpy.ndarray,
        first: numpy.ndarray,
    ) -> tuple[float, numpy.ndarray]:
        """Penalised negative log partial likelihood and its gradient.

        Args:
            beta: Coefficient vector.
            matrix: Covariates sorted by time.
            seen: Event indicator of each sorted row.
            first: Index of the first row tied with each row's time.

        Returns:
            The objective value and its gradient with respect to `beta`.
        """
        eta = matrix @ beta
        shift = eta.max()
        weight = numpy.exp(eta - shift)
        tail = numpy.cumsum(weight[::-1])[::-1][first]
        weighted = numpy.cumsum((matrix * weight[:, None])[::-1], axis=0)[::-1][
            first
        ]
        logged = numpy.log(tail) + shift
        value = -(eta[seen] - logged[seen]).sum()
        mean = weighted[seen] / tail[seen, None]
        gradient = -(matrix[seen] - mean).sum(axis=0)
        return (
            value + 0.5 * self.penalty * float(beta @ beta),
            gradient + self.penalty * beta,
        )

    def predict(self, features: Any) -> numpy.ndarray:
        """Linear predictor (log relative hazard).

        Args:
            features: Covariate matrix.

        Returns:
            Array of shape `(n_rows,)` of linear predictors.
        """
        linear: numpy.ndarray = (
            numpy.asarray(features, dtype=float) @ self.coefficients_
        )
        return linear

    def predict_survival(self, features: Any, times: Any) -> numpy.ndarray:
        """Survival `exp(-B(t) * exp(eta))` for each row and time.

        Here `B` is the cumulative baseline hazard (Breslow, a step function
        that is 0 before the first event time) and `eta` the linear predictor.
        Internally the stored baseline is multiplied by `exp(scale_)` and
        `exp(eta)` divided by it (`scale_` is the largest training `eta`), so
        the product is unchanged.

        Args:
            features: Covariate matrix.
            times: Times at which to evaluate survival.

        Returns:
            Array of shape `(n_rows, len(times))` of survival probabilities.
        """
        cumulative = self.baseline_.at(times, 0.0)
        relative = numpy.exp(self.predict(features) - self.scale_)
        return numpy.exp(-numpy.outer(relative, cumulative))


class Boosting(Survival):
    """Boosted trees on a discrete-time hazard.

    Time is cut into intervals at quantiles of the observed durations. Each
    training row is expanded into one record per interval it was still
    at risk in, labelled 1 only in the interval where its event happened. A
    boosted classifier learns the hazard in an interval given the features and
    the interval, which captures non-linear effects and interactions that the
    Cox model cannot. Survival is the running product of one minus the hazard.

    Attributes:
        bins: Number of time intervals.
        learning_rate: Boosting learning rate.
        max_leaf_nodes: Largest tree.
        random_state: Seed.
        edges_: Upper edge of each interval.
        model_: Fitted hazard classifier.
    """

    def __init__(
        self,
        bins: int = BINS,
        learning_rate: float = 0.1,
        max_leaf_nodes: int = 15,
        random_state: int = 0,
    ) -> None:
        """Initializes the model.

        Args:
            bins: Number of time intervals.
            learning_rate: Boosting learning rate.
            max_leaf_nodes: Largest tree.
            random_state: Seed.
        """
        self.bins = bins
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state

    def locate(self, time: numpy.ndarray) -> numpy.ndarray:
        """Index of the interval each time falls in.

        Args:
            time: Times to place into intervals.

        Returns:
            Integer array of interval indices, capped at the last interval.
        """
        return numpy.minimum(
            numpy.searchsorted(self.edges_, time, side="left"),
            len(self.edges_) - 1,
        )

    def expand(
        self, matrix: numpy.ndarray, last: numpy.ndarray, hit: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """One record per row and interval the row was at risk in.

        Args:
            matrix: Covariate matrix.
            last: Index of the last interval each row was observed in.
            hit: Whether each row had the event in its last interval.

        Returns:
            The expanded covariates with the interval index as the final column,
            and the 0/1 label, which is 1 only in the interval of an event.
        """
        lengths = last + 1
        rows = numpy.repeat(numpy.arange(len(matrix)), lengths)
        offsets = numpy.arange(lengths.sum()) - numpy.repeat(
            numpy.cumsum(lengths) - lengths, lengths
        )
        labels = (hit[rows] & (offsets == last[rows])).astype(int)
        return numpy.column_stack([matrix[rows], offsets]), labels

    def fit(self, features: Any, duration: Any, event: Any = None) -> Self:
        """Builds the person-interval data and fits the hazard model.

        When the expanded data would exceed the row cap, a random subset of
        rows is used.

        Args:
            features: Covariate matrix.
            duration: Follow-up time of each row.
            event: 1 where the event was observed, 0 where censored; None means
                every row had the event.

        Returns:
            This fitted estimator.
        """
        matrix = numpy.asarray(features, dtype=float)
        time = numpy.asarray(duration, dtype=float)
        seen = self.observed(time, event)
        cuts = numpy.unique(
            numpy.quantile(
                time[seen] if seen.any() else time,
                numpy.linspace(0, 1, self.bins + 1)[1:],
            )
        )
        self.edges_ = cuts
        last = self.locate(time)
        average = float((last + 1).mean())
        if len(matrix) * average > CAP:
            keep = numpy.random.default_rng(self.random_state).choice(
                len(matrix),
                max(int(CAP / average), 1),
                replace=False,
            )
            logger.info(
                "discrete-time boosting keeps %d of %d row(s) under the "
                "%d-record cap",
                len(keep),
                len(matrix),
                CAP,
            )
            matrix, last, seen = matrix[keep], last[keep], seen[keep]
        expanded, labels = self.expand(matrix, last, seen)
        self.model_ = ensemble.HistGradientBoostingClassifier(
            learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            random_state=self.random_state,
        ).fit(expanded, labels)
        return self

    def hazards(self, features: Any) -> numpy.ndarray:
        """Hazard in each interval, shape `(rows, intervals)`.

        Args:
            features: Covariate matrix.

        Returns:
            Array of shape `(n_rows, n_intervals)` of hazards; zeros when
            training saw no event.
        """
        matrix = numpy.asarray(features, dtype=float)
        count = len(self.edges_)
        stacked = numpy.column_stack(
            [
                numpy.repeat(matrix, count, axis=0),
                numpy.tile(numpy.arange(count), len(matrix)),
            ]
        )
        if 1 not in self.model_.classes_:
            return numpy.zeros((len(matrix), count))
        probabilities: numpy.ndarray = self.model_.predict_proba(stacked)[
            :, 1
        ].reshape(len(matrix), count)
        return probabilities

    def predict(self, features: Any) -> numpy.ndarray:
        """Cumulative hazard over all intervals as the risk score.

        Args:
            features: Covariate matrix.

        Returns:
            Array of shape `(n_rows,)` of summed hazards.
        """
        return numpy.asarray(self.hazards(features).sum(axis=1))

    def predict_survival(self, features: Any, times: Any) -> numpy.ndarray:
        """Running product of one minus the hazard, read at each time.

        Args:
            features: Covariate matrix.
            times: Times at which to evaluate survival.

        Returns:
            Array of shape `(n_rows, len(times))` of survival probabilities.
        """
        curve = numpy.cumprod(1.0 - self.hazards(features), axis=1)
        interval = numpy.searchsorted(
            self.edges_, numpy.asarray(times, dtype=float), side="right"
        )
        padded = numpy.column_stack([numpy.ones(len(curve)), curve])
        return padded[:, interval]
