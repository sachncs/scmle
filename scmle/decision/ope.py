"""Off-policy evaluation of a target policy from a randomized log.

Setting: rows `(x_i, a_i, y_i)` logged under a behaviour policy `mu(a | x)`
with recorded probabilities, and a target policy `pi(a | x)` fixed before the
outcomes of the evaluation log are read. The value is `V(pi) = E[Y(pi)]`.
With `w_i = pi(a_i | x_i) / mu(a_i | x_i)` (clipped at `M` when declared):

    IPW   = mean(w y)
    SNIPS = sum(w y) / sum(w)
    DR    = mean( sum_a pi(a | x) q(x, a) + w (y - q(x, a_i)) )

`q` is an outcome model fitted on development data and frozen. The intervals
are normal with the sample variance of the influence function (the per-row
term minus its mean), clustered when clusters are given. Clipping at `M`
trades bias for variance; the clipped IPW of non-negative rewards is a lower
bound on the value, and the estimate is labelled as clipped.

Two gates decide whether a value is issued, both declared by the caller:
support (the target may put mass only where `mu >= eps`) and the Kish
effective sample size over `n`, computed from the unclipped weights. A
refusal returns no value. Whether the propensities were recorded decides the
tier: a log whose propensities are estimated from observational data still
gets a value, labelled `attested` with a statement from an eligible
identification strategy and `unverified` without one.
"""

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.evaluation.sequential import weighting

logger = logging.getLogger(__name__)

MATRIX_NDIM = 2
BINARY_ACTIONS = 2
ISSUED = "issued"
REFUSED = "refused"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Bandits:
    """A logged decision problem on `n` rows and `K` actions.

    Attributes:
        actions: Logged action index per row, in `0 .. K-1`.
        rewards: Logged reward per row.
        behaviour: `mu(a | x)` for every action, shape `(n, K)`; rows sum to
            one.
        target: `pi(a | x)` for every action, shape `(n, K)`.
        booster: `q(x, a)` for every action, shape `(n, K)`, from a
            model fitted on development data; None for IPW and SNIPS only.
        clusters: Cluster label per row, or None.
        randomized: Whether `behaviour` was recorded by a randomization
            (True) or estimated from observational data (False).
    """

    actions: NDArray[numpy.intp]
    rewards: NDArray[numpy.float64]
    behaviour: NDArray[numpy.float64]
    target: NDArray[numpy.float64]
    booster: NDArray[numpy.float64] | None = None
    clusters: NDArray[Any] | None = None
    randomized: bool = True

    def __post_init__(self) -> None:
        """Validates shapes and probabilities.

        Raises:
            ValueError: If there are no rows or `rewards` does not align with
                `actions`; if `behaviour` or `target` does not have shape
                `(n, K)`, has a negative entry or has a row that does not sum
                to one; if they differ in `K`; if an action index lies
                outside `0 .. K-1`; or if `booster` or `clusters` does
                not align with the rows.
        """
        n = len(self.actions)
        if self.rewards.shape != (n,) or n == 0:
            raise errors.InputError("rewards must align with actions")
        for name in ("behaviour", "target"):
            matrix = getattr(self, name)
            if matrix.ndim != MATRIX_NDIM or matrix.shape[0] != n:
                raise errors.InputError(f"{name} must have shape (n, K)")
            if (matrix < 0).any() or not numpy.allclose(
                matrix.sum(axis=1), 1.0
            ):
                raise errors.InputError(f"{name} rows must be probabilities")
        k = self.behaviour.shape[1]
        if self.target.shape[1] != k:
            raise errors.InputError("behaviour and target need the same K")
        if ((self.actions < 0) | (self.actions >= k)).any():
            raise errors.InputError("an action index is out of range")
        if self.booster is not None and self.booster.shape != (n, k):
            raise errors.InputError("outcome_model must have shape (n, K)")
        if self.clusters is not None and self.clusters.shape != (n,):
            raise errors.InputError("clusters must align with actions")

    def taken(self, matrix: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """The entry of `matrix` at each row's logged action.

        Args:
            matrix: A matrix of shape `(n, K)`.

        Returns:
            A vector of length `n` holding, for each row, the entry in the
            column of the action logged for that row.
        """
        result: NDArray[numpy.float64] = matrix[
            numpy.arange(len(self.actions)), self.actions
        ]
        return result

    def weights(
        self, clip: float | None
    ) -> tuple[NDArray[numpy.float64], float]:
        """Importance weights at the logged actions and the clipped share.

        Args:
            clip: Largest weight allowed, or None for no clipping.

        Returns:
            The weights `pi / mu` at the logged action of each row, clipped at
            `clip` when given, and the share of rows whose raw weight exceeded
            `clip` (0.0 when `clip` is None).
        """
        ratio = self.taken(self.target) / self.taken(self.behaviour)
        if clip is None:
            return ratio, 0.0
        return numpy.minimum(ratio, clip), float(numpy.mean(ratio > clip))

    def unsupported(self, floor: float) -> int:
        """Counts rows where the target puts mass on an action with `mu < eps`.

        Args:
            floor: The support floor `eps`.

        Returns:
            The number of rows with at least one action that has positive
            target probability and behaviour probability below `floor`.
        """
        bad = (self.target > 0) & (self.behaviour < floor)
        return int(bad.any(axis=1).sum())

    def screen(self, floor: float, minimum: float) -> tuple[float, list[str]]:
        """Runs the support and effective-sample-size gates of an estimate.

        Args:
            floor: Declared support floor.
            minimum: Declared floor for the effective sample size ratio,
                computed from the unclipped weights.

        Returns:
            The effective sample size ratio and the reason of each failed gate
            (empty when both pass).
        """
        raw = self.weights(None)[0]
        ess = weighting.Weights(values=raw).kish() / len(self.actions)
        reasons = []
        violations = self.unsupported(floor)
        if violations:
            reasons.append(
                f"support: {violations} rows put target mass where the logged "
                f"probability is below {floor}"
            )
        if ess < minimum:
            reasons.append(
                f"effective sample size ratio {ess:.3f} is below {minimum}"
            )
        return ess, reasons

    def evaluate(
        self,
        estimator: str = "dr",
        *,
        clip: float | None = None,
        propensity: float = 0.01,
        ess: float = 0.2,
        level: float = 0.95,
        eligible: bool = False,
    ) -> "Estimate":
        """Estimates `V(pi)` for a frozen target policy, or refuses.

        Args:
            estimator: `ipw`, `snips` or `dr`.
            clip: Declared weight clip, or None.
            propensity: Declared support floor.
            ess: Declared floor for the effective sample size ratio, which
                is computed from the unclipped weights.
            level: Confidence level of the interval.
            eligible: For a non-randomized log, whether an eligible
                identification strategy supports the propensities.

        Returns:
            The estimate; refused (no value or interval, tier `unverified`)
            when the support or ESS gate fails. A randomized log has tier
            `confirmed`; otherwise `attested` with an eligible strategy and
            `unverified` without.

        Raises:
            ValueError: If `estimator` is not one of `ESTIMATORS` or `level`
                is not strictly between 0 and 1. A `propensity` that is
                not a finite number is also rejected with a `ValueError`, as
                is `dr` without an outcome model when neither gate refuses.
        """
        method = Estimator.named(estimator)
        if not 0.0 < level < 1.0:
            raise errors.InputError("level must be strictly between 0 and 1")
        qualification.Field(name="min_propensity").finite(propensity)
        ratio, reasons = self.screen(propensity, ess)
        if reasons:
            logger.info(
                "off-policy value refused: %d gates failed", len(reasons)
            )
            return Estimate(
                status=REFUSED,
                estimator=estimator,
                value=None,
                interval=None,
                ess=ratio,
                truncation=0.0,
                reasons=tuple(reasons),
                tier=qualification.Tier.UNVERIFIED.value,
                clipped=clip is not None,
            )
        terms, share = method.terms(self, clip)
        centre, interval = Influence(
            values=terms, clusters=self.clusters
        ).interval(level)
        notes = []
        if clip is not None:
            notes.append(f"weights clipped at {clip}: {share:.1%} of rows")
        if self.randomized:
            tier = qualification.Tier.CONFIRMED.value
        elif eligible:
            tier = qualification.Tier.ATTESTED.value
            notes.append("propensities estimated; tier inherits the F10 tier")
        else:
            tier = qualification.Tier.UNVERIFIED.value
            notes.append("propensities estimated and no eligible F10 strategy")
        return Estimate(
            status=ISSUED,
            estimator=estimator,
            value=centre,
            interval=interval,
            ess=ratio,
            truncation=share,
            reasons=tuple(notes),
            tier=tier,
            clipped=clip is not None,
        )

    def contrast(
        self, baseline: ArrayLike, estimator: str = "dr", **gates: Any
    ) -> "Estimate":
        """`V(pi) - V(pi0)` for a baseline policy given as a `(n, K)` matrix.

        The two policies are evaluated on the same rows, so the interval comes
        from the influence function of the paired difference.

        Args:
            baseline: Probabilities `pi0(a | x)` of the baseline policy, shape
                `(n, K)`.
            estimator: `ipw`, `snips` or `dr`.
            **gates: The keyword arguments of `evaluate` (`clip`,
                `propensity`, `ess`, `level`, `eligible`).

        Returns:
            The refused estimate of the target or of the baseline if either is
            refused; otherwise the target's estimate with the value and
            interval of the difference and the smaller of the two effective
            sample size ratios. Invalid estimator, level or support floor are
            rejected with a `ValueError` by `evaluate`, and a `baseline` that
            is not an `(n, K)` matrix of probabilities by `Bandits`.
        """
        other = dataclasses.replace(
            self, target=numpy.asarray(baseline, dtype=float)
        )
        main = self.evaluate(estimator, **gates)
        base = other.evaluate(estimator, **gates)
        if main.status == REFUSED:
            return main
        if base.status == REFUSED:
            return base
        method = Estimator.named(estimator)
        clip = gates.get("clip")
        first = method.terms(self, clip)[0]
        second = method.terms(other, clip)[0]
        centre, interval = Influence(
            values=first - second, clusters=self.clusters
        ).interval(gates.get("level", 0.95))
        return dataclasses.replace(
            main,
            value=centre,
            interval=interval,
            ess=min(main.ess, base.ess),
        )


class Estimator(abc.ABC):
    """An off-policy estimator, registered by its `name`.

    Attributes:
        name: The estimator's name in a charter and an estimate.
        registry: Every estimator, by name, in registration order.
    """

    name: ClassVar[str] = ""
    registry: ClassVar[dict[str, type["Estimator"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under its `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Estimator.registry[cls.name] = cls

    @classmethod
    def named(cls, name: str) -> "Estimator":
        """The estimator registered under `name`.

        Args:
            name: `ipw`, `snips` or `dr`.

        Returns:
            An instance of the registered estimator.

        Raises:
            ValueError: If no estimator has that name.
        """
        if name not in cls.registry:
            raise errors.InputError(
                f"estimator must be one of {tuple(cls.registry)}"
            )
        return cls.registry[name]()

    @abc.abstractmethod
    def terms(
        self, log: Bandits, clip: float | None
    ) -> tuple[NDArray[numpy.float64], float]:
        """Per-row influence terms whose mean is the estimate.

        Args:
            log: The logged data, target policy and, for `dr`, the outcome
                model.
            clip: Largest importance weight allowed, or None.

        Returns:
            The term for each row, and the share of rows whose raw weight
            exceeded `clip` (0.0 when `clip` is None).
        """


class Ipw(Estimator):
    """Inverse propensity weighting: `mean(w y)`."""

    name = "ipw"

    def terms(
        self, log: Bandits, clip: float | None
    ) -> tuple[NDArray[numpy.float64], float]:
        """Per-row weighted rewards.

        Args:
            log: The logged data and target policy.
            clip: Largest importance weight allowed, or None.

        Returns:
            `w y` for each row and the clipped share.
        """
        w, share = log.weights(clip)
        return w * log.rewards, share


class Snips(Estimator):
    """Self-normalised inverse propensity weighting: `sum(w y) / sum(w)`."""

    name = "snips"

    def terms(
        self, log: Bandits, clip: float | None
    ) -> tuple[NDArray[numpy.float64], float]:
        """Per-row linearised terms of the ratio estimate.

        Args:
            log: The logged data and target policy.
            clip: Largest importance weight allowed, or None.

        Returns:
            The influence terms around the ratio and the clipped share.
        """
        w, share = log.weights(clip)
        value = float(numpy.sum(w * log.rewards) / numpy.sum(w))
        return w * (log.rewards - value) / float(numpy.mean(w)) + value, share


class Doubly(Estimator):
    """Doubly robust: the outcome model plus weighted residuals."""

    name = "dr"

    def terms(
        self, log: Bandits, clip: float | None
    ) -> tuple[NDArray[numpy.float64], float]:
        """Per-row direct value plus weighted residual.

        Args:
            log: The logged data, target policy and outcome model.
            clip: Largest importance weight allowed, or None.

        Returns:
            The doubly robust term for each row and the clipped share.

        Raises:
            ValueError: If the log has no outcome model.
        """
        w, share = log.weights(clip)
        if log.booster is None:
            raise errors.InputError("dr needs an outcome model")
        direct = (log.target * log.booster).sum(axis=1)
        resid = log.rewards - log.taken(log.booster)
        return direct + w * resid, share


ESTIMATORS = tuple(Estimator.registry)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Influence:
    """Per-row influence terms and the clusters that share them.

    Attributes:
        values: Per-row influence terms.
        clusters: Cluster label per row, or None to treat rows as
            independent.
    """

    values: NDArray[numpy.float64]
    clusters: NDArray[Any] | None = None

    def interval(self, level: float) -> tuple[float, tuple[float, float]]:
        """Mean and normal interval from the (cluster-)influence variance.

        Needs at least two rows, or at least two clusters when `clusters` is
        given; fewer fail with a division error.

        Args:
            level: Two-sided confidence level of the interval.

        Returns:
            The mean of `values` and the lower and upper ends of the normal
            interval around it.
        """
        values = self.values
        n = len(values)
        centre = float(values.mean())
        if self.clusters is None:
            se = float(values.std(ddof=1) / numpy.sqrt(n))
        else:
            labels = numpy.unique(self.clusters, return_inverse=True)[1]
            g = int(numpy.max(labels)) + 1
            sums = numpy.bincount(labels, weights=values - centre, minlength=g)
            se = float(numpy.sqrt(g / (g - 1) * numpy.sum(sums**2)) / n)
        z = float(stats.norm.ppf(1 - (1 - level) / 2))
        return centre, (centre - z * se, centre + z * se)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    """One estimate of a policy value, or the reason there is none.

    Attributes:
        status: `issued` or `refused`.
        estimator: One of `ESTIMATORS`.
        value: The estimate, or None when refused.
        interval: Two-sided normal interval from the influence function, or
            None when refused.
        ess: Kish effective sample size over `n`.
        truncation: Share of rows whose weight was clipped.
        reasons: Why the value was refused or labelled.
        tier: `confirmed`, `attested` or `unverified`.
        clipped: Whether a weight clip was declared (also True when the
            estimate was refused or no weight exceeded it).
    """

    status: str
    estimator: str
    value: float | None
    interval: tuple[float, float] | None
    ess: float
    truncation: float
    reasons: tuple[str, ...]
    tier: str
    clipped: bool

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "ess_ratio": "ess",
            "clipped_share": "truncation",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Returns the JSON-ready record.

        Returns:
            Every field of the estimate as a mapping.
        """
        return self.spelling.write(dataclasses.asdict(self))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ridge:
    """A per-action ridge regression of the reward, fitted and frozen.

    Attributes:
        coefficients: Intercept and slopes per action, shape `(1 + p, K)`.
    """

    coefficients: NDArray[numpy.float64]

    @classmethod
    def fit(
        cls,
        features: ArrayLike,
        actions: ArrayLike,
        rewards: ArrayLike,
        count: int,
        ridge: float = 1.0,
    ) -> Self:
        """Fits the reward of each action on development data.

        Fit it on development rows only and freeze it before the evaluation
        log is read.

        Args:
            features: Feature matrix of the development rows.
            actions: Logged action index of each row, in `0 .. count-1`.
            rewards: Logged reward of each row.
            count: Number of actions `K`.
            ridge: Ridge penalty on the feature coefficients (the intercept is
                not penalised). Rows whose action lies outside
                `0 .. count-1` are ignored.

        Returns:
            The fitted model.

        Raises:
            ValueError: If some action never appears in the fitting log.
        """
        x = numpy.asarray(features, dtype=float)
        a = numpy.asarray(actions)
        r = numpy.asarray(rewards, dtype=float)
        design = numpy.column_stack([numpy.ones(len(x)), x])
        penalty = ridge * numpy.eye(design.shape[1])
        penalty[0, 0] = 0.0
        coefficients = []
        for k in range(count):
            rows = a == k
            if not rows.any():
                raise errors.InputError(
                    f"action {k} never appears in the fitting log"
                )
            d = design[rows]
            coefficients.append(
                numpy.linalg.solve(d.T @ d + penalty, d.T @ r[rows])
            )
        return cls(coefficients=numpy.stack(coefficients, axis=1))

    def predict(self, features: ArrayLike) -> NDArray[numpy.float64]:
        """Predicts the reward of every action.

        Args:
            features: Feature matrix of the rows to predict.

        Returns:
            Predicted rewards, shape `(n, K)`.
        """
        z = numpy.asarray(features, dtype=float)
        result: NDArray[numpy.float64] = (
            numpy.column_stack([numpy.ones(len(z)), z]) @ self.coefficients
        )
        return result


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cutoff:
    """Treat iff the estimated effect exceeds `cut` (a one-parameter class).

    Attributes:
        cut: The cut on `tau_hat(x)`.
        objective: Mean penalised doubly robust gain of treating the rows
            above `cut` on the fitting log.
        penalty: Per-treated-row penalty used in the fit.
    """

    cut: float
    objective: float
    penalty: float

    @classmethod
    def tune(
        cls,
        log: Bandits,
        tau: ArrayLike,
        *,
        penalty: float = 0.0,
        clip: float | None = None,
    ) -> Self:
        """Chooses the cut on development data by penalised DR value.

        The class has one parameter, so the complexity penalty is the declared
        per-treated-row cost `penalty` (treatment cost plus any charter
        penalty). The held-out value, not this objective, is the evidence.

        Args:
            log: Development log with a binary action and an outcome model.
            tau: Estimated effect `tau_hat(x)` for each row.
            penalty: Cost charged for each treated row.
            clip: Largest inverse-propensity weight allowed, or None.

        Returns:
            The policy with the cut that maximises the mean penalised gain
            over the quantile grid of `tau`, or a policy that treats no row
            (its cut is the largest effect) when no cut has a positive
            objective.

        Raises:
            ValueError: If the log has no outcome model or does not have
                exactly two actions.
            ScmleError: If there is no candidate cut.
        """
        effect = numpy.asarray(tau, dtype=float)
        if log.booster is None or log.behaviour.shape[1] != BINARY_ACTIONS:
            raise errors.InputError(
                "policy fitting needs a binary action and a q model"
            )
        ratio = 1.0 / log.taken(log.behaviour)
        if clip is not None:
            ratio = numpy.minimum(ratio, clip)
        resid = log.rewards - log.taken(log.booster)
        gain = (log.booster[:, 1] - log.booster[:, 0]) + ratio * resid * (
            2.0 * (log.actions == 1) - 1.0
        )
        best: Self | None = None
        for cut in numpy.unique(
            numpy.quantile(effect, numpy.linspace(0, 1, 101))
        ):
            treat = effect > cut
            objective = float(
                numpy.mean(numpy.where(treat, gain - penalty, 0.0))
            )
            if best is None or objective > best.objective:
                best = cls(cut=float(cut), objective=objective, penalty=penalty)
        if best is None:
            logger.error("no candidate threshold")
            raise errors.ScmleError("no candidate threshold")
        none = cls(cut=float(numpy.max(effect)), objective=0.0, penalty=penalty)
        return best if best.objective > none.objective else none

    def probabilities(self, tau: ArrayLike) -> NDArray[numpy.float64]:
        """`pi(a | x)` for actions (0, 1) as an `(n, 2)` matrix.

        Args:
            tau: Estimated effect for each row.

        Returns:
            For each row, probability 1 on action 1 when the effect exceeds
            `cut` and on action 0 otherwise.
        """
        treat = (numpy.asarray(tau, dtype=float) > self.cut).astype(float)
        return numpy.column_stack([1.0 - treat, treat])
