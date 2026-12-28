"""Monte Carlo properties of the ledger's error budgets under simulated nulls.

Each simulated project draws its e-values from the betting e-process of
`scmle.decision.anytime` on a Bernoulli stream, stopped adaptively by the
ledger's own history: a hypothesis stops when its e-value reaches the level
the ledger currently assigns it, or after `LENGTH` observations. This is the
adaptive analyst of risk 4.2 of plan/research/related_work.md. Every
tolerance below is a one-sided normal bound with a stated z, and every run
is seeded, so a failure is reproducible from the hypothesis example.
"""

from fractions import Fraction
import logging
import math

from hypothesis import given
from hypothesis import HealthCheck
from hypothesis import settings
from hypothesis import strategies
import numpy

from scmle.assurance.ledger import online_fdr
from scmle.decision import anytime

logger = logging.getLogger(__name__)

LENGTH = 30
"""Observations per hypothesis before the analyst stops anyway."""

Z = 4.5
"""One-sided normal quantile of every Monte Carlo tolerance.

``P(N(0, 1) > 4.5) = 3.4e-6``; over at most a few hundred cells and examples
per run the chance of a false failure stays below ``1e-3`` (union bound).
"""

MINIMUM_CELL = 200
"""Fewest e-values a history cell needs before its mean is checked.

With fewer, the sample standard deviation of a heavy-right-tailed e-value is
itself too noisy for the normal tolerance to be trusted.
"""

SIGNAL = 0.2
"""Mean shift of a signal arm, on the unit scale of the stream."""

SETTINGS = settings(
    max_examples=5,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


class Projects:
    """Simulated ledger histories with adaptively stopped e-values."""

    @classmethod
    def paths(
        cls, generator: numpy.random.Generator, count: int, mean: float
    ) -> numpy.ndarray:
        """Draws log e-process paths of a Bernoulli stream against 1/2.

        Args:
            generator: The seeded random generator.
            count: Number of paths.
            mean: True success probability of the stream.

        Returns:
            Log e-values, shape ``(count, LENGTH)``, for the null mean 1/2.
        """
        draws = (generator.random((count, LENGTH)) < mean).astype(float)
        return anytime.Mixture(null=0.5).grow(draws)

    @classmethod
    def stop(
        cls, paths: numpy.ndarray, levels: list[Fraction]
    ) -> numpy.ndarray:
        """Stops each path when it reaches ``1 / level`` or at the end.

        Args:
            paths: Log e-process paths, one row per project.
            levels: The level the ledger assigns each project's hypothesis.

        Returns:
            The e-value of each path at its stopping time.
        """
        values = numpy.empty(len(paths))
        for row, (path, level) in enumerate(zip(paths, levels, strict=True)):
            target = math.inf if level == 0 else -math.log(float(level))
            hits = numpy.flatnonzero(path >= target)
            index = int(hits[0]) if hits.size else LENGTH - 1
            values[row] = math.exp(min(path[index], anytime.MAX_LOG))
        return values

    @classmethod
    def bound(cls, sample: numpy.ndarray) -> float:
        """Gives the one-sided upper tolerance of a Monte Carlo mean.

        Args:
            sample: The e-values of one history cell.

        Returns:
            ``Z`` standard errors of the sample mean.
        """
        return Z * float(sample.std(ddof=1)) / math.sqrt(len(sample))


class TestNullMeanGivenHistory:
    """Each null e-value has mean at most one given the ledger's history."""

    @SETTINGS
    @given(
        strategies.integers(0, 2**32 - 1),
        strategies.sampled_from([online_fdr.ELOND, online_fdr.EBH]),
        strategies.sampled_from([Fraction(1, 20), Fraction(1, 5)]),
        strategies.integers(2, 6),
    )
    def test_mean_is_at_most_one_in_every_history_cell(
        self, seed, rule, alpha, horizon
    ):
        projects = 3000
        generator = numpy.random.default_rng(seed)
        tester = online_fdr.Settings(
            rule=rule, alpha=alpha, horizon=horizon
        ).build()
        states = [online_fdr.State()] * projects
        previous = numpy.zeros(projects, dtype=bool)
        cells: dict[tuple[int, int, bool], list[float]] = {}
        for time in range(1, horizon + 1):
            levels = [tester.level(state) for state in states]
            values = Projects.stop(
                Projects.paths(generator, projects, 0.5), levels
            )
            for row, state in enumerate(states):
                key = (time, min(len(state.rejections), 1), bool(previous[row]))
                cells.setdefault(key, []).append(float(values[row]))
                states[row] = tester.step(
                    state, online_fdr.Evidence(e=float(values[row]))
                ).state
            previous = values > 1.0
        checked = 0
        for key, items in sorted(cells.items()):
            sample = numpy.asarray(items)
            if len(sample) < MINIMUM_CELL:
                continue
            checked += 1
            mean = float(sample.mean())
            logger.info(
                "history cell %s: n=%d mean=%.4f", key, len(sample), mean
            )
            assert mean <= 1.0 + Projects.bound(sample), key
        assert checked >= horizon


class TestLifetimeFalsePromotion:
    """The promotion stream keeps P(any false promotion) at most alpha."""

    @SETTINGS
    @given(
        strategies.integers(0, 2**32 - 1),
        strategies.sampled_from([Fraction(1, 20), Fraction(1, 10)]),
        strategies.integers(1, 8),
    )
    def test_all_null_promotions_stay_within_alpha(self, seed, alpha, horizon):
        projects = 4000
        discoveries = 3
        generator = numpy.random.default_rng(seed)
        spending = 0
        shared = 0
        for ignored in range(projects):
            allocation = online_fdr.Allocation.declare(
                Fraction(1, 10), alpha, discoveries + horizon, horizon
            )
            pooled = online_fdr.Settings(
                rule=online_fdr.ELOND,
                alpha=alpha,
                horizon=discoveries + horizon,
            ).build()
            state = online_fdr.State()
            for ignored in range(discoveries):
                verdict = allocation.decide(
                    "dataset", online_fdr.Evidence(e=1e9)
                )
                assert verdict.status == "rejected"
                state = pooled.step(state, online_fdr.Evidence(e=1e9)).state
            false_promotion = False
            false_pooled = False
            for ignored in range(horizon):
                rule = allocation.rules[online_fdr.PROMOTION]
                level = rule.level(allocation.states[online_fdr.PROMOTION])
                value = float(
                    Projects.stop(Projects.paths(generator, 1, 0.5), [level])[0]
                )
                verdict = allocation.decide(
                    online_fdr.PROMOTION, online_fdr.Evidence(e=value)
                )
                false_promotion |= verdict.status == "rejected"
                step = pooled.step(state, online_fdr.Evidence(e=value))
                state = step.state
                false_pooled |= step.rejected
            spending += false_promotion
            shared += false_pooled
        rate = spending / projects
        pooled_rate = shared / projects
        tolerance = Z * math.sqrt(float(alpha) * (1 - float(alpha)) / projects)
        # The arm risk 4.1 says can fail is reported first: one e-LOND
        # stream shared with true discoveries inherits their raised level.
        # It has no bound to assert; with LENGTH observations the betting
        # e-value rarely reaches either level, so the two rates are close.
        logger.info(
            "shared e-LOND stream: P(false promotion)=%.4f (alpha %s)",
            pooled_rate,
            alpha,
        )
        logger.info(
            "promotion sub-budget: P(false promotion)=%.4f (alpha %s, "
            "tolerance %.4f)",
            rate,
            alpha,
            tolerance,
        )
        assert rate <= float(alpha) + tolerance


class TestPower:
    """With signal, the promotion stream promotes, so a pass is not vacuous."""

    @SETTINGS
    @given(
        strategies.integers(0, 2**32 - 1),
        strategies.sampled_from([Fraction(1, 20), Fraction(1, 10)]),
        strategies.integers(1, 4),
    )
    def test_signal_arms_report_power(self, seed, alpha, horizon):
        projects = 1000
        generator = numpy.random.default_rng(seed)
        promoted = 0
        refused = 0
        for ignored in range(projects):
            allocation = online_fdr.Allocation.declare(
                Fraction(1, 10), alpha, None, horizon
            )
            rule = allocation.rules[online_fdr.PROMOTION]
            for ignored in range(horizon + 1):
                level = rule.level(allocation.states[online_fdr.PROMOTION])
                value = float(
                    Projects.stop(
                        Projects.paths(generator, 1, 0.5 + SIGNAL), [level]
                    )[0]
                )
                verdict = allocation.decide(
                    online_fdr.PROMOTION, online_fdr.Evidence(e=value)
                )
                promoted += verdict.status == "rejected"
                refused += verdict.status == "exhausted"
        power = promoted / (projects * horizon)
        logger.info(
            "power: true-promotion rate %.4f at alpha %s, horizon %d "
            "(signal %.2f, %d observations)",
            power,
            alpha,
            horizon,
            SIGNAL,
            LENGTH,
        )
        # The decision past the declared horizon is always refused.
        assert refused == projects
        assert power > 0.0
