"""Off-policy evaluation: unbiasedness, gates and policy fitting."""

import numpy
import pytest

from scmle.decision import ope


class TestDecisionOpe:
    """The decision ope tests."""

    @staticmethod
    def bandit(n, seed, eps=0.5, shift=0.0):
        """Two actions; true value of the target is known analytically."""
        rng = numpy.random.default_rng(seed)
        x = rng.normal(size=(n, 1))
        mu1 = numpy.clip(
            0.5 + eps * numpy.tanh(x[:, 0]) * 0.5 + shift, 0.05, 0.95
        )
        behaviour = numpy.column_stack([1 - mu1, mu1])
        action = (rng.random(n) < mu1).astype(int)
        mean = numpy.column_stack(
            [0.3 + 0 * x[:, 0], 0.3 + 0.2 * (x[:, 0] > 0)]
        )
        reward = (rng.random(n) < mean[numpy.arange(n), action]).astype(float)
        treat = (x[:, 0] > 0).astype(float)
        target = numpy.column_stack([1 - treat, treat])
        truth = float(numpy.mean((target * mean).sum(axis=1)))
        return x, action, reward, behaviour, target, mean, truth

    @staticmethod
    def build(n, seed, **kwargs):
        parts = TestDecisionOpe.bandit(n, seed, **kwargs)
        ignored, action, reward, behaviour, target, mean, truth = parts
        log = ope.Bandits(
            actions=action,
            rewards=reward,
            behaviour=behaviour,
            target=target,
            booster=mean,
        )
        return log, truth

    def test_all_three_estimators_are_close_to_the_known_value(self):
        log, truth = self.build(60000, 0)
        for name in ope.ESTIMATORS:
            result = log.evaluate(name)
            assert result.status == ope.ISSUED and result.tier == "confirmed"
            assert result.value == pytest.approx(truth, abs=0.01)
            low, high = result.interval
            assert low < truth < high

    def test_the_doubly_robust_value_is_exact_with_a_perfect_outcome_model(
        self,
    ):
        log, truth = self.build(2000, 1)
        perfect = log.evaluate("dr")
        assert perfect.value == pytest.approx(truth, abs=0.03)
        wrong = ope.Bandits(
            actions=log.actions,
            rewards=log.rewards,
            behaviour=log.behaviour,
            target=log.target,
            booster=numpy.zeros((2000, 2)),
        )
        # a wrong q falls back on the importance weights and stays unbiased
        assert wrong.evaluate("dr").value == pytest.approx(
            wrong.evaluate("ipw").value
        )

    def test_a_support_violation_is_refused_with_the_reason(self):
        # Enforces website/src/pages/docs/causal-decision.astro:23.
        # Enforces website/src/pages/docs/causal-decision.astro:40.
        log, ignored = self.build(3000, 2)
        behaviour = log.behaviour.copy()
        behaviour[:, 1] = 0.0
        behaviour[:, 0] = 1.0
        bad = ope.Bandits(
            actions=numpy.zeros(3000, dtype=int),
            rewards=log.rewards,
            behaviour=behaviour,
            target=log.target,
            booster=log.booster,
        )
        result = bad.evaluate("dr")
        assert result.status == ope.REFUSED and result.value is None
        assert any("support" in r for r in result.reasons)

    def test_a_low_effective_sample_size_is_refused_and_clipping_is_labelled(
        self,
    ):
        # Enforces website/src/pages/docs/causal-decision.astro:23.
        log, ignored = self.build(4000, 3, eps=1.9, shift=-0.45)
        strict = log.evaluate("ipw", ess=0.95)
        assert strict.status == ope.REFUSED
        assert any("effective sample size" in r for r in strict.reasons)
        clipped = log.evaluate("ipw", clip=3.0, ess=0.01)
        assert clipped.clipped and clipped.truncation > 0
        assert any("clipped" in r for r in clipped.reasons)

    def test_observational_logs_are_not_confirmed(self):
        # Enforces website/src/pages/docs/causal-decision.astro:23.
        log, ignored = self.build(2000, 4)
        observational = ope.Bandits(
            actions=log.actions,
            rewards=log.rewards,
            behaviour=log.behaviour,
            target=log.target,
            booster=log.booster,
            randomized=False,
        )
        assert observational.evaluate().tier == "unverified"
        assert observational.evaluate(eligible=True).tier == "attested"

    def test_a_difference_uses_the_paired_influence_function(self):
        log = self.build(60000, 5)[0]
        never = numpy.column_stack([numpy.ones(60000), numpy.zeros(60000)])
        diff = log.contrast(never, "dr")
        single = log.evaluate("dr")
        base = ope.Bandits(
            actions=log.actions,
            rewards=log.rewards,
            behaviour=log.behaviour,
            target=never,
            booster=log.booster,
        ).evaluate("dr")
        assert diff.value == pytest.approx(single.value - base.value, abs=1e-9)
        assert diff.value == pytest.approx(0.1, abs=0.02)
        assert diff.interval[0] > 0

    def test_clustered_intervals_are_wider_when_clusters_share_noise(self):
        log, ignored = self.build(3000, 6)
        labels = numpy.repeat(numpy.arange(30), 100)
        shared = log.rewards + numpy.repeat(
            numpy.random.default_rng(0).normal(0, 0.3, 30), 100
        )
        base = ope.Bandits(
            actions=log.actions,
            rewards=shared,
            behaviour=log.behaviour,
            target=log.target,
            booster=log.booster,
        )
        grouped = ope.Bandits(
            actions=log.actions,
            rewards=shared,
            behaviour=log.behaviour,
            target=log.target,
            booster=log.booster,
            clusters=labels,
        )
        a = base.evaluate().interval
        b = grouped.evaluate().interval
        assert b[1] - b[0] > a[1] - a[0]

    def test_outcome_model_and_threshold_policy_fitting(self):
        x, action, reward, behaviour, ignored, ignored, ignored = self.bandit(
            8000, 7
        )
        predict = ope.Ridge.fit(x, action, reward, 2).predict
        q = predict(x)
        assert q.shape == (8000, 2)
        log = ope.Bandits(
            actions=action,
            rewards=reward,
            behaviour=behaviour,
            target=behaviour,
            booster=q,
        )
        tau = x[:, 0]
        policy = ope.Cutoff.tune(log, tau, penalty=0.03)
        assert abs(policy.cut) < 0.6
        probs = policy.probabilities(tau)
        assert probs.shape == (8000, 2) and numpy.allclose(probs.sum(axis=1), 1)
        costly = ope.Cutoff.tune(log, tau, penalty=5.0)
        assert costly.probabilities(tau)[:, 1].sum() == 0
        with pytest.raises(ValueError):
            ope.Ridge.fit(x, numpy.zeros(8000, dtype=int), reward, 2)

    @pytest.mark.parametrize(
        "build_log",
        [
            lambda: ope.Bandits(
                actions=numpy.array([0, 2]),
                rewards=numpy.zeros(2),
                behaviour=numpy.full((2, 2), 0.5),
                target=numpy.full((2, 2), 0.5),
            ),
            lambda: ope.Bandits(
                actions=numpy.array([0, 1]),
                rewards=numpy.zeros(2),
                behaviour=numpy.full((2, 2), 0.7),
                target=numpy.full((2, 2), 0.5),
            ),
            lambda: ope.Bandits(
                actions=numpy.array([0, 1]),
                rewards=numpy.zeros(3),
                behaviour=numpy.full((2, 2), 0.5),
                target=numpy.full((2, 2), 0.5),
            ),
        ],
    )
    def test_bad_logs_are_refused(self, build_log):
        with pytest.raises(ValueError):
            build_log()

    def test_estimator_and_level_are_validated(self):
        log, ignored = self.build(500, 8)
        with pytest.raises(ValueError):
            log.evaluate("magic")
        with pytest.raises(ValueError):
            log.evaluate("dr", level=1.0)
        bare = ope.Bandits(
            actions=log.actions,
            rewards=log.rewards,
            behaviour=log.behaviour,
            target=log.target,
        )
        with pytest.raises(ValueError, match="outcome model"):
            bare.evaluate("dr")
