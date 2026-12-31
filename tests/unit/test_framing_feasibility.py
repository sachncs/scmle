import numpy
import pytest

from benchmarks.qualification import framing_certify
from scmle.assurance.framing import costs
from scmle.assurance.framing import feasibility


class TestFramingFeasibility:
    """The framing feasibility tests."""

    def test_intraclass_recovers_known_rho(self):
        rng = numpy.random.default_rng(6)
        g, m, rho = 400, 10, 0.3
        effects = rng.normal(0, rho**0.5, g)
        d = numpy.repeat(effects, m) + rng.normal(0, (1 - rho) ** 0.5, g * m)
        got, size = feasibility.Verdict.intraclass(
            d, numpy.repeat(numpy.arange(g), m)
        )
        assert got == pytest.approx(rho, abs=0.05)
        assert size == m

    def test_verdict_away_from_boundary_matches_the_oracle(self):
        runs = 60
        for ratio in framing_certify.FEASIBILITY_RATIOS:
            agree = sum(
                result[0] == result[1]
                for result in (
                    framing_certify.feasibility_run(
                        framing_certify.DEV_SEED_BASE + s, ratio
                    )
                    for s in range(runs)
                )
            )
            assert agree / runs >= 0.9

    def test_near_the_boundary_the_report_says_inconclusive(self):
        verdicts = [
            framing_certify.feasibility_run(
                framing_certify.DEV_SEED_BASE + s, 1.0
            )[0]
            for s in range(40)
        ]
        assert feasibility.INCONCLUSIVE in verdicts
        y, a, b, group = framing_certify.world(
            framing_certify.DEV_SEED_BASE, 60, 0.85, 0.12
        )
        d = costs.Outcomes(y).advantage(a, b, 0.1)
        report = feasibility.Verdict.assess(
            d,
            group,
            delta_min=0.04,
            n_confirmation=10**6,
            alpha=0.05,
            k_max=1,
            power=0.8,
        )
        assert report.verdict == "feasible"
        assert report.interval[0] < report.deviation < report.interval[1]
        assert report.encode()["interval"][0] == report.interval[0]

    def test_invalid_inputs_are_rejected(self):
        with pytest.raises(ValueError):
            feasibility.Verdict.assess(
                [1.0, 1.0, 1.0],
                [0, 1, 2],
                delta_min=0.1,
                n_confirmation=100,
                alpha=0.05,
                k_max=1,
                power=0.8,
            )
        with pytest.raises(ValueError):
            feasibility.Verdict.assess(
                [1.0, 2.0, 4.0],
                [0, 1, 2],
                delta_min=0.0,
                n_confirmation=100,
                alpha=0.05,
                k_max=1,
                power=0.8,
            )
