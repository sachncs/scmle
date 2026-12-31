"""Snapshots of selective prediction on fixed inputs (mutation pins).

See `tests/unit/golden.py` and `tests/unit/MUTANTS_loop.md`. Regenerate with
SCMLE_WRITE_GOLDEN=1 only after a reviewed change of behaviour.
"""

from pathlib import Path

import numpy
import pytest

from benchmarks.qualification import streams
from scmle.governance import escalation
from tests.unit import golden

FIXTURE = Path(__file__).parents[1] / "fixtures" / "escalation_golden.json"


class EscalationGolden:
    """Fixtures and helpers the escalation golden tests share."""

    @staticmethod
    def case_threshold():
        data = streams.draw_calibration(1500, 0.05, seed=3)
        weights = numpy.linspace(0.5, 2.0, 1500)
        small = streams.draw_calibration(40, 0.05, seed=4)
        return {
            "plain": escalation.Threshold.select(
                data["score"], data["loss"], 0.05, 0.1
            ),
            "weighted": escalation.Threshold.select(
                data["score"], data["loss"], 0.05, 0.1, weights
            ),
            "grid": escalation.Threshold.select(
                data["score"],
                data["loss"],
                0.1,
                0.05,
                grid=[0.9, 0.7, 0.5, 0.3],
                minimum=5,
            ),
            "small": escalation.Threshold.select(
                small["score"], small["loss"], 0.05, 0.1
            ),
            "p": [escalation.Step.binomial(e, 50, 0.1) for e in (0, 3, 10)],
            "curve": escalation.Curve.sweep(
                data["score"], data["loss"], points=11
            ),
            "curve_w": escalation.Curve.sweep(
                data["score"], data["loss"], weights, 11
            ),
        }

    @staticmethod
    def case_scores_and_routes():
        rng = numpy.random.default_rng(1)
        score = rng.random(40)
        return {
            "score": escalation.Routing.ambiguity(
                [1, 2, 3, 0, 4, 1], [False, False, True, False, False, True]
            ),
            "route": [
                escalation.Routing.route(score, 0.5, 0.2),
                escalation.Routing.route(score, 0.5, 0.9),
                escalation.Routing.route(score, 0.5, 0.2, True),
                escalation.Routing.route(score, 0.5, 0.5, False, score < 0.8),
            ],
            "chow": [
                escalation.Comparison.adjudicate(
                    1 - score * 0.5, score, 0.5, review, 10.0, tol
                )
                for review, tol in ((1.0, 0.1), (4.0, 0.5))
            ],
        }


CASES = {
    "threshold": EscalationGolden.case_threshold,
    "scores_and_routes": EscalationGolden.case_scores_and_routes,
}


class TestEscalationGolden:
    """The escalation golden tests."""

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_selective_prediction_reproduces_its_recorded_outputs(self, name):
        expected, actual = golden.Golden.check(FIXTURE, name, CASES[name])
        assert actual == expected
