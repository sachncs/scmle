"""Snapshots of conformal, coverage, scores, IPCW and MinT (mutation pins).

See `tests/unit/golden.py` and `tests/unit/MUTANTS_evaluation.md`.
Regenerate with SCMLE_WRITE_GOLDEN=1 only after a reviewed change.
"""

from pathlib import Path

import numpy
import pytest

from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import ipcw
from scmle.evaluation import proper_scores
from scmle.evaluation import reconcile
from tests.unit import golden

FIXTURE = Path(__file__).parents[1] / "fixtures" / "evaluation_golden.json"


class EvaluationGolden:
    """Fixtures and helpers the evaluation golden tests share."""

    @staticmethod
    def case_conformal():
        rng = numpy.random.default_rng(0)
        predicted = rng.normal(size=300)
        observed = predicted + rng.normal(size=300)
        regression = conformal.Regression.calibrate(observed, predicted)
        classes = ["a", "b", "c"]
        labels = rng.choice(classes, 300)
        logits = rng.normal(size=(300, 3))
        probabilities = numpy.exp(logits) / numpy.exp(logits).sum(
            axis=1, keepdims=True
        )
        classification = conformal.Classification.classify(
            labels, probabilities, classes
        )
        new = numpy.linspace(-1, 1, 5)
        return {
            "finite": [
                conformal.Calibrator.cutoff(observed, c)
                for c in (0.5, 0.9, 0.999)
            ],
            "weighted": conformal.Weighted(
                scores=numpy.arange(1.0, 9.0),
                weights=numpy.array([1, 2, 1, 2, 1, 2, 1, 2.0]),
                coverage=0.7,
            ).quantile(ratio=1.5),
            "margins": conformal.Weighted(
                scores=numpy.arange(1.0, 9.0),
                weights=numpy.array([1, 2, 1, 2, 1, 2, 1, 2.0]),
                coverage=0.7,
            ).quantiles(ratios=numpy.array([0.5, 1.5, 3.0])),
            "cv_plus": conformal.Plus(
                folds=numpy.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
                residuals=numpy.arange(1.0, 11.0),
            ).bounds(
                predictions=numpy.arange(12.0).reshape(3, 4), coverage=0.8
            ),
            "one": conformal.Calibrator.representatives(
                ["a", "b", "a", "c", "b"], numpy.random.default_rng(1)
            ),
            "margin": [regression.margin(c) for c in (0.5, 0.9)],
            "interval": regression.interval(new, 0.8),
            "weighted_interval": regression.reweight(
                new, numpy.ones(300), numpy.array([1, 2, 1, 2, 1.0]), 0.8
            ),
            "class_margins": classification.margins(0.8),
            "thin": classification.scarce(0.99),
            "sets": classification.sets(probabilities[:30], 0.8),
            "sets_mondrian": classification.sets(
                probabilities[:30], 0.8, "class"
            ),
            "record": regression.encode() | {"scores": []},
        }

    @staticmethod
    def case_coverage():
        rng = numpy.random.default_rng(2)
        covered = rng.random(400) < 0.85
        widths = rng.random(400) + 1
        labels = rng.choice(["a", "b", "c"], 400)
        return {
            "cp": [
                coverage.Binomial(covered=c, rows=100).interval(level=0.9)
                for c in (0, 57, 100)
            ],
            "holm": coverage.Holm(pvalues=[0.001, 0.02, 0.04, 0.5]).rejected(
                alpha=0.05
            ),
            "under": [
                coverage.Binomial(covered=c, rows=100).deficit(nominal=0.9)
                for c in (70, 85, 95)
            ],
            "summary": coverage.Coverage(
                covered=covered, nominal=0.9
            ).summarise(widths=widths),
            "slices": coverage.Coverage(covered=covered, nominal=0.9).stratify(
                labels=labels
            ),
            "classes": coverage.Coverage(
                covered=covered, nominal=0.9
            ).classwise(classes=labels),
            "tier": [
                coverage.Coverage.grade(
                    summary=coverage.Coverage(
                        covered=covered, nominal=0.85
                    ).summarise(widths=widths),
                    attested=flag,
                    clean=clean,
                )
                for flag in (False, True)
                for clean in (False, True)
            ],
            "report": coverage.Coverage(covered=covered, nominal=0.9).report(
                widths=widths, labels=list(labels), classes=list(labels)
            ),
        }

    @staticmethod
    def case_scores():
        rng = numpy.random.default_rng(3)
        truth = rng.normal(size=50)
        median = truth + rng.normal(scale=0.5, size=50)
        low = median - 1
        high = median + 1
        history = numpy.cumsum(rng.normal(size=60))
        levels = [0.1, 0.5, 0.9]
        observed = proper_scores.Observed(truth=truth)
        return {
            "pinball": [observed.pinball(median, q) for q in levels],
            "interval": observed.winkler(low, high, 0.2),
            "wis": observed.interval(
                median, {0.2: (low, high), 0.5: (low - 1, high + 1)}
            ),
            "crps": observed.crps(
                numpy.column_stack([median - 1, median, median + 1.5]),
                levels,
            ),
            "scale": [proper_scores.Observed.scale(history, s) for s in (1, 4)],
            "mase": [observed.mase(median, history, s) for s in (1, 4)],
        }

    @staticmethod
    def case_ipcw():
        rng = numpy.random.default_rng(4)
        n = 200
        x = rng.normal(size=(n, 2))
        time = rng.exponential(1.0, n) * numpy.exp(-0.3 * x[:, 0])
        censor = rng.exponential(1.5, n)
        event = (time <= censor).astype(float)
        observed = numpy.minimum(time, censor)
        risk = x[:, 0]
        marginal = ipcw.Censoring.reweight(observed, event)
        covariate = ipcw.Censoring.reweight(observed, event, x, floor=0.1)
        return {
            "marginal": marginal.weights[:30],
            "floored": [marginal.floor, marginal.floored],
            "covariate": covariate.weights[:30],
            "flags": [covariate.dependent, marginal.dependent],
            "cindex": [
                w.uno(observed, event, risk, tau)
                for tau in (0.5, 1.5)
                for w in (marginal, covariate)
            ],
        }

    @staticmethod
    def case_reconcile():
        rng = numpy.random.default_rng(5)
        summing = numpy.array(
            [[1, 1, 1], [1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float
        )
        residuals = rng.normal(size=(40, 5)) @ rng.normal(size=(5, 5)) * 0.3
        base = rng.normal(size=(4, 5))
        covariance = reconcile.Hierarchy.shrink(residuals)
        return {
            "bottom_up": reconcile.Hierarchy(summing=summing).aggregate(
                base[:, 2:]
            ),
            "covariance": covariance,
            "mint": reconcile.Hierarchy(summing=summing).mint(base, covariance),
            "mint_eye": reconcile.Hierarchy(summing=summing).mint(
                base, numpy.eye(5)
            ),
            "residual": [
                reconcile.Hierarchy(summing=summing).incoherence(base),
                reconcile.Hierarchy(summing=summing).incoherence(
                    reconcile.Hierarchy(summing=summing).mint(base, covariance)
                ),
            ],
            "short": reconcile.Hierarchy.shrink(residuals[:3]),
        }


CASES = {
    "conformal": EvaluationGolden.case_conformal,
    "coverage": EvaluationGolden.case_coverage,
    "scores": EvaluationGolden.case_scores,
    "ipcw": EvaluationGolden.case_ipcw,
    "reconcile": EvaluationGolden.case_reconcile,
}


class TestEvaluationGolden:
    """The evaluation golden tests."""

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_evaluation_helpers_reproduce_their_recorded_outputs(
        self, name
    ):
        expected, actual = golden.Golden.check(FIXTURE, name, CASES[name])
        assert actual == expected
