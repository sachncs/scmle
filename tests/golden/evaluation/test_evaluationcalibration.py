"""Golden outputs of `scmle.evaluation.calibration` (structured tasks)."""

import numpy

from scmle.evaluation import calibration
from scmle.evaluation.calibration import hazard
from scmle.evaluation.calibration import labels
from scmle.evaluation.calibration import relevance
from scmle.evaluation.calibration import treatment
from scmle.evaluation.calibration import verdict


class Softmax:
    """Turns logits into probabilities."""

    @staticmethod
    def of(logits):
        shifted = numpy.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)


class TestLabels:
    def test_ordinal(self, golden):
        rng = numpy.random.default_rng(40)
        probabilities = Softmax.of(rng.normal(size=(300, 4)))
        truth = numpy.array([rng.choice(4, p=row) for row in probabilities])
        golden.check(
            "calibrationordinal",
            {
                "calibrated": labels.ordinal(truth, probabilities),
                "shuffled": labels.ordinal(truth[::-1], probabilities),
                "small": labels.ordinal(truth[:8], probabilities[:8]),
                "bad": golden.attempt(
                    labels.ordinal, truth[:5], probabilities[:4]
                ),
            },
        )

    def test_multilabel(self, golden):
        rng = numpy.random.default_rng(41)
        probabilities = rng.random((300, 3))
        truth = (rng.random((300, 3)) < probabilities).astype(int)
        golden.check(
            "calibrationmultilabel",
            {
                "named": labels.multilabel(
                    truth, probabilities, names=("p", "q", "r")
                ),
                "skewed": labels.multilabel(truth, probabilities**2),
            },
        )


class TestHazard:
    def test_survival(self, golden):
        rng = numpy.random.default_rng(42)
        rows = 300
        rate = numpy.exp(rng.normal(scale=0.5, size=rows)) / 5.0
        latent = rng.exponential(1.0 / rate)
        censor = rng.exponential(8.0, size=rows)
        duration = numpy.minimum(latent, censor)
        event = (latent <= censor).astype(int)
        times = hazard.quartiles(duration, event)
        curve = numpy.exp(-numpy.outer(rate, times))
        golden.check(
            "calibrationhazard",
            {
                "quartiles": times,
                "meier": hazard.meier(duration, event, float(times[1])),
                "horizon": hazard.horizon(
                    duration, event.astype(bool), curve[:, 1], float(times[1])
                ),
                "survival": hazard.survival(duration, event, curve),
                "explicit": hazard.survival(
                    duration, event, curve[:, :2], times=times[:2]
                ),
                "flat": hazard.survival(
                    duration, event, numpy.full_like(curve, 0.5)
                ),
            },
        )


class TestRelevance:
    def test_ranking(self, golden):
        rng = numpy.random.default_rng(43)
        queries = numpy.repeat(numpy.arange(30), 8)
        grades = rng.integers(0, 4, size=queries.size)
        scores = grades + rng.normal(scale=1.5, size=queries.size)
        relevant = (grades >= 1).astype(int)
        platt = relevance.Platt().fit(scores, relevant)
        golden.check(
            "calibrationrelevance",
            {
                "ranking": relevance.ranking(
                    grades, scores, queries, draws=200
                ),
                "cutoff": relevance.ranking(
                    grades, scores, queries, cutoff=2.0, draws=200, seed=3
                ),
                "chance": relevance.chance(grades[:8]),
                "gain": relevance.gain(
                    grades.astype(float), scores, queries, draws=100
                ),
                "crossfit": relevance.crossfit(
                    relevant, scores, queries, "relevant"
                ),
                "platt": platt.predict(numpy.array([-1.0, 0.0, 1.5, 4.0])),
            },
        )


class TestTreatment:
    def test_uplift(self, golden):
        rng = numpy.random.default_rng(44)
        rows = 400
        arm = rng.integers(0, 2, size=rows)
        score = rng.uniform(-0.1, 0.3, size=rows)
        outcome = (rng.random(rows) < 0.3 + arm * score).astype(int)
        golden.check(
            "calibrationtreatment",
            {
                "uplift": treatment.uplift(outcome, arm, score, draws=100),
                "area": treatment.area(outcome, arm, score),
                "spread": treatment.spread(numpy.array([0.1, 0.4, 0.2, 0.3])),
                "effects": treatment.effects(outcome, arm, score),
                "bootstrap": treatment.bootstrap(outcome, arm, score, 20, 1),
                "onearm": golden.attempt(
                    treatment.uplift,
                    outcome,
                    numpy.ones(rows, dtype=int),
                    score,
                    draws=50,
                ),
            },
        )


class TestVerdict:
    def test_functions(self, golden):
        rng = numpy.random.default_rng(45)
        probability = rng.random(200)
        outcome = (rng.random(200) < probability).astype(int)
        group = verdict.Group(
            count=20, predicted=0.4, observed=0.5, variance=0.012
        )
        golden.check(
            "calibrationverdict",
            {
                "bernoulli": verdict.bernoulli("p", probability, outcome),
                "biased": verdict.bernoulli(
                    "p", probability * 0.5, outcome, groups=5
                ),
                "deviation": verdict.deviation(group),
                "partition": verdict.partition(
                    numpy.argsort(probability), lambda rows: len(rows) >= 30
                ),
                "vector": verdict.vector([1, 2, 3], "v", rows=3),
                "wrongrows": golden.attempt(
                    verdict.vector, [1, 2, 3], "v", rows=4
                ),
                "probable": verdict.probable(numpy.array([0.0, 0.5, 1.0]), "p"),
                "improbable": golden.attempt(
                    verdict.probable, numpy.array([0.5, 1.5]), "p"
                ),
                "check": verdict.Check("subject", (group,)),
                "empty": verdict.Check("none", ()),
                "statements": {
                    task.value: text
                    for task, text in calibration.STATEMENTS.items()
                },
            },
        )
