"""Golden outputs of `scmle.evaluation.calibration` (structured tasks)."""

import numpy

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
                "calibrated": labels.Labels(
                    truth=truth, probabilities=probabilities
                ).ordinal(),
                "shuffled": labels.Labels(
                    truth=truth[::-1], probabilities=probabilities
                ).ordinal(),
                "small": labels.Labels(
                    truth=truth[:8], probabilities=probabilities[:8]
                ).ordinal(),
                "bad": golden.attempt(
                    labels.Labels(
                        truth=truth[:5], probabilities=probabilities[:4]
                    ).ordinal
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
                "named": labels.Labels(
                    truth=truth, probabilities=probabilities
                ).multilabel(names=("p", "q", "r")),
                "skewed": labels.Labels(
                    truth=truth, probabilities=probabilities**2
                ).multilabel(),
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
        sample = hazard.Hazard.observe(duration, event)
        times = sample.quartiles()
        curve = numpy.exp(-numpy.outer(rate, times))
        golden.check(
            "calibrationhazard",
            {
                "quartiles": times,
                "meier": hazard.Hazard(duration=duration, event=event).meier(
                    float(times[1])
                ),
                "horizon": hazard.Hazard(
                    duration=duration, event=event.astype(bool)
                ).horizon(curve[:, 1], float(times[1])),
                "survival": sample.claim(curve),
                "explicit": sample.claim(curve[:, :2], times=times[:2]),
                "flat": sample.claim(numpy.full_like(curve, 0.5)),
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
                "ranking": relevance.Relevance.observe(
                    grades, scores, queries
                ).claim(draws=200),
                "cutoff": relevance.Relevance.observe(
                    grades, scores, queries
                ).claim(cutoff=2.0, draws=200, seed=3),
                "chance": relevance.Relevance.chance(grades[:8]),
                "gain": relevance.Relevance(
                    grades=grades.astype(float), points=scores, labels=queries
                ).gain(draws=100),
                "crossfit": relevance.Relevance(
                    grades=relevant, points=scores, labels=queries
                ).crossfit(1.0, "relevant"),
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
        trial = treatment.Uplift(outcome=outcome, arm=arm, score=score)
        golden.check(
            "calibrationtreatment",
            {
                "uplift": treatment.Uplift.observe(outcome, arm, score).claim(
                    draws=100
                ),
                "area": trial.area(),
                "spread": treatment.Uplift.spread(
                    numpy.array([0.1, 0.4, 0.2, 0.3])
                ),
                "effects": trial.effects(),
                "bootstrap": trial.bootstrap(20, 1),
                "onearm": golden.attempt(
                    treatment.Uplift.observe,
                    outcome,
                    numpy.ones(rows, dtype=int),
                    score,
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
                "bernoulli": verdict.Check.bernoulli("p", probability, outcome),
                "biased": verdict.Check.bernoulli(
                    "p", probability * 0.5, outcome, groups=5
                ),
                "deviation": group.deviation(),
                "partition": verdict.Check.partition(
                    numpy.argsort(probability), (numpy.ones(200),), 30
                ),
                "vector": verdict.Values(raw=[1, 2, 3], name="v").vector(
                    rows=3
                ),
                "wrongrows": golden.attempt(
                    verdict.Values(raw=[1, 2, 3], name="v").vector, rows=4
                ),
                "probable": verdict.Values(
                    raw=numpy.array([0.0, 0.5, 1.0]), name="p"
                ).probabilities(),
                "improbable": golden.attempt(
                    verdict.Values(
                        raw=numpy.array([0.5, 1.5]), name="p"
                    ).probabilities
                ),
                "check": verdict.Check(subject="subject", groups=(group,)),
                "empty": verdict.Check(subject="none", groups=()),
                "statements": {
                    task.value: text
                    for task, text in verdict.STATEMENTS.items()
                },
            },
        )
