"""Golden estimates of the longitudinal and sequential panel estimators."""

import dataclasses

import numpy
import pandas

from scmle.evaluation import sequential
from scmle.evaluation.longitudinal import declaration
from scmle.evaluation.longitudinal import estimator
from scmle.evaluation.longitudinal import panel
from scmle.evaluation.longitudinal import report
from scmle.evaluation.longitudinal import weighting
import scmle.evaluation.sequential.estimator
import scmle.evaluation.sequential.panel
import scmle.evaluation.sequential.report
import scmle.evaluation.sequential.weighting

LONGITUDINAL = (
    "consistency",
    "positivity",
    "conditional_exchangeability",
    "no_unmeasured_time_varying_confounding",
    "no_time_varying_covariates",
)
SEQUENTIAL = (
    "consistency",
    "positivity",
    "sequential_exchangeability",
    "no_unmeasured_time_varying_confounding",
    "time_varying_covariates_are_pre_treatment",
    "complete_follow_up",
)


class Panels:
    """Deterministic long-format panels and their declarations."""

    @staticmethod
    def longitudinal(subjects=50, periods=3, seed=17):
        rng = numpy.random.default_rng(seed)
        rows = []
        for subject in range(subjects):
            score = float(rng.normal())
            for time in range(periods):
                chance = 1.0 / (
                    1.0 + numpy.exp(-(-0.15 + 0.6 * score + 0.15 * time))
                )
                treatment = int(rng.random() < chance)
                rows.append(
                    {
                        "subject_id": subject,
                        "time": time,
                        "treatment": treatment,
                        "outcome": 1.0
                        + 1.5 * treatment
                        + 0.4 * score
                        + 0.2 * time
                        + rng.normal(scale=0.5),
                        "baseline_score": score,
                    }
                )
        return pandas.DataFrame(rows)

    @staticmethod
    def sequential(subjects=150, periods=3, seed=31):
        rng = numpy.random.default_rng(seed)
        rows = []
        for subject in range(subjects):
            score = float(rng.normal(scale=0.8))
            previous = 0
            for time in range(periods):
                state = float(
                    0.35 * score + 0.45 * previous + rng.normal(scale=0.35)
                )
                logit = -0.1 + 0.35 * score + 0.3 * state + 0.25 * previous
                treatment = int(rng.random() < 1.0 / (1.0 + numpy.exp(-logit)))
                rows.append(
                    {
                        "subject_id": subject,
                        "time": time,
                        "treatment": treatment,
                        "outcome": 1.0
                        + 1.4 * treatment
                        + 0.3 * state
                        + 0.2 * score
                        + 0.25 * time
                        + rng.normal(scale=0.45),
                        "baseline_score": score,
                        "state": state,
                    }
                )
                previous = treatment
        return pandas.DataFrame(rows)

    @staticmethod
    def wide():
        return declaration.Estimand(
            name="period_specific_treatment_effect",
            subject="subject_id",
            time="time",
            treatment="treatment",
            outcome="outcome",
            covariates=("baseline_score",),
            population="eligible subjects observed at each declared period",
            assumptions=LONGITUDINAL,
        )

    @staticmethod
    def chain():
        return sequential.Estimand(
            name="sustained_treatment_effect",
            subject="subject_id",
            time="time",
            treatment="treatment",
            outcome="outcome",
            baseline_covariates=("baseline_score",),
            time_varying_covariates=("state",),
            population="subjects with complete follow-up",
            assumptions=SEQUENTIAL,
        )

    @staticmethod
    def policy(**changes):
        values = {
            "seed": 17,
            "minimum_subjects": 100,
            "minimum_arm_rows": 2,
            "minimum_effective_sample_size": 2.0,
            "weight": 12.0,
        }
        values.update(changes)
        return sequential.Config(**values)


class TestLongitudinal:
    def test_fit(self, golden, tmp_path):
        frame = Panels.longitudinal()
        estimand = Panels.wide()
        result = estimator.Estimator(estimand, declaration.Config(seed=23)).fit(
            frame
        )
        holes = frame.copy()
        holes.loc[[3, 40], "baseline_score"] = numpy.nan
        dropped = estimator.Estimator(
            estimand, declaration.Config(missingness="complete_case")
        ).fit(holes)
        path = tmp_path / "longitudinal.json"
        written = result.write(path)
        golden.check(
            "longitudinal",
            {
                "result": result,
                "dropped": dropped,
                "rejected": golden.attempt(
                    estimator.Estimator(estimand).fit, holes
                ),
                "duplicate": golden.attempt(
                    estimator.Estimator(estimand).fit,
                    pandas.concat([frame, frame.head(1)]),
                ),
                "digest": "hash:" + result.digest(),
                "written": written == result.digest(),
                "read": report.Estimation.read(path) == result,
                "fromdict": report.Estimation.decode(result.encode()).encode()
                == result.encode(),
                "estimand": estimand.encode(),
                "policy": declaration.Config().encode(),
                "noassumptions": golden.attempt(
                    dataclasses.replace, estimand, assumptions=("consistency",)
                ),
            },
        )

    def test_helpers(self, golden):
        frame = Panels.longitudinal(subjects=12)
        estimand = Panels.wide()
        policy = declaration.Config()
        prepared, dropped = panel.Panel(frame=frame, estimand=estimand).prepare(
            policy
        )
        weights = numpy.array([1.0, 2.0, 0.5, 4.0])
        golden.check(
            "longitudinalhelpers",
            {
                "prepared": prepared,
                "dropped": dropped,
                "monotone": [
                    golden.attempt(
                        panel.Panel.monotone,
                        pandas.Series([1, 2, 3]),
                    ),
                    golden.attempt(
                        panel.Panel.monotone,
                        pandas.Series([1, 3, 2]),
                    ),
                ],
                "kish": weighting.Weighting.kish(weights),
                "periodize": [
                    panel.Panel.label(v) for v in (1, 2.5, "a", numpy.int64(4))
                ],
                "imprint": "hash:"
                + panel.Panel(frame=frame, estimand=estimand).imprint(),
            },
        )


class TestSequential:
    def test_fit(self, golden, tmp_path):
        frame = Panels.sequential()
        estimand = Panels.chain()
        result = sequential.Estimator(estimand, Panels.policy()).fit(frame)
        shuffled = sequential.Estimator(estimand, Panels.policy()).fit(
            frame.sample(frac=1.0, random_state=3)
        )
        crump = sequential.Estimator(
            estimand, Panels.policy(trimming="crump")
        ).fit(frame)
        holes = frame.copy()
        holes.loc[[5, 100], "state"] = numpy.nan
        dropped = sequential.Estimator(
            estimand, Panels.policy(missingness="complete_case")
        ).fit(holes)
        path = tmp_path / "sequential.json"
        written = result.write(path)
        golden.check(
            "sequential",
            {
                "result": result,
                "shuffled": shuffled.encode() == result.encode(),
                "crump": crump,
                "dropped": dropped,
                "small": golden.attempt(
                    sequential.Estimator(estimand, Panels.policy()).fit,
                    frame[frame.subject_id < 20],
                ),
                "digest": "hash:" + result.digest(),
                "written": written == result.digest(),
                "read": sequential.Estimation.read(path) == result,
                "estimand": estimand.encode(),
                "policy": Panels.policy().encode(),
                "badpolicy": golden.attempt(Panels.policy, trimming="nope"),
            },
        )

    def test_helpers(self, golden):
        frame = Panels.sequential(subjects=8)
        estimand = Panels.chain()
        weights = numpy.array([1.0, 2.0, 0.5, 4.0])
        propensity = numpy.array([0.01, 0.2, 0.5, 0.95, 0.99])
        golden.check(
            "sequentialhelpers",
            {
                "order": scmle.evaluation.sequential.panel.Panel(
                    frame=frame.iloc[::-1], estimand=estimand
                ).order(),
                "nonrepeating": [
                    scmle.evaluation.sequential.panel.Panel.nonrepeating(
                        [1, 2, 3]
                    ),
                    scmle.evaluation.sequential.panel.Panel.nonrepeating(
                        [1, 2, 1]
                    ),
                ],
                "kish": scmle.evaluation.sequential.weighting.Weights(
                    values=weights
                ).kish(),
                "trim": scmle.evaluation.sequential.estimator.Crump.threshold(
                    propensity
                ),
                "predict": scmle.evaluation.sequential.weighting.Logit(
                    covariates=numpy.empty((0, 1)),
                    coefficients=numpy.array([0.2, 1.5]),
                    probability=numpy.empty(0),
                ).predict(numpy.array([[0.5], [-1.0]])),
                "periodize": [
                    scmle.evaluation.sequential.report.Diagnostics.label(v)
                    for v in (1, "b")
                ],
                "imprint": "hash:"
                + scmle.evaluation.sequential.panel.Panel(
                    frame=frame, estimand=estimand
                ).imprint(),
                "situate": golden.attempt(
                    scmle.evaluation.sequential.panel.Panel(
                        frame=frame, estimand=estimand
                    ).situate
                ),
            },
        )
