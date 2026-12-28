"""Golden behaviour of the leakage suspicion tests."""

import dataclasses

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.leakage import conditional
from scmle.assurance.admissibility.leakage import fitting
from scmle.assurance.admissibility.leakage import missingness
from scmle.assurance.admissibility.leakage import skill
from scmle.assurance.detectors import certificates
from scmle.contracts import qualification

CLS = "classification"
REG = "regression"
FAST = leakage.Config(skill=0.95, ceiling=0.9, permutations=20, bootstrap=50)
CODE = "a" * 64
CORPUS = "b" * 64


class World:
    """A small table with a leak, a legitimate predictor and noise."""

    @staticmethod
    def frame(n=200, seed=0):
        rng = numpy.random.default_rng(seed)
        y = pandas.Series(rng.integers(0, 2, n), name="y")
        good = y + rng.normal(scale=1.0, size=n)
        missing = pandas.Series(rng.normal(size=n)).where(y == 0)
        return pandas.DataFrame(
            {
                "noise": rng.normal(size=n),
                "good": good,
                "leak": y.astype(float),
                "hole": missing,
                "y": y,
            }
        )

    @staticmethod
    def store(digest, passed=True):
        results = [
            qualification.Certificate(
                detector=leakage.DETECTOR_ID,
                defect=defect,
                planted=200,
                detected=200 if passed else 100,
                clean=1000,
                alarms=0,
                seeds=(0, "t", 0),
            )
            for defect in leakage.LEAK_DEFECTS
        ]
        cert = certificates.Certification.certify(
            leakage.DETECTOR_ID,
            digest,
            CORPUS,
            [0],
            results,
            certificates.Standard(recall=0.9, alarms=0.05, confidence=0.95),
        )
        return certificates.Store([cert])


class TestLeakage:
    def test_probe(self, golden):
        frame = World.frame()
        y = frame["y"]
        others = frame[["noise", "good"]]
        golden.check(
            "leakage_probe",
            {
                "probe_leak": leakage.Skill.probe(frame["leak"], y, CLS, FAST),
                "probe_noise": leakage.Skill.probe(
                    frame["noise"], y, CLS, FAST
                ),
                "probe_grouped": leakage.Skill.probe(
                    frame["good"],
                    y,
                    CLS,
                    FAST,
                    groups=pandas.Series(numpy.arange(len(y)) // 4),
                ),
                "probe_blocked": leakage.Skill.probe(
                    frame["good"],
                    y,
                    CLS,
                    FAST,
                    block=10,
                    gate=certificates.Authority.GATING,
                ),
                "probe_regression": leakage.Skill.probe(
                    frame["good"], frame["good"] * 2 + frame["noise"], REG, FAST
                ),
                "condition": leakage.Conditional.condition(
                    frame["leak"], others, y, CLS, FAST
                ),
                "assess_leak": leakage.Assessment.assess(
                    frame["leak"], others, y, CLS, FAST
                ),
                "assess_hole": leakage.Assessment.assess(
                    frame["hole"], frame.iloc[:, :0], y, CLS, FAST
                ),
            },
        )

    def test_scan(self, golden):
        frame = World.frame()
        report = leakage.Assessments.scan(frame, "y", CLS, FAST)
        golden.check(
            "leakage_scan",
            {
                "scan": report,
                "suspects": report.suspects,
                "checks": report.checks,
                "to_dict": report.encode(),
                "assessment_checks": [a.checks for a in report.assessments],
                "only": leakage.Assessments.scan(
                    frame, "y", CLS, FAST, features=["noise"]
                ).suspects,
                "bad": golden.outcome(
                    leakage.Assessments.scan,
                    frame,
                    "y",
                    CLS,
                    FAST,
                    features=["y"],
                ),
            },
        )

    def test_adjudication(self, golden):
        good = World.store(CODE)
        shape = leakage.Config.fingerprint()
        golden.check(
            "leakage_adjudication",
            {
                "empty": leakage.CERTIFIED.adjudicate(certificates.Store()),
                "stale": leakage.CERTIFIED.adjudicate(good),
                "failed": leakage.CERTIFIED.adjudicate(
                    World.store(CODE, passed=False)
                ),
                "regression": leakage.CERTIFIED.adjudicate(good, task=REG),
                "fingerprint_shape": [
                    len(shape),
                    set(shape) <= set("0123456789abcdef"),
                ],
                "constants": {
                    "certified": leakage.CERTIFIED,
                    "defects": leakage.LEAK_DEFECTS,
                    "detector": leakage.DETECTOR_ID,
                },
            },
        )

    def test_parts(self, golden):
        frame = World.frame(n=120, seed=1)
        y = frame["y"]
        rng = numpy.random.default_rng(2)
        classes = leakage.Target.named(CLS)
        fit = fitting.Fitting(target=classes, cfg=FAST, blocks=fitting.Blocks())
        x = fitting.Fitting.design(frame["good"])
        yv = classes.vectorize(y)
        splits = fitting.Blocks().carve(yv, classes, 3, 0)
        pred = classes.predict(x, yv, splits, FAST, 0)
        strata = conditional.Conditional.stratify(
            frame["good"], frame[["noise"]], FAST
        )
        members = [numpy.flatnonzero(strata == s) for s in numpy.unique(strata)]
        table = numpy.array([[10, 20], [30, 5]])
        golden.check(
            "leakage_parts",
            {
                "design": fitting.Fitting.design(
                    pandas.Series(["a", "b", None, "a"])
                ),
                "design_numeric": fitting.Fitting.design(
                    pandas.Series([1.0, None, 3.0])
                ),
                "vectorize": [
                    yv[:10],
                    leakage.Target.named(REG).vectorize(
                        pandas.Series([1.5, 2.5])
                    ),
                    classes.vectorize(pandas.Series(["b", "a", "c"])),
                ],
                "permute": [
                    fitting.Blocks().permute(12, numpy.random.default_rng(0)),
                    fitting.Blocks(groups=numpy.arange(12) // 3).permute(
                        12, numpy.random.default_rng(0)
                    ),
                    fitting.Blocks(block=4).permute(
                        12, numpy.random.default_rng(0)
                    ),
                ],
                "carve": splits,
                "carve_groups": fitting.Blocks(
                    groups=numpy.arange(120) // 6
                ).carve(yv, classes, 3, 0),
                "carve_blocks": fitting.Blocks(block=10).carve(
                    yv, classes, 3, 0
                ),
                "predict": pred,
                "auc": leakage.Categorical.auc(yv, x[:, 0]),
                "auc_bad": golden.outcome(
                    leakage.Categorical.auc,
                    numpy.zeros(4, int),
                    numpy.arange(4.0),
                ),
                "predictiveness": classes.skill(pred, yv),
                "predictiveness_reg": leakage.Target.named(REG).skill(
                    numpy.array([1.0, 2.0, 2.5]),
                    numpy.array([1.0, 2.0, 3.0]),
                ),
                "crossfit": fit.crossfit(x, yv, 0),
                "rescore": [
                    fit.rescore(pred, yv, members, numpy.random.default_rng(1)),
                    fit.rescore(pred, yv, None, numpy.random.default_rng(1)),
                ],
                "hedge": fit.hedge(pred, yv, numpy.random.default_rng(3)),
                "prepare": (
                    str(frame["good"].name),
                    classes.vectorize(y),
                    None,
                    fitting.Fitting.design(frame["good"]),
                ),
                "measure": fit.measure(
                    x,
                    yv,
                    "leakage.skill.good",
                    lambda r: (x, yv[r.permutation(len(yv))]),
                ),
                "significance": [
                    fitting.Fitting.significance(0.9, [0.5, 0.95, 0.7]),
                    fitting.Fitting.significance(0.4, [0.5, 0.6]),
                ],
                "sufficient": [
                    classes.sufficient(yv, FAST),
                    classes.sufficient(yv[:10], FAST),
                ],
                "stratify": strata,
                "scramble": conditional.Conditional.scramble(
                    12, [numpy.arange(6), numpy.arange(6, 12)], rng
                ),
                "associate": missingness.Missingness.associate(table),
                "bucket": [
                    classes.bucket(y.iloc[:8]),
                    leakage.Target.named(REG).bucket(frame["good"].iloc[:12]),
                ],
                "missingness": missingness.Missingness.test(
                    frame["hole"], y, CLS, FAST
                ),
                "missingness_full": missingness.Missingness.test(
                    frame["good"], y, CLS, FAST
                ),
                "decide": {
                    f"{s}_{p}_{g.value}": skill.Skill.decide(s, p, g)
                    for s in (True, False)
                    for p in (True, False)
                    for g in certificates.Authority
                },
                "summarize": skill.Skill.summarize(
                    "leakage.skill.good",
                    FAST,
                    (0.8, [0.5, 0.6], 0.7, 0.9),
                    120,
                    qualification.Decision.WARN,
                    qualification.Subset.EXPLORATION,
                ),
                "config": dataclasses.asdict(FAST),
            },
        )
