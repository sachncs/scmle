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
                "probe_leak": leakage.probe(frame["leak"], y, CLS, FAST),
                "probe_noise": leakage.probe(frame["noise"], y, CLS, FAST),
                "probe_grouped": leakage.probe(
                    frame["good"],
                    y,
                    CLS,
                    FAST,
                    groups=pandas.Series(numpy.arange(len(y)) // 4),
                ),
                "probe_blocked": leakage.probe(
                    frame["good"],
                    y,
                    CLS,
                    FAST,
                    block_size=10,
                    gate=certificates.Authority.GATING,
                ),
                "probe_regression": leakage.probe(
                    frame["good"], frame["good"] * 2 + frame["noise"], REG, FAST
                ),
                "condition": leakage.condition(
                    frame["leak"], others, y, CLS, FAST
                ),
                "assess_leak": leakage.assess(
                    frame["leak"], others, y, CLS, FAST
                ),
                "assess_hole": leakage.assess(
                    frame["hole"], frame.iloc[:, :0], y, CLS, FAST
                ),
            },
        )

    def test_scan(self, golden):
        frame = World.frame()
        report = leakage.scan(frame, "y", CLS, FAST)
        golden.check(
            "leakage_scan",
            {
                "scan": report,
                "suspects": report.suspects,
                "checks": report.checks,
                "to_dict": report.encode(),
                "assessment_checks": [a.checks for a in report.assessments],
                "only": leakage.scan(
                    frame, "y", CLS, FAST, features=["noise"]
                ).suspects,
                "bad": golden.outcome(
                    leakage.scan, frame, "y", CLS, FAST, features=["y"]
                ),
            },
        )

    def test_adjudication(self, golden):
        good = World.store(CODE)
        shape = leakage.fingerprint()
        golden.check(
            "leakage_adjudication",
            {
                "empty": leakage.adjudication(
                    certificates.Store(), leakage.CERTIFIED
                ),
                "stale": leakage.adjudication(good, leakage.CERTIFIED),
                "failed": leakage.adjudication(
                    World.store(CODE, passed=False), leakage.CERTIFIED
                ),
                "regression": leakage.adjudication(
                    good, leakage.CERTIFIED, task=REG
                ),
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
        x = fitting.design(frame["good"])
        yv = fitting.vectorize(y, CLS)
        splits = fitting.carve(yv, CLS, 3, None, None, 0)
        pred = fitting.predict(x, yv, CLS, splits, FAST, 0)
        strata = conditional.stratify(frame["good"], frame[["noise"]], FAST)
        members = [numpy.flatnonzero(strata == s) for s in numpy.unique(strata)]
        table = numpy.array([[10, 20], [30, 5]])
        golden.check(
            "leakage_parts",
            {
                "design": fitting.design(pandas.Series(["a", "b", None, "a"])),
                "design_numeric": fitting.design(
                    pandas.Series([1.0, None, 3.0])
                ),
                "vectorize": [
                    yv[:10],
                    fitting.vectorize(pandas.Series([1.5, 2.5]), REG),
                    fitting.vectorize(pandas.Series(["b", "a", "c"]), CLS),
                ],
                "permute": [
                    fitting.permute(
                        numpy.arange(12),
                        numpy.random.default_rng(0),
                        None,
                        None,
                    ),
                    fitting.permute(
                        numpy.arange(12),
                        numpy.random.default_rng(0),
                        numpy.arange(12) // 3,
                        None,
                    ),
                    fitting.permute(
                        numpy.arange(12), numpy.random.default_rng(0), None, 4
                    ),
                ],
                "carve": splits,
                "carve_groups": fitting.carve(
                    yv, CLS, 3, numpy.arange(120) // 6, None, 0
                ),
                "carve_blocks": fitting.carve(yv, CLS, 3, None, 10, 0),
                "predict": pred,
                "auc": fitting.auc(yv, x[:, 0]),
                "auc_bad": golden.outcome(
                    fitting.auc, numpy.zeros(4, int), numpy.arange(4.0)
                ),
                "predictiveness": fitting.predictiveness(pred, yv, CLS),
                "predictiveness_reg": fitting.predictiveness(
                    numpy.array([1.0, 2.0, 2.5]),
                    numpy.array([1.0, 2.0, 3.0]),
                    REG,
                ),
                "crossfit": fitting.crossfit(x, yv, CLS, FAST, None, None, 0),
                "rescore": [
                    fitting.rescore(
                        pred, yv, CLS, members, numpy.random.default_rng(1)
                    ),
                    fitting.rescore(
                        pred, yv, CLS, None, numpy.random.default_rng(1)
                    ),
                ],
                "hedge": fitting.hedge(
                    pred, yv, CLS, FAST, None, numpy.random.default_rng(3)
                ),
                "prepare": fitting.prepare(frame["good"], y, CLS, None, None),
                "measure": fitting.measure(
                    x,
                    yv,
                    CLS,
                    FAST,
                    None,
                    None,
                    "leakage.skill.good",
                    lambda r: (x, yv[r.permutation(len(yv))]),
                ),
                "significance": [
                    fitting.significance(0.9, [0.5, 0.95, 0.7]),
                    fitting.significance(0.4, [0.5, 0.6]),
                ],
                "sufficient": [
                    fitting.sufficient(yv, CLS, FAST),
                    fitting.sufficient(yv[:10], CLS, FAST),
                ],
                "stratify": strata,
                "scramble": conditional.scramble(
                    12, [numpy.arange(6), numpy.arange(6, 12)], rng
                ),
                "associate": missingness.associate(table),
                "bucket": [
                    missingness.bucket(y.iloc[:8], CLS),
                    missingness.bucket(frame["good"].iloc[:12], REG),
                ],
                "missingness": missingness.test(frame["hole"], y, CLS, FAST),
                "missingness_full": missingness.test(
                    frame["good"], y, CLS, FAST
                ),
                "decide": {
                    f"{s}_{p}_{g.value}": skill.decide(s, p, g)
                    for s in (True, False)
                    for p in (True, False)
                    for g in certificates.Authority
                },
                "summarize": skill.summarize(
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
