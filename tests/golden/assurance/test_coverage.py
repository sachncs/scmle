"""Golden behaviour of the coverage claim, its slices and its confirmation.

All three modules report through `scmle.evaluation.coverage` and
`scmle.evaluation.conformal`.
"""

import json

import numpy
import pandas

from scmle.assurance import coverage_confirm
from scmle.assurance import coverage_run
from scmle.assurance import coverage_slices
from scmle.evaluation import conformal

CLAIM = "c" * 64


class Bundle:
    """A frozen stand-in that serves fixed intervals and sets."""

    def __init__(self, kind):
        self.conformal = (
            None
            if kind is None
            else conformal.Calibrator.registry[kind](scores=(0.0,) * 40)
        )
        self.quantile = None

    @staticmethod
    def interval(features, coverage, method):
        centre = features["a"].to_numpy()
        half = coverage * (1.0 if method == "residual" else 1.5)
        return pandas.DataFrame(
            {"lower": centre - half, "upper": centre + half}
        )

    @staticmethod
    def sets(features, level, conditional):
        out = []
        for value in features["a"].to_numpy():
            found = {"x"} if value > 0 else {"y"}
            if level > 0.85 or (conditional == "class" and value > 1):
                found = found | {"z"}
            out.append(found)
        return out


class World:
    """A small regression and classification table."""

    @staticmethod
    def rows(n=60, seed=0):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame({"a": rng.normal(size=n)})
        target = features["a"] + rng.normal(scale=0.8, size=n)
        labels = pandas.Series(rng.choice(["x", "y", "z"], n))
        slices = {"region": numpy.where(numpy.arange(n) % 3 == 0, "n", "s")}
        return features, target, labels, slices


class TestSlices:
    def test_slices(self, golden, tmp_path):
        rng = numpy.random.default_rng(1)
        inside = rng.random(90) < 0.85
        sizes = rng.integers(1, 4, 90).astype(float)
        labels = list(numpy.repeat(["a", "b", "c"], 30))
        store = tmp_path / "store.json"
        store.write_text(
            json.dumps(
                {
                    "gates": {
                        coverage_slices.GATE: {
                            "method_hash": "0" * 64,
                            "passed": True,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        empty = tmp_path / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        values = pandas.Series(rng.normal(size=40))
        golden.check(
            "coverage_slices",
            {
                "flag_missing": coverage_slices.Gate.read(
                    tmp_path / "absent.json"
                ),
                "flag_empty": coverage_slices.Gate.read(empty),
                "flag_stale": coverage_slices.Gate.read(store),
                "gate": coverage_slices.Gate(
                    status="gating", reason="r", rows=30
                ).encode(),
                "bucket": coverage_slices.Column(values=values).bucket(),
                "bucket_reference": coverage_slices.Column(
                    values=values.iloc[:10], reference=values
                ).bucket(),
                "bucket_text": coverage_slices.Column(
                    values=pandas.Series(list("aabbc") * 4)
                ).bucket(),
                "summary": coverage_slices.Gate.read().summary(
                    inside, sizes, labels, 0.9
                ),
                "summary_gated": coverage_slices.Gate(
                    status="gating", reason="r", rows=20
                ).summary(inside, sizes, labels, 0.9, 0.9),
            },
        )


class TestRun:
    def test_reports(self, golden):
        features, target, labels, slices = World.rows()
        inside = numpy.abs(target - features["a"]).to_numpy() < 1.0
        golden.check(
            "coverage_run",
            {
                "claim": [
                    coverage_run.Intervals().claim(
                        "regression",
                        levels=(0.8, 0.9),
                        tolerance=0.05,
                        split="s",
                        charter=None,
                    ),
                    coverage_run.Sets().claim(
                        "binary_classification",
                        levels=(0.9,),
                        tolerance=0.05,
                        split="s",
                        charter="h",
                        columns=("region",),
                    ),
                    coverage_run.Served.find("forecasting"),
                ],
                "declare": coverage_slices.Gate.read().declare(
                    inside, numpy.ones(60), slices, 0.9
                ),
                "regressions": coverage_run.Intervals().measure(
                    Bundle("regression"), features, target, (0.8, 0.9), slices
                ),
                "classwise": coverage_run.Sets().measure(
                    Bundle("classification"),
                    features,
                    labels,
                    (0.8, 0.9),
                    slices,
                ),
                "report": coverage_run.Served.report(
                    Bundle("regression"), features, target, (0.9,), CLAIM
                ),
                "report_none": coverage_run.Served.report(
                    Bundle(None), features, target, (0.9,)
                ),
            },
        )


class TestConfirm:
    def test_confirmation(self, golden):
        features, target, labels = World.rows()[:3]
        choice = coverage_confirm.Choice.principal("regression")
        sets = coverage_confirm.Choice.principal("binary_classification")
        docket = coverage_confirm.Confirmation.rig(
            Bundle("regression"), "regression", CLAIM
        )
        golden.check(
            "coverage_confirm",
            {
                "principal": [
                    choice.encode(),
                    sets.encode(),
                    coverage_confirm.Choice.principal("forecasting"),
                ],
                "prefreeze": choice.prefreeze(CLAIM),
                "registration": choice.registration(CLAIM),
                "shortfall": [
                    coverage_confirm.Choice.shortfall(50, 60, 0.85),
                    coverage_confirm.Choice.shortfall(59, 60, 0.85),
                ],
                "decide": [
                    choice.decide(50, 60),
                    choice.decide(60, 60),
                    choice.decide(0, 0),
                ],
                "capped": [
                    coverage_confirm.Confirmation.cap(t, s)
                    for t in ("regression", "binary_classification")
                    for s in ("confirmed", "not_confirmed")
                ],
                "held": choice.held(Bundle("regression"), features, target),
                "held_sets": sets.held(
                    Bundle("classification"), features, labels
                ),
                "assess": golden.outcome(
                    coverage_confirm.Confirmation(
                        bundle=Bundle("regression"), choice=choice, digest=CLAIM
                    ).assess,
                    features,
                    target,
                ),
                "abstain": coverage_confirm.Confirmation.abstain("no rows"),
                "rig": None if docket is None else docket.registered,
                "rig_none": coverage_confirm.Confirmation.rig(
                    Bundle(None), "regression", CLAIM
                ),
            },
        )
