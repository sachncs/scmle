"""Golden behaviour of the coverage claim, its slices and its confirmation.

Deferred: all three modules report through `scmle.evaluation.coverage`
and `scmle.evaluation.conformal` (validation-interval code under change),
so their expected files are recorded once that code settles. Each test is
skipped while its data file is missing.
"""

import json

import numpy
import pandas

from scmle.assurance import coverage_confirm
from scmle.assurance import coverage_run
from scmle.assurance import coverage_slices
from tests.golden.assurance.worlds import Pending

REASON = "coverage reports go through scmle.evaluation.coverage"
CLAIM = "c" * 64


class Bundle:
    """A frozen stand-in that serves fixed intervals and sets."""

    def __init__(self, kind):
        self.conformal = (
            None
            if kind is None
            else type(
                "Calibration", (), {"kind": kind, "scores": (0.0,) * 40}
            )()
        )
        self.quantile = None

    @staticmethod
    def predict_interval(features, coverage, method):
        centre = features["a"].to_numpy()
        half = coverage * (1.0 if method == "residual" else 1.5)
        return pandas.DataFrame(
            {"lower": centre - half, "upper": centre + half}
        )

    @staticmethod
    def predict_set(features, level, conditional):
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


@Pending.mark("coverage_slices", REASON)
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
                "flag_missing": coverage_slices.flag(tmp_path / "absent.json"),
                "flag_empty": coverage_slices.flag(empty),
                "flag_stale": coverage_slices.flag(store),
                "gate": coverage_slices.Gate("gating", "r", 30).to_dict(),
                "bucket": coverage_slices.bucket(values),
                "bucket_reference": coverage_slices.bucket(
                    values.iloc[:10], values
                ),
                "bucket_text": coverage_slices.bucket(
                    pandas.Series(list("aabbc") * 4)
                ),
                "summary": coverage_slices.summary(inside, sizes, labels, 0.9),
                "summary_gated": coverage_slices.summary(
                    inside,
                    sizes,
                    labels,
                    0.9,
                    0.9,
                    coverage_slices.Gate("gating", "r", 20),
                ),
            },
        )


@Pending.mark("coverage_run", REASON)
class TestRun:
    def test_reports(self, golden):
        features, target, labels, slices = World.rows()
        inside = numpy.abs(target - features["a"]).to_numpy() < 1.0
        golden.check(
            "coverage_run",
            {
                "claim": [
                    coverage_run.claim(
                        task="regression",
                        levels=(0.8, 0.9),
                        tolerance=0.05,
                        split_fingerprint="s",
                        charter_hash=None,
                    ),
                    coverage_run.claim(
                        task="binary_classification",
                        levels=(0.9,),
                        tolerance=0.05,
                        split_fingerprint="s",
                        charter_hash="h",
                        slice_columns=("region",),
                    ),
                    coverage_run.claim(
                        task="forecasting",
                        levels=(0.9,),
                        tolerance=0.05,
                        split_fingerprint="s",
                        charter_hash=None,
                    ),
                ],
                "declare": coverage_run.declare(
                    inside, numpy.ones(60), slices, 0.9
                ),
                "regressions": coverage_run.regressions(
                    Bundle("regression"), features, target, (0.8, 0.9), slices
                ),
                "classwise": coverage_run.classwise(
                    Bundle("classification"),
                    features,
                    labels,
                    (0.8, 0.9),
                    slices,
                ),
                "report": coverage_run.report(
                    Bundle("regression"), features, target, (0.9,), CLAIM
                ),
                "report_none": coverage_run.report(
                    Bundle(None), features, target, (0.9,)
                ),
            },
        )


@Pending.mark("coverage_confirm", REASON)
class TestConfirm:
    def test_confirmation(self, golden):
        features, target, labels = World.rows()[:3]
        choice = coverage_confirm.principal("regression")
        sets = coverage_confirm.principal("binary_classification")
        docket = coverage_confirm.rig(Bundle("regression"), "regression", CLAIM)
        golden.check(
            "coverage_confirm",
            {
                "principal": [
                    choice,
                    sets,
                    coverage_confirm.principal("forecasting"),
                ],
                "prefreeze": coverage_confirm.prefreeze(CLAIM, choice),
                "registration": coverage_confirm.registration(CLAIM, choice),
                "shortfall": [
                    coverage_confirm.shortfall(50, 60, 0.85),
                    coverage_confirm.shortfall(59, 60, 0.85),
                ],
                "decide": [
                    coverage_confirm.decide(50, 60, choice),
                    coverage_confirm.decide(60, 60, choice),
                    coverage_confirm.decide(0, 0, choice),
                ],
                "capped": [
                    coverage_confirm.capped(t, s)
                    for t in ("regression", "binary_classification")
                    for s in ("confirmed", "not_confirmed")
                ],
                "held": coverage_confirm.held(
                    Bundle("regression"), features, target, choice
                ),
                "held_sets": coverage_confirm.held(
                    Bundle("classification"), features, labels, sets
                ),
                "assess": golden.outcome(
                    coverage_confirm.assess,
                    Bundle("regression"),
                    features,
                    target,
                    CLAIM,
                    choice,
                ),
                "abstain": coverage_confirm.abstain("no rows"),
                "rig": None if docket is None else docket.registered,
                "rig_none": coverage_confirm.rig(
                    Bundle(None), "regression", CLAIM
                ),
            },
        )
