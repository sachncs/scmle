"""Snapshots of the identification estimators on fixed inputs (mutation pins).

See `tests/unit/golden.py` and `tests/unit/MUTANTS_identification.md`.
Regenerate with SCMLE_WRITE_GOLDEN=1 only after a reviewed change.
"""

from pathlib import Path

import numpy
import pytest

from scmle.causal.identification import aipw
from scmle.causal.identification import battery
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import rd
from scmle.causal.identification import sensitivity
from scmle.causal.identification import synth
from scmle.causal.identification import tier
from scmle.contracts.qualification import Tier
from scmle.evaluation.sequential import weighting
from tests.unit import golden
from tests.unit import test_identification_aipw
from tests.unit import test_identification_did
from tests.unit import test_identification_iv
from tests.unit import test_identification_rd
from tests.unit import test_identification_sensitivity
from tests.unit import test_identification_synth
from tests.unit import test_identification_tier

FIXTURE = Path(__file__).parents[1] / "fixtures" / "identification_golden.json"
COLUMNS = ("a", "b", "c")


# Boosted trees differ between platforms by more than any useful tolerance,
# so only the linear learner is pinned; the boosted one is checked for sanity.
PINNED_LEARNERS = ("linear",)


class IdentificationGolden:
    """Fixtures and helpers the identification golden tests share."""

    @staticmethod
    def case_aipw():
        out = {}
        for learner in PINNED_LEARNERS:
            nuis = aipw.Nuisances.fit(
                test_identification_aipw.IdentificationAipw.planted(600, 1),
                COLUMNS,
                "t",
                "y",
                0,
                learner,
            )
            for estimand in ("ATE", "ATT"):
                out[f"{learner}_{estimand}"] = nuis.estimate(
                    test_identification_aipw.IdentificationAipw.planted(800, 2),
                    "t",
                    "y",
                    estimand,
                )
        out["naive"] = aipw.Difference.contrast(
            test_identification_aipw.IdentificationAipw.planted(
                800, 3, confound=1.5
            ),
            "t",
            "y",
        )
        t = numpy.array([1.0, 0.0, 1.0, 0.0])
        y = numpy.array([3.0, 1.0, 4.0, 0.5])
        e = numpy.array([0.5, 0.25, 0.5, 0.25])
        out["scores"] = {
            name: aipw.Estimand.named(name).score(
                t, y, e, numpy.ones(4), numpy.zeros(4)
            )
            for name in ("ATE", "ATT")
        }
        out["ess"] = weighting.Weights(
            values=numpy.array([1.0, 2.0, 3.0])
        ).kish()
        out["smd"] = aipw.Overlap(
            e=numpy.array([0.5, 0.25, 0.75, 0.4]), t=t
        ).imbalance(
            numpy.array([[1.0, 5.0], [2.0, 4.0], [3.0, 7.0], [4.0, 1.0]])
        )
        return out

    @staticmethod
    def case_did():
        return {
            "plain": did.Estimate.fit(
                test_identification_did.IdentificationDid.panel(1),
                "id",
                "t",
                "g",
                "y",
            ),
            "second": did.Estimate.fit(
                test_identification_did.IdentificationDid.panel(
                    2, second=True, drift=0.1
                ),
                "id",
                "t",
                "g",
                "y",
            ),
            "wide": did.Panel.widen(
                test_identification_did.IdentificationDid.panel(3, 4, 4, 4, 2),
                "id",
                "t",
                "y",
            ).iloc[:5],
        }

    @staticmethod
    def case_iv():
        return {
            "strong": iv.Estimate.fit(
                test_identification_iv.IdentificationIv.world(600, 1, 1.0),
                "d",
                "y",
                "z",
            ),
            "weak": iv.Estimate.fit(
                test_identification_iv.IdentificationIv.world(300, 2, 0.08),
                "d",
                "y",
                "z",
            ),
            "direct": iv.Estimate.fit(
                test_identification_iv.IdentificationIv.world(
                    600, 3, 1.0, direct=0.3
                ),
                "d",
                "y",
                "z",
            ),
            "bound": iv.Estimate.fit(
                test_identification_iv.IdentificationIv.world(600, 1, 1.0),
                "d",
                "y",
                "z",
            ).bias(0.2),
        }

    @staticmethod
    def case_rd():
        return {
            "plain": rd.Estimate.fit(
                test_identification_rd.IdentificationRd.world(1200, 1),
                "x",
                "y",
                0.0,
            ),
            "sorted": rd.Estimate.fit(
                test_identification_rd.IdentificationRd.world(
                    1200, 2, sort=0.15
                ),
                "x",
                "y",
                0.0,
            ),
            "band": rd.Estimate.fit(
                test_identification_rd.IdentificationRd.world(1200, 3),
                "x",
                "y",
                0.0,
                0.9,
                0.5,
                ("z",),
            ),
        }

    @staticmethod
    def case_synth():
        frame, pre = test_identification_synth.IdentificationSynth.panel(1)
        rng = numpy.random.default_rng(0)
        donors = rng.standard_normal((15, 6))
        target = donors @ numpy.array([0.5, 0.3, 0.2, 0, 0, 0])
        return {
            "estimate": synth.Estimate.fit(frame, "u", "t", "y", 0, pre),
            "weights": synth.Simplex(target=target, donors=donors).weigh(),
            "donors": [synth.Estimate.quorum(a) for a in (0.05, 0.1, 0.2)],
        }

    @staticmethod
    def case_sensitivity():
        frame = (
            test_identification_sensitivity.IdentificationSensitivity.synthetic(
                1200, 1, 0.5, 0.5
            ).drop(columns="u")
        )
        base = ("x1", "x2", "x3")
        fit = sensitivity.Regression.fit(frame, "d", "y", base)
        return {
            "evalue": [
                sensitivity.Ratio(value=v).evalue()
                for v in (0.5, 0.8, 1.0, 1.25, 3.9)
            ],
            "interval": [
                sensitivity.Ratio(value=1.8).evalues(1.2, 2.7),
                sensitivity.Ratio(value=0.5).evalues(0.3, 0.8),
                sensitivity.Ratio(value=1.3).evalues(0.9, 1.9),
            ],
            "smd": [sensitivity.Ratio.convert(d).value for d in (0.2, -0.5)],
            "partial": sensitivity.Regression.rsquared(4.184, 783),
            "rv": [
                sensitivity.Regression.rvalue(4.184, 783, 1.0),
                sensitivity.Regression.rvalue(4.184, 783, 0.5, 0.05),
                sensitivity.Regression.rvalue(4.184, 783, 1.0, 0.05),
                sensitivity.Regression.rvalue(0.5, 100, 1.0, 0.05),
            ],
            "fit": fit,
            "bias": fit.ceiling(0.1, 0.2),
            "interval_adj": fit.robustify(0.1, 0.2, 0.9),
            "bench": sensitivity.Regression.calibrate(0.1, 0.2, 1.0, 1.5),
            "assess": sensitivity.Sensitivity.assess(
                frame, "d", "y", base, strength=1.0
            ),
            "assess_fixed": sensitivity.Sensitivity.assess(
                frame, "d", "y", base, "fixed", 0.01
            ),
        }

    @staticmethod
    def case_tier():
        out = {}
        changes = (
            {},
            {"identified": False},
            {"confirmatory": False},
            {"sound": False},
            {"ran": False},
            {"passed": False},
            {"negative": False},
            {"replicated": False},
            {"holds": False},
            {"unit": True},
            {"instrument": True},
            {"certified": frozenset()},
            {"attestors": {}},
        )
        for index, change in enumerate(changes):
            out[str(index)] = tier.Assignment.decide(
                test_identification_tier.IdentificationTier.facts(**change)
            )
        out["tiers"] = [str(Tier.CONFIRMED)]
        return out

    @staticmethod
    def case_battery():
        tests = [
            battery.Test.wald("a", "negative_outcome", 0.1, 1.0),
            battery.Test.wald("b", "negative_exposure", 5.0, 1.0),
            battery.Test.wald("c", "placebo", -1.5, 1.0),
        ]
        return {
            "report": battery.Battery.correct(tests, 0.05),
            "clean": battery.Battery.correct(tests[:1], 0.05),
            "empty": battery.Battery.correct([], 0.05),
            "replicate": battery.Replication.replicate(
                {"x": (1.0, 0.2), "y": (1.2, 0.3), "z": (0.8, 0.25)}, 1.0
            ),
            "split": battery.Replication.replicate(
                {"x": (1.0, 0.2), "y": (-1.2, 0.3)}, 1.0, 0.1
            ),
        }


CASES = {
    "aipw": IdentificationGolden.case_aipw,
    "did": IdentificationGolden.case_did,
    "iv": IdentificationGolden.case_iv,
    "rd": IdentificationGolden.case_rd,
    "synth": IdentificationGolden.case_synth,
    "sensitivity": IdentificationGolden.case_sensitivity,
    "tier": IdentificationGolden.case_tier,
    "battery": IdentificationGolden.case_battery,
}


class TestIdentificationGolden:
    """The identification golden tests."""

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_estimators_reproduce_their_recorded_outputs(self, name):
        expected, actual = golden.Golden.check(FIXTURE, name, CASES[name])
        assert golden.Golden.same(expected, actual)

    def test_the_boosted_learner_gives_a_finite_estimate(self):
        nuis = aipw.Nuisances.fit(
            test_identification_aipw.IdentificationAipw.planted(600, 1),
            COLUMNS,
            "t",
            "y",
            0,
            "boosted",
        )
        result = nuis.estimate(
            test_identification_aipw.IdentificationAipw.planted(800, 2),
            "t",
            "y",
            "ATE",
        )
        assert numpy.isfinite(golden.Golden.snapshot(result)["estimate"])
