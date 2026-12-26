"""Characterisation of the causal package (deferred).

The causal package is being edited, so these tests are written but record
nothing yet: each is skipped while its data file is missing. Record them
with SCMLE_GOLDEN_RECORD=1 SCMLE_GOLDEN_DEFERRED=1 once the package
settles.
"""

import dataclasses
import os
import pathlib

import numpy
import pandas
import pytest

DATA = pathlib.Path(__file__).parent / "data"
DEFERRED = os.environ.get("SCMLE_GOLDEN_DEFERRED") == "1"
REASON = "deferred: scmle/causal is being edited"


class Draw:
    """Simulated observational, instrumental and discontinuity samples."""

    def __init__(self, seed=0, rows=400):
        self.rng = numpy.random.default_rng(seed)
        self.rows = rows

    def confounded(self):
        x = self.rng.normal(size=self.rows)
        w = self.rng.choice(["a", "b"], self.rows)
        t = (self.rng.random(self.rows) < 1 / (1 + numpy.exp(-x))).astype(int)
        y = 1.0 + 2.0 * t + x + (w == "a") + self.rng.normal(size=self.rows)
        return pandas.DataFrame({"x": x, "w": w, "t": t, "y": y})

    def instrumented(self):
        z = self.rng.normal(size=self.rows)
        u = self.rng.normal(size=self.rows)
        c = self.rng.normal(size=self.rows)
        d = 0.8 * z + u + 0.3 * c + self.rng.normal(size=self.rows)
        y = 1.5 * d + u + c + self.rng.normal(size=self.rows)
        return pandas.DataFrame({"z": z, "d": d, "y": y, "c": c})

    def discontinuity(self):
        x = self.rng.uniform(-1, 1, self.rows)
        y = 0.5 * x + 1.0 * (x >= 0) + self.rng.normal(0, 0.3, self.rows)
        return pandas.DataFrame(
            {"x": x, "y": y, "c": self.rng.normal(size=self.rows)}
        )

    def panel(self, units=21, periods=10):
        rows = []
        for unit in range(units):
            level = self.rng.normal()
            for time in range(periods):
                effect = 2.0 if unit == 0 and time >= 6 else 0.0
                value = level + 0.1 * time + effect + self.rng.normal(0, 0.1)
                rows.append({"unit": f"u{unit}", "time": time, "y": value})
        return pandas.DataFrame(rows)


@pytest.mark.skipif(
    not (DATA / "causal_battery.json").exists() and not DEFERRED, reason=REASON
)
class TestBattery:
    """Holm-corrected falsification tests and stratum replication."""

    def test_battery(self, golden):
        from scmle.causal.identification import battery

        tests = [
            battery.wald("placebo", "negative_control", 0.1, 0.2),
            battery.wald("pretrend", "pretrend", 0.9, 0.3, df=20),
            battery.wald("balance", "balance", 0.01, 0.5),
        ]
        golden.check(
            "causal_battery",
            {
                "tests": tests,
                "corrected": battery.correct(tests, 0.05),
                "empty": battery.correct([], 0.05),
                "replicated": battery.replicate(
                    {"a": (1.0, 0.2), "b": (1.2, 0.3), "c": (0.9, 0.25)}, 1.0
                ),
                "split": battery.replicate(
                    {"a": (1.0, 0.1), "b": (-1.0, 0.1)}, 0.0
                ),
            },
        )


@pytest.mark.skipif(
    not (DATA / "causal_sensitivity.json").exists() and not DEFERRED,
    reason=REASON,
)
class TestSensitivity:
    """E-values and omitted-variable robustness values."""

    def test_sensitivity(self, golden):
        from scmle.causal.identification import sensitivity

        draw = Draw(1)
        frame = draw.confounded()
        frame["v"] = 0.5 * frame.x + draw.rng.normal(size=len(frame))
        fit = sensitivity.regress(frame, "t", "y", ("x", "v"))
        golden.check(
            "causal_sensitivity",
            {
                "evalue": [sensitivity.evalue(r) for r in (0.5, 1.0, 2.0)],
                "evalues": sensitivity.evalues(1.8, 1.2, 2.5),
                "convert": sensitivity.convert(0.4),
                "rsquared": sensitivity.rsquared(3.0, 100),
                "rvalue": [
                    sensitivity.rvalue(3.0, 100),
                    sensitivity.rvalue(3.0, 100, alpha=0.05),
                ],
                "fit": fit,
                "ceiling": sensitivity.ceiling(fit, 0.1, 0.1),
                "robustify": sensitivity.robustify(fit, 0.1, 0.1),
                "calibrate": sensitivity.calibrate(0.1, 0.2, 1.0, 1.0),
                "assess": sensitivity.assess(frame, "t", "y", ("x", "v")),
            },
        )


@pytest.mark.skipif(
    not (DATA / "causal_aipw.json").exists() and not DEFERRED, reason=REASON
)
class TestAipw:
    """Cross-fitted nuisances and the doubly robust estimate."""

    def test_aipw(self, golden):
        from scmle.causal.identification import aipw

        draw = Draw(2)
        exploration = draw.confounded()
        confirmation = draw.confounded()
        nuisances = aipw.prefit(exploration, ("x", "w"), "t", "y", seed=0)
        e = numpy.clip(draw.rng.random(50), 0.02, 0.98)
        t = (draw.rng.random(50) < e).astype(int)
        golden.check(
            "causal_aipw",
            {
                "digest": nuisances.digest,
                "ate": aipw.estimate(nuisances, confirmation, "t", "y"),
                "att": aipw.estimate(
                    nuisances, confirmation, "t", "y", estimand="ATT"
                ),
                "contrast": aipw.contrast(confirmation, "t", "y"),
                "kish": aipw.kish(numpy.array([1.0, 2.0, 3.0])),
                "propensities": aipw.propensities(e, t),
                "binary": golden.attempt(
                    aipw.binary, pandas.Series([0, 1, 2]), "t"
                ),
            },
        )


@pytest.mark.skipif(
    not (DATA / "causal_instruments.json").exists() and not DEFERRED,
    reason=REASON,
)
class TestInstruments:
    """Instrumental variables and over-identification tests."""

    def test_instruments(self, golden):
        from scmle.causal.identification import iv
        from scmle.causal.identification import overid

        frame = Draw(3).instrumented()
        second = Draw(4).rng.normal(size=len(frame))
        instruments = numpy.column_stack([frame.z, frame.z * 0.5 + second])
        result = iv.estimate(frame, "d", "y", "z", controls=("c",))
        golden.check(
            "causal_instruments",
            {
                "estimate": result,
                "exclude": iv.exclude(result, 0.1),
                "sargan": overid.sargan(frame.y, frame.d, instruments),
                "hansen": overid.hansen(
                    frame.y, frame.d, instruments, frame[["c"]]
                ),
                "abstain": overid.abstain("sargan", 1),
            },
        )


@pytest.mark.skipif(
    not (DATA / "causal_discontinuity.json").exists() and not DEFERRED,
    reason=REASON,
)
class TestDiscontinuity:
    """Regression discontinuity and synthetic control."""

    def test_discontinuity(self, golden):
        from scmle.causal.identification import rd
        from scmle.causal.identification import synth

        draw = Draw(5)
        frame = draw.discontinuity()
        panel = draw.panel()
        golden.check(
            "causal_discontinuity",
            {
                "rd": rd.estimate(frame, "x", "y", 0.0, covariates=("c",)),
                "fixed": rd.estimate(frame, "x", "y", 0.0, bandwidth=0.5),
                "quorum": synth.quorum(0.05),
                "synth": synth.estimate(panel, "unit", "time", "y", "u0", 6),
            },
        )


@pytest.mark.skipif(
    not (DATA / "causal_tier.json").exists() and not DEFERRED, reason=REASON
)
class TestTier:
    """The evidence tier a causal claim earns."""

    def test_tier(self, golden):
        from scmle.causal.identification import tier

        facts = tier.Inputs(
            identified=True,
            needed=("no_unmeasured_confounding",),
            attestors={"no_unmeasured_confounding": "A. Person"},
            confirmatory=True,
            sound=True,
            gates=("F10",),
            interval="valid",
            ran=True,
            passed=True,
            negative=False,
            gate="F10",
            replicated=True,
            holds=True,
            sensitivity="robust",
            unit=False,
            instrument=False,
            certified=("F10",),
        )
        weak = dataclasses.replace(
            facts, identified=False, passed=False, certified=()
        )
        golden.check(
            "causal_tier",
            {
                "strong": tier.decide(facts),
                "weak": golden.attempt(tier.decide, weak),
            },
        )
