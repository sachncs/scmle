"""Characterisation of the causal package."""

import dataclasses
import pathlib

import numpy
import pandas

DATA = pathlib.Path(__file__).parent / "data"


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


class TestBattery:
    """Holm-corrected falsification tests and stratum replication."""

    def test_battery(self, golden):
        from scmle.causal.identification import battery

        tests = [
            battery.Test.wald("placebo", "negative_control", 0.1, 0.2),
            battery.Test.wald("pretrend", "pretrend", 0.9, 0.3, df=20),
            battery.Test.wald("balance", "balance", 0.01, 0.5),
        ]
        golden.check(
            "causal_battery",
            {
                "tests": tests,
                "corrected": battery.Battery.correct(tests, 0.05),
                "empty": battery.Battery.correct([], 0.05),
                "replicated": battery.Replication.replicate(
                    {"a": (1.0, 0.2), "b": (1.2, 0.3), "c": (0.9, 0.25)}, 1.0
                ),
                "split": battery.Replication.replicate(
                    {"a": (1.0, 0.1), "b": (-1.0, 0.1)}, 0.0
                ),
            },
        )


class TestSensitivity:
    """E-values and omitted-variable robustness values."""

    def test_sensitivity(self, golden):
        from scmle.causal.identification import sensitivity

        draw = Draw(1)
        frame = draw.confounded()
        frame["v"] = 0.5 * frame.x + draw.rng.normal(size=len(frame))
        fit = sensitivity.Regression.fit(frame, "t", "y", ("x", "v"))
        golden.check(
            "causal_sensitivity",
            {
                "evalue": [
                    sensitivity.Ratio(value=r).evalue() for r in (0.5, 1.0, 2.0)
                ],
                "evalues": sensitivity.Ratio(value=1.8).evalues(1.2, 2.5),
                "convert": sensitivity.Ratio.convert(0.4).value,
                "rsquared": sensitivity.Regression.rsquared(3.0, 100),
                "rvalue": [
                    sensitivity.Regression.rvalue(3.0, 100),
                    sensitivity.Regression.rvalue(3.0, 100, alpha=0.05),
                ],
                "fit": fit,
                "ceiling": fit.ceiling(0.1, 0.1),
                "robustify": fit.robustify(0.1, 0.1),
                "calibrate": sensitivity.Regression.calibrate(
                    0.1, 0.2, 1.0, 1.0
                ),
                "assess": sensitivity.Sensitivity.assess(
                    frame, "t", "y", ("x", "v")
                ),
            },
        )


class TestAipw:
    """Cross-fitted nuisances and the doubly robust estimate."""

    def test_aipw(self, golden):
        from scmle.causal.identification import aipw
        from scmle.evaluation.sequential import weighting

        draw = Draw(2)
        exploration = draw.confounded()
        confirmation = draw.confounded()
        nuisances = aipw.Nuisances.fit(
            exploration, ("x", "w"), "t", "y", seed=0
        )
        e = numpy.clip(draw.rng.random(50), 0.02, 0.98)
        t = (draw.rng.random(50) < e).astype(int)
        golden.check(
            "causal_aipw",
            {
                "digest": nuisances.digest,
                "ate": nuisances.estimate(confirmation, "t", "y"),
                "att": nuisances.estimate(
                    confirmation, "t", "y", estimand="ATT"
                ),
                "contrast": aipw.Difference.contrast(confirmation, "t", "y"),
                "kish": weighting.Weights(
                    values=numpy.array([1.0, 2.0, 3.0])
                ).kish(),
                "propensities": aipw.Overlap(e=e, t=t).report(),
                "binary": golden.attempt(
                    aipw.Nuisances.binary, pandas.Series([0, 1, 2]), "t"
                ),
            },
        )


class TestInstruments:
    """Instrumental variables and over-identification tests."""

    def test_instruments(self, golden):
        from scmle.causal.identification import iv
        from scmle.causal.identification import overid

        frame = Draw(3).instrumented()
        second = Draw(4).rng.normal(size=len(frame))
        instruments = numpy.column_stack([frame.z, frame.z * 0.5 + second])
        result = iv.Estimate.fit(frame, "d", "y", "z", controls=("c",))
        golden.check(
            "causal_instruments",
            {
                "estimate": result,
                "exclude": result.bias(0.1),
                "sargan": overid.Instruments.prepare(
                    frame.y, frame.d, instruments
                ).sargan(),
                "hansen": overid.Instruments.prepare(
                    frame.y, frame.d, instruments, frame[["c"]]
                ).hansen(),
                "abstain": overid.Instruments.prepare(
                    frame.y, frame.d, frame.z
                ).abstain("sargan"),
            },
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
                "rd": rd.Estimate.fit(frame, "x", "y", 0.0, covariates=("c",)),
                "fixed": rd.Estimate.fit(frame, "x", "y", 0.0, bandwidth=0.5),
                "quorum": synth.Estimate.quorum(0.05),
                "synth": synth.Estimate.fit(
                    panel, "unit", "time", "y", "u0", 6
                ),
            },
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
                "strong": tier.Assignment.decide(facts),
                "weak": golden.attempt(tier.Assignment.decide, weak),
            },
        )
