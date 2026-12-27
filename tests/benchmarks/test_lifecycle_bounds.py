"""C15 harness: Clopper-Pearson bounds, the verdict and the evidence tests."""

import dataclasses

import numpy
import pytest
from scipy import stats

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import evidence
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import scoring
from benchmarks.evidence.lifecycle import settings

# Simulated sign-flip nulls for the mixture's mean. The mean of REPLICATES
# e-values with mean at most 1 stays under SLACK unless the e-value is
# invalid: the e-values here are bounded by their largest value, and
# Hoeffding's bound with REPLICATES = 4000 puts a mean of 1 over 1.25 with
# negligible chance at the observed spread.
REPLICATES = 4000
SLACK = 1.25
ROWS = 60


class TestBounds:
    """The bounds equal scipy's beta quantiles."""

    @pytest.fixture
    def report(self) -> scoring.Report:
        """The report at the registered settings."""
        return scoring.Report(settings.Settings.load())

    @pytest.mark.parametrize(
        ("hits", "trials"),
        [(0, 434), (14, 434), (15, 434), (30, 434), (41, 67), (67, 67)],
    )
    def test_against_scipy(self, report, hits, trials):
        """Upper and lower bounds are the one-sided beta quantiles."""
        alpha = report.config.alpha
        found = report.bounds(hits, trials)
        upper = (
            1.0
            if hits == trials
            else stats.beta.ppf(1 - alpha, hits + 1, trials - hits)
        )
        lower = (
            0.0 if hits == 0 else stats.beta.ppf(alpha, hits, trials - hits + 1)
        )
        assert found["upper"] == pytest.approx(upper, rel=1e-9)
        assert found["lower"] == pytest.approx(lower, rel=1e-9)

    def test_registered_decision_points(self, report):
        """c15.md: 14 of 434 pass the ceiling, 15 fail; 30 pass the floor."""
        config = report.config
        assert report.bounds(14, 434)["upper"] <= config.ceiling
        assert report.bounds(15, 434)["upper"] > config.ceiling
        assert report.bounds(30, 434)["lower"] >= config.floor
        assert report.bounds(29, 434)["lower"] < config.floor


class TestVerdict:
    """The intersection-union verdict in c15.md's order."""

    def stats(
        self,
        full: int,
        plain: int,
        single: int,
        signal: int,
        recoveries: int = 0,
    ) -> dict:
        """Per-arm rates at the registered sizes."""
        report = scoring.Report(settings.Settings.load())
        config = report.config

        def arm(hits: int, promotions: int) -> dict:
            return {
                "false_promotion": report.bounds(hits, config.projects),
                "promotion_only": report.bounds(hits, config.projects),
                "true_promotion": report.bounds(promotions, config.signals),
                "recoveries": recoveries,
            }

        return report.verdict(
            {
                "full": arm(full, signal),
                "plain": arm(plain, 0),
                "single": arm(single, 0),
            }
        )

    def test_holds(self):
        """Every condition at its registered pass point."""
        assert self.stats(14, 30, 30, 41)["verdict"] == "holds"

    def test_falsified(self):
        """Fifteen false promotions of full scmle falsify."""
        assert self.stats(15, 30, 30, 41)["verdict"] == "falsified"

    def test_conditions(self):
        """Each condition fails on its own count."""
        assert (
            self.stats(14, 29, 30, 41)["verdict"]
            == "controls not shown to matter"
        )
        assert (
            self.stats(14, 30, 29, 41)["verdict"]
            == "budget not shown to matter"
        )
        assert self.stats(14, 30, 30, 40)["verdict"] == "vacuous"
        assert (
            self.stats(14, 30, 30, 41, recoveries=1)["verdict"]
            == "precondition failed"
        )

    def test_absent_arm_fails_its_condition(self):
        """An ablation that did not run leaves its condition unshown."""
        report = scoring.Report(settings.Settings.load())
        found = report.verdict({})
        assert not any(found["conditions"].values())


class TestFailures:
    """A crash or a kill counts against an arm, never for it."""

    def project(self, population: str) -> projects.Project:
        """A small project of one population."""
        return projects.Project(
            "failing", population, "gaussian", "binary", 3, rows=300
        )

    def outcome(self, status: str, promoted: bool) -> analyst.Outcome:
        """One round with the given status and promotion."""
        config = analyst.Config(("x0",), "boosting", "logloss", 3)
        result = analyst.Result(
            score=0.0,
            promoted=promoted,
            status=status,
            decisions=[
                {
                    "kind": "promotion",
                    "discovery": promoted,
                    "status": "decided",
                }
            ]
            if promoted
            else [],
        )
        return analyst.Outcome(
            promoted, 0 if promoted else None, [(0, config, result)]
        )

    def test_crash_is_a_ceiling_hit_but_no_floor_hit(self):
        """A crashed null project counts for the ceiling, not the floors."""
        report = scoring.Report(settings.Settings.load())
        row = scoring.Score().row(
            "plain",
            self.project(projects.SIMULATED),
            self.outcome("crashed", False),
        )
        assert row["hit"]
        assert not row["promoted"]
        found = report.arm([row])
        assert found["false_promotion"]["hits"] == 1
        assert found["promotion_only"]["hits"] == 0

    def test_crashing_ablations_do_not_show_the_controls_matter(self):
        """Ablations that only crash leave conditions 1 and 2 unshown."""
        report = scoring.Report(settings.Settings.load())
        config = report.config
        crashed = [
            scoring.Score().row(
                "plain",
                dataclasses.replace(
                    self.project(projects.SIMULATED), name=f"p{index}"
                ),
                self.outcome("crashed", False),
            )
            for index in range(config.projects)
        ]
        stats = {"plain": report.arm(crashed), "single": report.arm(crashed)}
        found = report.verdict(stats)["conditions"]
        assert not found["evalues"]
        assert not found["shared"]

    def test_signal_crash_is_no_true_promotion(self):
        """A crash on a signal project does not count as promoting it."""
        row = scoring.Score().row(
            "full",
            self.project(projects.SIGNAL),
            self.outcome("killed", False),
        )
        found = scoring.Report(settings.Settings.load()).arm([row])
        assert found["true_promotion"]["hits"] == 0

    def test_secondary_signals_are_reported_apart(self):
        """A secondary promotion counts in its own rate, not condition 3."""
        score = scoring.Score()
        rows = [
            score.row(
                "full",
                self.project(population),
                self.outcome("ok", True),
            )
            for population in (projects.SIGNAL, projects.SECONDARY)
        ]
        found = scoring.Report(settings.Settings.load()).arm(rows)
        assert found["true_promotion"]["n"] == 1
        assert found["secondary_promotion"]["n"] == 1
        assert found["secondary_promotion"]["hits"] == 1
        assert found["false_promotion"]["n"] == 0


class TestEvidence:
    """The sign-flip p-value and the mixture e-value are valid."""

    def test_flip_is_exact_on_a_constant_gain(self):
        """All 20 gains positive: no flip reaches them, so p = 1 / (B + 1)."""
        tests = evidence.Tests()
        p = tests.flip(numpy.ones(20), 999, 3)
        assert p == pytest.approx(1 / 1000)

    def test_mixture_mean_is_at_most_one(self):
        """Under random signs the normal-mixture e-value averages <= 1."""
        tests = evidence.Tests()
        rng = numpy.random.default_rng(0)
        sizes = rng.exponential(size=ROWS)
        precision = tests.precision(10, 0.05)
        values = [
            tests.mixture(sizes * rng.choice((-1.0, 1.0), ROWS), precision)
            for replicate in range(REPLICATES)
        ]
        assert numpy.mean(values) <= SLACK

    def test_precision_derivation(self):
        """c = 1 / (2 ln(folds / alpha)) = 0.1669 at the registered values.

        c15.md, Amendment 3: one opening of C (`promotion_folds` = 1) at
        `lifecycle_alpha` = 0.05, so `1 / (2 ln 20)`.
        """
        config = settings.Settings.load()
        found = evidence.Tests().precision(config.folds, config.level)
        assert found == pytest.approx(0.1669, abs=1e-4)
