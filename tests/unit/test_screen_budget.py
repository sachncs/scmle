"""The leakage screen is bounded by the declared time budget and loud."""

import dataclasses
import json

import numpy
import pandas
import pytest
import support

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
import scmle.data.validation.target
from scmle.pipeline import profiler

SMALL_BUDGET = 2
LARGE_BUDGET = 900
# A whole run needs more than a 2 s budget, so the run-level tests use a
# table whose screen (about 11 s predicted for 40 columns, 3 classes, 300
# rows) does not fit the 3 s share of a 20 s budget that a run fits in.
WIDE = 40
RUN_BUDGET = 20


class TestScreenBudget:
    """The screen budget tests."""

    @staticmethod
    def wide(seed=0, rows=300, columns=10, classes=3, leaky=False):
        """A table of noise columns, or of near copies of the class code.

        Only a column whose observed statistic is above its ceiling draws
        permutations (`mechanisms.Pending.sift`), so a table whose work exceeds a budget
        needs strong columns: `leaky` makes every column one.
        """
        rng = numpy.random.default_rng(seed)
        codes = rng.integers(0, classes, rows)
        shift = codes if leaky else numpy.zeros(rows)
        scale = 0.05 if leaky else 1.0
        frame = pandas.DataFrame(
            {
                f"x{i}": shift + rng.normal(scale=scale, size=rows)
                for i in range(columns)
            }
        )
        frame["y"] = [f"c{k}" for k in codes]
        return frame

    @staticmethod
    def run_screen(frame, budget):
        return vetting.Vetting.certified("y", "classification", 7).vet(
            frame,
            [c for c in frame.columns if c != "y"],
            time_budget_seconds=budget,
        )

    def test_the_share_is_a_fraction_of_the_budget_in_seconds(self):
        assert settings.Budget(seconds=None).share() is None
        assert settings.Budget(seconds=120).share() == pytest.approx(
            120 * settings.SCREEN_SHARE
        )
        assert settings.SCREEN_SHARE == 0.15

    def test_the_cost_of_a_scan_grows_with_its_rows(self):
        small = settings.Cost(rows=1000).scan("classification", 50_000)
        large = settings.Cost(rows=2000).scan("classification", 50_000)
        assert large - settings.SCAN_SECONDS == pytest.approx(
            2 * (small - settings.SCAN_SECONDS)
        )
        assert settings.Cost(rows=2000).scan("regression", 50_000) < large
        # The old cap let 0.15 B x 25,000 fits through whatever the rows; at
        # 2000 rows that work is predicted to take longer than the share.
        fits = int(60 * settings.SCREEN_SHARE * settings.FITS_PER_SECOND)
        assert settings.Cost(rows=2000).scan("classification", fits) > 60 * 0.15

    @staticmethod
    def demands(frame):
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=7)
        features = [c for c in frame.columns if c != "y"]
        real = planning.Scope(
            frame=frame,
            target="y",
            task="classification",
            cfg=cfg,
            names=features,
        ).measure()
        copy = plants.Plants(seed=7, continuous=False).table(frame, "y")
        names = [*features, *plants.DEFECTS]
        probe = planning.Scope(
            frame=copy, target="y", task="classification", cfg=cfg, names=names
        ).measure()
        return real, probe

    def test_measure_counts_the_work_the_scan_draws(self):
        frame = self.wide(classes=2, columns=6)
        real = self.demands(frame)[0]
        report = self.run_screen(frame, None)
        assert real.permutations == report.permutations
        assert real.family == report.family
        assert real.rows == report.rows

    def test_the_real_and_probe_scans_share_one_allowance(self):
        frame = self.wide(classes=2, columns=6)
        real, probe = self.demands(frame)
        total = real.seconds + probe.seconds
        assert total <= settings.Budget(seconds=LARGE_BUDGET).share()
        assert self.run_screen(frame, LARGE_BUDGET).probe
        squeezed = (real.seconds + probe.seconds / 2) / settings.SCREEN_SHARE
        partial = self.run_screen(frame, squeezed)
        assert partial.unchecked == () and partial.probe == {}
        assert any(note.startswith("probe not run") for note in partial.notes)
        alone = self.run_screen(frame, None)
        assert [(f.feature, f.p_value) for f in partial.findings] == [
            (f.feature, f.p_value) for f in alone.findings
        ]
        short = (real.seconds / 2) / settings.SCREEN_SHARE
        assert self.run_screen(frame, short).unchecked

    def test_a_declined_screen_runs_no_probe(self):
        declined = self.run_screen(self.wide(leaky=True), SMALL_BUDGET)
        assert declined.probe == {}
        assert not any("did not find the planted" in n for n in declined.notes)

    def test_a_wide_multiclass_table_is_declined_small_and_screened_large(self):
        frame = self.wide(leaky=True)
        declined = self.run_screen(frame, SMALL_BUDGET)
        assert declined.permutations == 0 and declined.findings == ()
        assert declined.unchecked == tuple(f"x{i}" for i in range(10))
        assert "NOT RUN for 10 columns" in declined.warning
        assert "work limit for a 2 s time budget" in declined.warning
        assert "unchecked, not clean" in declined.warning
        screened = self.run_screen(frame, LARGE_BUDGET)
        assert screened.permutations > 0 and screened.unchecked == ()
        assert screened.warning == ""
        again = self.run_screen(frame, LARGE_BUDGET)
        assert [f.significant for f in again.findings] == [
            f.significant for f in screened.findings
        ]
        assert again.encode() == screened.encode()

    def test_a_wide_table_without_a_strong_column_fits_a_small_budget(self):
        # Real wide tables (216 pixel or profile columns, ten classes) were
        # declined for work no column could use: a column below its ceiling
        # can never be a suspect, so it draws no permutations.
        frame = self.wide(columns=WIDE)
        report = self.run_screen(frame, RUN_BUDGET)
        assert report.unchecked == () and report.warning == ""
        drawn = [
            f for f in report.findings if f.mechanism != settings.DUPLICATION
        ]
        assert all(f.p_value == 1.0 and not f.complete for f in drawn)
        assert report.suspects == ()
        assert self.run_screen(
            self.wide(columns=WIDE, leaky=True), RUN_BUDGET
        ).unchecked

    def test_no_budget_means_no_cap_beyond_the_permutation_limit(self):
        assert self.run_screen(self.wide(columns=4), None).unchecked == ()

    def test_a_table_declined_for_too_many_permutations_is_loud(
        self, monkeypatch
    ):
        monkeypatch.setattr(scanner, "MAX_PERMUTATIONS", 300)
        report = self.run_screen(self.wide(leaky=True), None)
        assert report.unchecked and "permutation limit" in report.warning

    @staticmethod
    def profile_of(frame, budget):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            resources=tasks.Resources(budget=budget),
        )
        resolved = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame["y"]
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(frame, manifest, resolved)

    def test_the_profiler_passes_the_projects_budget_and_warns_first(self):
        result = self.profile_of(self.wide(leaky=True), SMALL_BUDGET)
        assert result.untested == tuple(f"x{i}" for i in range(10))
        assert result.risks[0] == result.admonition
        assert result.leakage["warning"] == result.admonition
        assert (
            self.profile_of(self.wide(leaky=True), LARGE_BUDGET).untested == ()
        )

    def test_an_incomplete_screen_is_in_summary_report_log_and_plan(
        self, tmp_path
    ):
        # Enforces docs/LEAKAGE.md:188 and docs/LEAKAGE.md:194.
        # Enforces website/src/learn/leakage.html:58.
        result = support.make_project(
            self.wide(columns=WIDE, leaky=True),
            "y",
            directory=tmp_path,
            budget=RUN_BUDGET,
        ).run()
        warning = result.profile.admonition
        assert warning.startswith("leakage screen NOT RUN for 40 columns")
        summary = result.summary()
        assert "PROVISIONAL: leakage screen incomplete" in summary
        assert summary.endswith("WARNING " + warning)
        page = (result.directory / "report.html").read_text()
        assert page.index("WARNING leakage screen NOT RUN") < page.index(
            "<h2>Leaderboard"
        )
        log = json.loads(
            (result.directory / "diagnostics" / "decision_log.json").read_text()
        )
        assert any(
            d["technique"] == "leakage_screen" and warning in d["reason"]
            for d in log["plan"]
        )
        assert f"WARNING: {warning}" in result.plan.summary()

    def test_block_refuses_an_unchecked_screen_and_warn_proceeds(
        self, tmp_path
    ):
        # Enforces docs/ARCHITECTURE.md:169.
        # Enforces docs/LEAKAGE.md:194.
        # Enforces website/src/learn/leakage.html:58.
        # Enforces website/src/pages/index.astro:149.
        with pytest.raises(errors.BlockedError, match="NOT RUN") as raised:
            support.make_project(
                self.wide(columns=WIDE, leaky=True),
                "y",
                directory=tmp_path,
                budget=RUN_BUDGET,
                leakage="block",
            ).run()
        assert raised.value.details["leakage"]["unchecked"]
        assert "'warn'" in str(raised.value)
        # Only the binary screen has a passing certificate, so a screened run
        # under `block` is a binary one (ERR-1).
        ok = support.make_project(
            self.wide(classes=2),
            "y",
            directory=tmp_path,
            budget=LARGE_BUDGET,
            leakage="block",
        ).run()
        assert "NOT RUN" not in ok.summary()
