"""Claim C3 evidence: simulation-based calibration of intervals and tests."""

import json
import pathlib
import re
from typing import Any

import numpy
import pytest
from scipy import stats
import sklearn

from benchmarks import acceptance
from benchmarks.evidence import calibration
from benchmarks.evidence.calibration import checks
from benchmarks.evidence.calibration import effects
from benchmarks.evidence.calibration import intervals
from benchmarks.evidence.calibration import resampling
from benchmarks.evidence.calibration import scenarios
from benchmarks.evidence.calibration import targets
from scmle.assurance.admissibility import leakage
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import bootstrap
from scmle.evaluation import conformal
from scmle.evaluation import coverage
from scmle.evaluation import metrics
from scmle.evaluation import ranking

ROOT = pathlib.Path(calibration.__file__).resolve().parents[3]


# Surfaces once listed in NOT_MEASURED, each now run by a scenario.
CALIBRATED = (
    "evaluation/bootstrap.py:Uncertainty.compute (mae, regression_rows)",
    "evaluation/bootstrap.py:Uncertainty.compute (r2, regression_rows)",
    "evaluation/bootstrap.py:Uncertainty.compute (log_loss, binary_rows)",
    "evaluation/bootstrap.py:Uncertainty.compute (accuracy, binary_rows)",
    "causal/identification/did.py:Panel.study",
    "causal/identification/did.py:Estimate.sensitivity",
    "causal/identification/rd.py:Cutoff.falsify",
    "parameter_estimation/hierarchical.py:Hierarchical.fit",
    "parameter_estimation/continuous.py:Continuous.fit",
    "evaluation/sequential/estimator.py:Estimator",
    "online_fdr/rules.py:Lond",
    "online_fdr/rules.py:Lord",
    "online_fdr/rules.py:Saffron",
    "monitoring/sequential_tests.py:Betting",
    "monitoring/sequential_tests.py:Mixture",
    "monitoring/sequential_tests.py:Confidence",
    "monitoring/sequential_tests.py:Comparison",
    "decision/anytime.py:Stream.bound",
    "admissibility/leakage/conditional.py:Conditional.condition",
    "admissibility/screen/fitting.py:Bootstrap.temper",
    "admissibility/screen/association.py:Recorded.dominance",
)


# Lag-one autocorrelation and variance of `resampling.series` on DRAWS rows.
# The sample autocorrelation of an AR(1) has standard error about
# sqrt((1 - PHI^2) / DRAWS) = 0.0019 and the sample variance about
# sqrt(2 (1 + PHI^2) / (1 - PHI^2) / DRAWS) = 0.0041; each tolerance is
# four of them, so a correct series fails with chance below 1e-4.
DRAWS = 200_000
LAG_TOLERANCE = 0.008
VARIANCE_TOLERANCE = 0.017


ROWS = (tasks.Task.BINARY, tasks.Task.MULTICLASS, tasks.Task.REGRESSION)


class TestEvidenceCalibration:
    """The evidence calibration tests."""

    @staticmethod
    def document(trials: dict[str, int] | None = None) -> dict[str, Any]:
        """A current document whose checks are all at their nominal rate."""
        level = calibration.level()
        stored = []
        for scenario in scenarios.SCENARIOS:
            count = (trials or {}).get(
                scenario.name, calibration.planned(scenario)
            )
            stored.append(
                {
                    "name": scenario.name,
                    "trials": count,
                    "checks": [
                        {"field": c.field, "state": "nominal"}
                        for c in scenario.checks
                    ],
                }
            )
        return {
            "code": calibration.digest(),
            "family": calibration.family(),
            "level": level,
            "scenarios": stored,
            "miscalibrated": [],
        }

    def test_scenario_names_are_unique_and_every_check_reads_its_own_field(
        self,
    ) -> None:
        names = [s.name for s in scenarios.SCENARIOS]
        assert len(names) == len(set(names))
        for scenario in scenarios.SCENARIOS:
            fields = [c.field for c in scenario.checks]
            assert len(fields) == len(set(fields))
            assert scenario.location.startswith("scmle/")
            assert ".py:" in scenario.location

    def test_the_named_product_surfaces_are_all_calibrated(self) -> None:
        # The clause names bootstrap, conformal, rd/did/causal intervals,
        # subgroup tests and the leakage permutation tests.
        locations = " ".join(
            [s.location for s in scenarios.SCENARIOS]
            + [c.location for s in scenarios.SCENARIOS for c in s.checks]
        )
        for part in (
            "evaluation/bootstrap.py:Uncertainty.compute",
            "evaluation/conformal.py:Regression.interval",
            "evaluation/conformal.py:Classification.sets",
            "evaluation/conformal.py:Regression.reweight",
            "evaluation/cv_plus.py:Ensemble.interval",
            "evaluation/confidence.py:Folds.bound",
            "causal/identification/rd.py:Estimate.fit",
            "causal/identification/did.py:Estimate.fit",
            "causal/identification/run/adjustment.py:Experiment",
            "causal/identification/run/strata.py:stratify",
            "parameter_estimation/estimate.py:Estimator.infer",
            "evaluation/coverage.py:Coverage.stratify",
            "evaluation/coverage.py:Coverage.undercovered",
            "admissibility/leakage/skill.py:Skill.probe",
            "admissibility/leakage/missingness.py:Missingness.test",
            "admissibility/screen/scanner.py:Scanner.screen",
            "causal/identification/aipw.py:Nuisances.estimate",
            "causal/identification/iv.py:Estimate.fit",
            "causal/identification/iv.py:Region.invert",
            "causal/identification/overid.py:Instruments.sargan",
            "causal/identification/overid.py:Instruments.hansen",
            "causal/identification/synth.py:estimate",
        ):
            assert part in locations, part

    def test_the_family_level_is_alpha_over_every_check(self) -> None:
        alpha = acceptance.load()["alpha"].value
        count = sum(len(s.checks) for s in scenarios.SCENARIOS)
        assert calibration.family() == count
        assert calibration.level() == pytest.approx(alpha / count)

    def test_a_rate_inside_its_exact_bounds_is_nominal(self) -> None:
        check = checks.Rate("covered", 0.9, -1)
        found = check.judge([1.0] * 90 + [0.0] * 10, 0.05)
        assert found["count"] == 90
        assert found["trials"] == 100
        assert found["rate"] == 0.9
        assert found["state"] == "nominal"
        assert found["kind"] == "coverage"
        low, high = stats.beta.ppf([0.025, 0.975], [90, 91], [11, 10])
        assert found["low"] == pytest.approx(low)
        assert found["high"] == pytest.approx(high)

    def test_undercoverage_is_liberal_and_overcoverage_conservative(
        self,
    ) -> None:
        check = checks.Rate("covered", 0.95, -1)
        assert check.judge([1.0] * 80 + [0.0] * 20, 0.05)["state"] == "liberal"
        assert check.judge([1.0] * 1000, 0.05)["state"] == "conservative"

    def test_oversize_is_liberal_and_undersize_conservative(self) -> None:
        check = checks.Rate("rejected", 0.05, 1)
        assert check.kind == "size"
        assert check.judge([1.0] * 20 + [0.0] * 80, 0.05)["state"] == "liberal"
        assert check.judge([0.0] * 1000, 0.05)["state"] == "conservative"

    def test_an_errored_trial_counts_against_the_product(self) -> None:
        covering = checks.Rate("covered", 0.9, -1)
        found = covering.judge([1.0] * 9 + [None], 0.05)
        assert (found["count"], found["errors"]) == (9, 1)
        size = checks.Rate("rejected", 0.05, 1)
        found = size.judge([0.0] * 9 + [None], 0.05)
        assert (found["count"], found["errors"]) == (1, 1)

    def test_ranks_fill_bins_and_a_lopsided_spread_is_nonuniform(self) -> None:
        check = checks.Uniform("rank")
        even = [(i + 0.5) / 1000 for i in range(1000)]
        found = check.judge(even, 0.05)
        assert found["bins"] == [100] * checks.BINS
        assert found["state"] == "nominal"
        assert found["kind"] == "rank"
        lopsided = [0.05] * 300 + even[:700]
        assert check.judge(lopsided, 0.05)["state"] == "nonuniform"
        assert check.judge([*even, None], 0.05)["state"] == "errored"

    def test_the_exact_power_matches_a_direct_sum(self) -> None:
        # Power of the two-sided Clopper-Pearson rule at n = 50, null 0.9,
        # truth 0.85, computed term by term from the product's own bound.
        trials, null, truth, level = 50, 0.9, 0.85, 0.05
        total = 0.0
        for k in range(trials + 1):
            low, high = coverage.Binomial(covered=k, rows=trials).interval(
                level=1 - level
            )
            if high < null or low > null:
                total += stats.binom.pmf(k, trials, truth)
        assert checks.chance(null, truth, trials, level) == pytest.approx(total)

    def test_the_planned_count_reaches_the_power_and_halving_it_does_not(
        self,
    ) -> None:
        power = acceptance.load()["power"].value
        level = calibration.level()
        for check in (
            checks.Rate("covered", 0.95, -1),
            checks.Rate("rejected", 0.05, 1),
        ):
            count = check.plan(level)
            truth = check.nominal + check.liberal * checks.DELTA
            assert checks.chance(check.nominal, truth, count, level) >= power
            assert (
                checks.chance(check.nominal, truth, count // 2, level) < power
            )
        rank = checks.Uniform("rank")
        share = 1 / checks.BINS
        count = rank.plan(level)
        truth, bin_level = share + checks.DELTA, level / checks.BINS
        assert checks.chance(share, truth, count, bin_level) >= power
        assert checks.chance(share, truth, count // 2, bin_level) < power

    def test_attained_conformal_coverage_is_the_finite_sample_rank(
        self,
    ) -> None:
        assert intervals.attained(199, 0.9) == 0.9
        assert intervals.attained(40, 0.9) == pytest.approx(37 / 41)
        assert intervals.attained(5, 0.9) == 1.0
        assert intervals.attained(0, 0.9) == 1.0

    def test_the_mondrian_nominal_is_the_class_size_mixture(self) -> None:
        total = 0.0
        for share in intervals.SHARES:
            for rows in range(intervals.CALIBRATION + 1):
                weight = stats.binom.pmf(rows, intervals.CALIBRATION, share)
                total += share * weight * intervals.attained(rows, 0.9)
        assert intervals.mondrian() == pytest.approx(total)
        assert 0.9 < intervals.mondrian() < 0.91

    def test_the_holm_nominal_is_the_chance_any_exact_test_rejects(
        self,
    ) -> None:
        rows, null, tests = 100, 0.9, 4
        cut = 0.05 / tests
        reject = sum(
            stats.binom.pmf(k, rows, null)
            for k in range(rows + 1)
            if stats.binom.cdf(k, rows, null) <= cut
        )
        assert intervals.holm(rows, null, tests) == pytest.approx(
            1 - (1 - reject) ** tests
        )

    def test_the_validation_truth_is_the_expected_ols_risk(self) -> None:
        # E[(y - x'b)^2] = sigma^2 (1 + p / (n - p - 1)) for Gaussian rows.
        rows = intervals.VALIDATION_ROWS * (intervals.FOLDS - 1)
        rows //= intervals.FOLDS
        expected = 1 + intervals.FEATURES / (rows - intervals.FEATURES - 1)
        assert intervals.risk() == pytest.approx(expected)

    @pytest.mark.parametrize(
        "name",
        [
            s.name
            for s in scenarios.SCENARIOS
            if not s.name.startswith("bootstrap.")
        ],
    )
    def test_every_scenario_draws_every_field_it_is_judged_on(
        self, name: str
    ) -> None:
        found = calibration.run(name, 0)
        assert "error" not in found, found
        scenario = calibration.lookup(name)
        for check in scenario.checks:
            value = found[check.field]
            assert 0.0 <= value <= 1.0
            if isinstance(check, checks.Rate):
                assert value in (0.0, 1.0)
            else:
                assert value < 1.0
        assert calibration.run(name, 0) == found

    def test_a_bootstrap_trial_runs_the_coverage_trial(self) -> None:
        before = sklearn.get_config()
        found = calibration.run("bootstrap.regression_rows", 0)
        assert set(found) == {"covered"}
        assert found["covered"] in (0.0, 1.0)
        # The bootstrap settings never leak into the next scenario's trial.
        assert sklearn.get_config() == before

    def test_a_typed_failure_is_recorded_not_raised(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail(rng: numpy.random.Generator) -> dict[str, float]:
            raise errors.InputError("too few rows")

        scenario = calibration.lookup("conformal.regression")
        broken = checks.Scenario(
            scenario.name, scenario.location, fail, scenario.checks
        )
        monkeypatch.setattr(scenarios, "SCENARIOS", (broken,))
        assert calibration.run(scenario.name, 0) == {
            "error": "InputError: too few rows"
        }

    def test_an_unknown_scenario_is_a_typed_error(self) -> None:
        with pytest.raises(errors.InputError, match="unknown scenario"):
            calibration.lookup("nothing")

    def test_measure_builds_a_document_from_a_few_trials(self) -> None:
        found = calibration.measure(
            trials=4, workers=1, names=("conformal.regression", "did.effect")
        )
        assert found["claim"] == "C3"
        assert found["family"] == calibration.family()
        assert [s["name"] for s in found["scenarios"]] == [
            "conformal.regression",
            "did.effect",
        ]
        for scenario in found["scenarios"]:
            assert scenario["trials"] == 4
            for check in scenario["checks"]:
                assert check["state"] in checks.STATES
        assert found["code"] == calibration.digest()
        json.dumps(found)

    def test_a_full_nominal_document_is_partial_while_surfaces_are_unmeasured(
        self,
    ) -> None:
        assert calibration.problems(self.document()) == []
        text, verdict = calibration.summary(self.document())
        assert verdict == "partial"
        total = calibration.family()
        left = len(scenarios.NOT_MEASURED)
        assert text == (
            f"{total}/{total} checks nominal; {left} product intervals and "
            "tests not measured"
        )

    def test_a_full_nominal_document_passes_once_nothing_is_unmeasured(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(scenarios, "NOT_MEASURED", ())
        text, verdict = calibration.summary(self.document())
        assert verdict == "pass"
        total = calibration.family()
        assert text == f"{total}/{total} checks nominal"

    def test_every_unmeasured_surface_names_an_existing_definition(
        self,
    ) -> None:
        assert scenarios.NOT_MEASURED
        for location, what in scenarios.NOT_MEASURED:
            assert what
            path, name = location.split(":")
            source = (ROOT / path).read_text(encoding="utf-8")
            *outer, inner = name.split(".")
            for part in (*outer, inner):
                pattern = rf"^\s*(def|class) {re.escape(part)}\b"
                assert re.search(pattern, source, re.MULTILINE), location

    def test_a_miscalibrated_check_fails_and_is_named(self) -> None:
        found = self.document()
        first = found["scenarios"][0]
        first["checks"][0]["state"] = "liberal"
        found["miscalibrated"] = [
            {
                "scenario": first["name"],
                "field": first["checks"][0]["field"],
                "state": "liberal",
                "location": "here",
            }
        ]
        text, verdict = calibration.summary(found)
        assert verdict == "fail"
        total = calibration.family()
        field = first["checks"][0]["field"]
        left = len(scenarios.NOT_MEASURED)
        assert text == (
            f"{total - 1}/{total} checks nominal; miscalibrated: "
            f"{first['name']}.{field} (liberal); {left} product intervals and "
            "tests not measured"
        )

    def test_too_few_trials_stale_code_or_a_missing_scenario_decide_nothing(
        self,
    ) -> None:
        name = scenarios.SCENARIOS[0].name
        few = self.document({name: 3})
        least = calibration.planned(scenarios.SCENARIOS[0])
        assert calibration.problems(few) == [
            f"calibration: {name} has 3 trials, fewer than the {least} planned"
        ]
        assert calibration.summary(few)[1] == "not measured"
        stale = self.document()
        stale["code"] = "old"
        assert "calibration: measured with other code" in calibration.problems(
            stale
        )
        missing = self.document()
        missing["scenarios"] = missing["scenarios"][1:]
        assert f"calibration: scenario {name} not measured" in (
            calibration.problems(missing)
        )

    def test_check_reports_a_missing_file(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(calibration, "PATH", tmp_path / "calibration.json")
        assert calibration.main(["--check"]) == 1
        assert "calibration.json is missing" in capsys.readouterr().out
        assert calibration.summary() == ("no measurement", "not measured")

    def test_every_check_reaches_the_power_at_its_scenario_planned_count(
        self,
    ) -> None:
        power = acceptance.load()["power"].value
        level = calibration.level()
        share = 1 / checks.BINS
        for scenario in scenarios.SCENARIOS:
            count = calibration.planned(scenario)
            for check in scenario.checks:
                if isinstance(check, checks.Rate):
                    truth = check.nominal + check.liberal * checks.DELTA
                    found = checks.chance(check.nominal, truth, count, level)
                else:
                    found = checks.chance(
                        share,
                        share + checks.DELTA,
                        count,
                        level / checks.BINS,
                    )
                assert found >= power, (scenario.name, check.field)
                assert check.chance(count, level) == found

    def test_a_field_a_trial_did_not_report_counts_against_the_product(
        self,
    ) -> None:
        scenario = checks.Scenario(
            "absent",
            "scmle/x.py:y",
            intervals.conform,
            (checks.Rate("rejected", 0.05, 1),),
        )
        found = calibration.tally(scenario, [{}, {"rejected": 0.0}])
        assert found["errors"] == 1
        assert found["messages"] == ["rejected not reported in 1 trials"]
        check = found["checks"][0]
        assert (check["absent"], check["errors"], check["count"]) == (1, 1, 1)
        refused = calibration.tally(
            scenario, [{"error": "InputError: no"}, {"rejected": 0.0}]
        )
        assert refused["errors"] == 1
        assert refused["messages"] == ["InputError: no"]
        assert refused["checks"][0]["absent"] == 0

    def test_a_placebo_rank_grid_fills_its_bins_evenly(self) -> None:
        # 1 - 16/20 rounds to 0.19999999999999996; it still belongs to bin 2.
        donors = effects.DONORS
        ranks = [checks.rank((1 + k) / (donors + 1)) for k in range(donors + 1)]
        found = checks.Uniform("rank").judge(ranks, 0.05)
        per = (donors + 1) // checks.BINS
        assert found["bins"] == [per] * checks.BINS

    def test_the_pool_gives_the_records_of_one_process(self) -> None:
        names = ("conformal.regression",)
        pooled = calibration.measure(trials=2, workers=2, names=names)
        alone = calibration.measure(trials=2, workers=1, names=names)
        assert pooled["scenarios"] == alone["scenarios"]

    def test_write_stores_the_document_and_check_reads_it(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(calibration, "PATH", tmp_path / "calibration.json")
        stored = self.document()

        def measure(**options: Any) -> dict[str, Any]:
            return stored

        monkeypatch.setattr(calibration, "measure", measure)
        assert calibration.main(["--write"]) == 0
        assert (
            json.loads(calibration.PATH.read_text(encoding="utf-8")) == stored
        )
        assert capsys.readouterr().out == (
            json.dumps(calibration.summary(stored)) + "\n"
        )
        assert calibration.problems() == []
        assert calibration.main(["--check"]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "ok": True,
            "problems": [],
        }

    def test_the_conformal_rank_grid_fills_whole_bins(self) -> None:
        # A discrete rank is uniform on n + 1 values; bins are exact only when
        # the grid divides into them.
        assert (intervals.CALIBRATION + 1) % checks.BINS == 0
        assert (leakage.CERTIFIED.permutations + 1) % checks.BINS == 0
        assert conformal.MIN_CALIBRATION_ROWS <= intervals.CALIBRATION

    def test_each_formerly_unmeasured_surface_has_a_scenario(self) -> None:
        locations = [s.location for s in scenarios.SCENARIOS] + [
            c.location for s in scenarios.SCENARIOS for c in s.checks
        ]
        unmeasured = [entry[0] for entry in scenarios.NOT_MEASURED]
        for part in CALIBRATED:
            assert any(part in location for location in locations), part
            if "bootstrap.py" in part:
                # The metrics of the other task types stay listed.
                continue
            assert not any(
                location.endswith(part) for location in unmeasured
            ), part

    def test_a_bound_promise_accepts_a_conservative_rate_only(self) -> None:
        bound = checks.Rate("rejected", 0.05, 1, exact=False)
        exact = checks.Rate("rejected", 0.05, 1)
        quiet = [0.0] * 1000
        found = bound.judge(quiet, 0.05)
        assert (found["state"], found["promise"]) == ("conservative", "bound")
        assert checks.accepted(found)
        assert not checks.accepted(exact.judge(quiet, 0.05))
        loud = bound.judge([1.0] * 20 + [0.0] * 80, 0.05)
        assert loud["state"] == "liberal"
        assert not checks.accepted(loud)

    def test_a_conservative_bound_passes_and_is_counted_apart(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(scenarios, "NOT_MEASURED", ())
        found = self.document()
        first = found["scenarios"][0]
        first["checks"][0].update(state="conservative", promise="bound")
        text, verdict = calibration.summary(found)
        assert verdict == "pass"
        total = calibration.family()
        assert text == (
            f"{total - 1}/{total} checks nominal, 1 conservative within its "
            "promised bound"
        )

    def test_the_package_modules_are_within_the_module_line_limit(self) -> None:
        limit = acceptance.load()["module_lines_max"].value
        folder = pathlib.Path(calibration.__file__).parent
        for path in sorted(folder.glob("*.py")):
            lines = len(path.read_text(encoding="utf-8").splitlines())
            assert lines <= limit, (path.name, lines)

    def test_every_bootstrap_metric_of_the_row_tasks_has_a_scenario(
        self,
    ) -> None:
        # Defaults run through `coverage.run` (bootstrap.<family>); every other
        # metric of the binary, multiclass and regression tasks has a world.
        measured = {
            (resampling.WORLDS[world].task, name)
            for world, name in resampling.METRICS
        }
        measured |= {
            (tasks.Task.BINARY, "roc_auc"),
            (tasks.Task.REGRESSION, "rmse"),
        }
        names = {s.name for s in scenarios.SCENARIOS}
        for world, name in resampling.METRICS:
            assert f"bootstrap.{world}.{name}" in names
        for task in (
            tasks.Task.BINARY,
            tasks.Task.MULTICLASS,
            tasks.Task.REGRESSION,
        ):
            for name, metric in metrics.CATALOG.metrics.items():
                if task in metric.tasks:
                    assert (task, name) in measured, (task, name)
        assert (tasks.Task.MULTICLASS, "log_loss") in measured

    @pytest.mark.parametrize("unit", ["rows", "groups", "blocks"])
    def test_every_row_task_metric_is_calibrated_under_every_unit(
        self,
        unit: str,
    ) -> None:
        measured = {
            (resampling.WORLDS[world].task, name)
            for world, name in resampling.METRICS
            if resampling.WORLDS[world].unit == unit
        } | {
            (resampling.WORLDS[world].task, name)
            for world, name in resampling.DEFAULTS
            if resampling.WORLDS[world].unit == unit
        }
        for metric in metrics.DEFAULT_METRICS:
            for task in ROWS:
                if task in metric.tasks:
                    assert (task, metric.name) in measured, (task, metric, unit)

    def test_every_task_has_a_bootstrap_world(self) -> None:
        assert scenarios.UNBOOTSTRAPPED == ()
        names = {s.name for s in scenarios.SCENARIOS}
        for metric in metrics.DEFAULT_METRICS:
            for task in metric.tasks:
                if task in ROWS:
                    continue
                assert f"bootstrap.{task.value}.{metric.name}" in names

    def test_not_measured_names_only_the_units_the_other_tasks_do_not_run(
        self,
    ) -> None:
        text = " ".join(entry[1] for entry in scenarios.NOT_MEASURED).lower()
        for gone in ("multiclass", "binary", "regression", "any metric but"):
            assert gone not in text, gone
        assert "ranking metrics under row or block resampling" in text
        assert "forecast metrics under row or group resampling" in text
        assert "survival metrics under group or block resampling" in text

    def test_the_autoregressive_series_is_stationary_at_its_correlation(
        self,
    ) -> None:
        rng = numpy.random.default_rng(11)
        values = resampling.series(rng, DRAWS, 1)[:, 0]
        lag = float(numpy.corrcoef(values[:-1], values[1:])[0, 1])
        assert lag == pytest.approx(resampling.PHI, abs=LAG_TOLERANCE)
        assert float(values.var()) == pytest.approx(1.0, abs=VARIANCE_TOLERANCE)
        assert abs(float(values[:1000].mean())) < 4 * 3 / numpy.sqrt(1000)

    @pytest.mark.parametrize(
        "name",
        [
            "bootstrap.multiclass_rows.log_loss",
            "bootstrap.temporal_regression.rmse",
        ],
    )
    def test_a_new_bootstrap_trial_reports_its_coverage(
        self, name: str
    ) -> None:
        before = sklearn.get_config()
        found = calibration.run(name, 0)
        assert set(found) == {"covered"}, found
        assert found["covered"] in (0.0, 1.0)
        assert sklearn.get_config() == before

    def test_a_temporal_trial_that_resamples_rows_stops_the_measurement(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def compute(self: Any, inputs: Any) -> dict[str, Any]:
            return {"ci_95": [0.0, 1.0], "resampling_unit": "rows"}

        monkeypatch.setattr(bootstrap.Uncertainty, "compute", compute)
        rng = numpy.random.default_rng(0)
        with pytest.raises(errors.BlockedError, match="blocks"):
            resampling.measure(rng, "temporal_regression", "rmse")


class TestLattice:
    """The randomized rank of a discrete test fills the rank bins evenly."""

    # Binomial counts of the density test under its null: a window of 60
    # rows (the RD world's bandwidth holds about this many) split at one
    # half. Twenty thousand trials give each of the `checks.BINS` bins an
    # expected 2000 ranks; a chi-square goodness-of-fit test on nine degrees
    # of freedom then rejects a uniform spread with chance 0.001 only, so
    # FLOOR is the p-value that would call the spread nonuniform by chance
    # once in a thousand runs.
    TOTAL = 60
    TRIALS = 20_000
    FLOOR = 0.001

    def ranks(self, randomized: bool) -> numpy.ndarray:
        """Ranks of the binomial test's p-value over the trials."""
        rng = numpy.random.default_rng(5)
        found = []
        for count in rng.binomial(self.TOTAL, 0.5, self.TRIALS):
            p = stats.binomtest(int(count), self.TOTAL, 0.5).pvalue
            if randomized:
                mass = checks.Lattice.binomial(int(count), self.TOTAL)
                found.append(checks.Lattice.rank(p, mass, rng.uniform()))
            else:
                found.append(checks.rank(p))
        return numpy.asarray(found)

    def spread(self, ranks: numpy.ndarray) -> float:
        """The chi-square p-value of the rank bin counts against uniform."""
        counts = numpy.histogram(ranks, bins=checks.BINS, range=(0, 1))[0]
        return float(stats.chisquare(counts).pvalue)

    def test_the_atom_is_the_mass_of_the_tied_counts(self) -> None:
        assert checks.Lattice.binomial(3, 10) == pytest.approx(
            2 * stats.binom.pmf(3, 10, 0.5)
        )
        assert checks.Lattice.binomial(5, 10) == pytest.approx(
            stats.binom.pmf(5, 10, 0.5)
        )

    def test_the_plain_rank_is_nonuniform_and_the_randomized_one_uniform(
        self,
    ) -> None:
        assert self.spread(self.ranks(False)) < self.FLOOR
        assert self.spread(self.ranks(True)) >= self.FLOOR

    def test_the_density_rank_is_in_range(self) -> None:
        records = effects.jump(numpy.random.default_rng(2))
        assert 0.0 <= records["density.rank"] < 1.0
        assert records["density.rejected"] in (0.0, 1.0)


class TestReciprocal:
    """MRR: a bound on its saturated world, exact on a sparse one."""

    # Rows per world drawn to locate its MRR: 1,000 queries, whose MRR has a
    # standard error under 0.01 on either world.
    ROWS = 1000 * targets.DOCUMENTS

    def rank(self, cuts: numpy.ndarray) -> float:
        """The fixed predictor's MRR on one large draw of a ranking world."""
        rng = numpy.random.default_rng(11)
        features, target = targets.simulate(
            tasks.Task.RANKING, rng, self.ROWS, cuts
        )
        model = targets.Predictor(tasks.Task.RANKING)
        return ranking.Reciprocal.measure(
            ranking.Queries(
                relevance=target.to_numpy(),
                scores=model.score(features),
                labels=features[targets.QUERY],
            )
        )

    def test_the_saturated_world_promises_a_bound_the_sparse_one_exact(self):
        found = {s.name: s.checks for s in scenarios.SCENARIOS}
        (graded,) = found["bootstrap.ranking.mrr"]
        (sparse,) = found["bootstrap.ranking.mrr.sparse"]
        assert isinstance(graded, checks.Rate) and not graded.exact
        assert isinstance(sparse, checks.Rate) and sparse.exact
        others = [
            check
            for name, judged in found.items()
            if name.startswith("bootstrap.ranking.")
            and not name.startswith("bootstrap.ranking.mrr")
            for check in judged
        ]
        assert others and all(c.exact for c in others)

    def test_only_the_sparse_world_leaves_mrr_off_its_bound(self):
        assert self.rank(targets.GRADES) > 0.98
        assert 0.75 < self.rank(targets.SPARSE) < 0.88
