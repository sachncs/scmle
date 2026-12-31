"""Tests for the benchmark regression gate."""

import json

from benchmarks import check_regression

BASELINE = {
    "a": {"metric": "roc_auc", "bound": 0.9},
    "b": {"metric": "rmse", "bound": 10.0},
}


class TestBenchmarkGate:
    """The benchmark gate tests."""

    @staticmethod
    def record(name, metric, score, status="ok"):
        return {
            "name": name,
            "metric": metric,
            "test_score": score,
            "status": status,
        }

    def test_passes_when_every_bound_holds(self):
        results = [
            self.record("a", "roc_auc", 0.95),
            self.record("b", "rmse", 9.0),
        ]
        assert check_regression.violations(results, BASELINE) == []

    def test_direction_follows_the_metric(self):
        results = [
            self.record("a", "roc_auc", 0.85),
            self.record("b", "rmse", 12.0),
        ]
        problems = check_regression.violations(results, BASELINE)
        assert len(problems) == 2 and "breaches" in problems[0]
        assert (
            check_regression.violations(
                [
                    self.record("a", "roc_auc", 0.9),
                    self.record("b", "rmse", 10.0),
                ],
                BASELINE,
            )
            == []
        )

    def test_missing_failed_and_changed_metric_are_violations(self):
        results = [self.record("a", "roc_auc", 0.0, status="error")]
        problems = check_regression.violations(results, BASELINE)
        assert "run failed" in problems[0] and "no result" in problems[1]
        swapped = [
            self.record("a", "pr_auc", 0.99),
            self.record("b", "rmse", 1.0),
        ]
        assert (
            "metric changed"
            in check_regression.violations(swapped, BASELINE)[0]
        )

    def test_command_line_exit_codes(self, tmp_path, caplog):
        baseline = tmp_path / "baseline.json"
        baseline.write_text(json.dumps(BASELINE))
        good = tmp_path / "good.json"
        good.write_text(
            json.dumps(
                {
                    "results": [
                        self.record("a", "roc_auc", 0.95),
                        self.record("b", "rmse", 1.0),
                    ]
                }
            )
        )
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "results": [
                        self.record("a", "roc_auc", 0.5),
                        self.record("b", "rmse", 1.0),
                    ]
                }
            )
        )
        assert (
            check_regression.main([str(good), "--baseline", str(baseline)]) == 0
        )
        assert (
            check_regression.main([str(bad), "--baseline", str(baseline)]) == 1
        )
        assert "REGRESSION a" in caplog.text

    @staticmethod
    def repeated(name, metric, scores):
        return {
            "name": name,
            "metric": metric,
            "test_score": sum(scores) / len(scores),
            "test_scores": scores,
            "seeds": len(scores),
            "status": "ok",
        }

    def test_noise_around_the_bound_does_not_fail_repeated_runs(self):
        noisy = self.repeated("a", "roc_auc", [0.86, 0.95, 0.88, 0.96])

        assert check_regression.violations([noisy], {"a": BASELINE["a"]}) == []

    def test_a_whole_interval_beyond_the_bound_fails_repeated_runs(self):
        worse = self.repeated("a", "roc_auc", [0.80, 0.81, 0.79, 0.80])

        assert check_regression.violations([worse], {"a": BASELINE["a"]})

    def test_optional_resource_limits_are_release_gates(self):
        """Benchmark resource measurements can block a release independently."""
        baseline = {
            "a": {
                **BASELINE["a"],
                "max_seconds": 10.0,
                "max_peak_memory_gb": 2.0,
                "max_failure_rate": 0.0,
            }
        }
        good = self.record("a", "roc_auc", 0.95)
        good.update(seconds=9.0, peak_memory_gb=1.5, failure_rate=0.0)
        bad = self.record("a", "roc_auc", 0.95)
        bad.update(seconds=11.0, peak_memory_gb=2.5, failure_rate=0.2)

        assert check_regression.violations([good], baseline) == []
        problems = check_regression.violations([bad], baseline)
        assert any("runtime" in item for item in problems)
        assert any("peak memory" in item for item in problems)
        assert any("failure rate" in item for item in problems)

    def test_declared_resource_limit_fails_closed_without_measurement(self):
        """A declared resource gate cannot pass from an old incomplete record."""
        baseline = {"a": {**BASELINE["a"], "max_seconds": 10.0}}

        problems = check_regression.violations(
            [self.record("a", "roc_auc", 0.95)], baseline
        )

        assert problems == ["a: runtime evidence is missing"]
