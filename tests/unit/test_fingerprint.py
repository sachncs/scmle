"""Tests for the dataset fingerprint dimensions."""

import numpy
import pandas
import pytest

from scmle.contracts import tasks
from scmle.contracts.data import profiles
from scmle.data.readers import tabular
from scmle.data.validation import columns
from scmle.pipeline import fingerprint
from scmle.pipeline import profiler


class Tables:
    """Fingerprints of plain numeric tables."""

    @staticmethod
    def fingerprint(frame, numeric):
        """The fingerprint of `frame` whose numeric features are `numeric`."""
        return fingerprint.Fingerprint(
            frame=frame,
            spec=tasks.Config(data=tasks.Dataset(uri="m", target="y")),
            task=tasks.Task.BINARY,
            plan=profiles.Blueprint(numeric=numeric, categorical=()),
        )


class TestFingerprint:
    """The fingerprint tests."""

    @staticmethod
    def profile_of(frame, task=tasks.Task.BINARY, **data_overrides):
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data_overrides)
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        return profiler.Profiler(spec).profile(frame, manifest, task, 0.25)

    def test_entropy_of_known_distributions(self):
        assert columns.Categorical.entropy(
            pandas.Series(["a", "b"] * 50)
        ) == pytest.approx(1.0)
        assert columns.Categorical.entropy(
            pandas.Series(["a"] * 10)
        ) == pytest.approx(0.0)
        assert columns.Categorical.entropy(
            pandas.Series(list("abcd") * 5)
        ) == pytest.approx(2.0)
        assert (
            columns.Categorical.entropy(pandas.Series([], dtype=object)) == 0.0
        )

    def test_outlier_rate_uses_tukey_fences(self):
        values = pandas.Series([*range(1, 101), 10_000.0, -10_000.0])
        assert columns.Quantitative.rate(values) == pytest.approx(2 / 102)
        assert columns.Quantitative.rate(pandas.Series([5.0] * 20)) == 0.0
        assert columns.Quantitative.rate(pandas.Series([1.0, 2.0])) == 0.0

    def test_redundant_pairs_detects_near_duplicates_only(self):
        rng = numpy.random.default_rng(0)
        base = rng.normal(size=500)
        frame = pandas.DataFrame(
            {
                "a": base,
                "b": base * 3 + rng.normal(scale=0.01, size=500),
                "c": rng.normal(size=500),
            }
        )
        pairs = Tables.fingerprint(frame, ("a", "b", "c")).redundant()
        assert [(p["a"], p["b"]) for p in pairs] == [("a", "b")]
        assert pairs[0]["correlation"] > 0.99
        assert Tables.fingerprint(frame, ("a",)).redundant() == []

    def test_order_drift_flags_trending_data_not_stationary_data(self):
        rng = numpy.random.default_rng(1)
        stationary = pandas.DataFrame({"x": rng.normal(size=600)})
        trending = pandas.DataFrame(
            {"x": rng.normal(size=600) + numpy.linspace(0, 6, 600)}
        )
        assert Tables.fingerprint(stationary, ("x",)).ordering() < 0.1
        assert Tables.fingerprint(trending, ("x",)).ordering() > 0.25
        assert Tables.fingerprint(stationary.head(40), ("x",)).ordering() == 0.0

    @staticmethod
    def frame_with_everything(rows=600):
        rng = numpy.random.default_rng(2)
        frame = pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "twin": 0.0,
                "cat": rng.choice(["a", "b", "c", "d"], rows),
                "grp": rng.integers(0, 30, rows),
                "when": pandas.date_range("2024-01-01", periods=rows, freq="h"),
            }
        )
        frame["twin"] = frame["num"] * 2
        frame.loc[::10, "num"] = numpy.nan
        frame["y"] = (rng.random(rows) < 0.2).astype(int)
        return pandas.concat([frame, frame.head(30)], ignore_index=True)

    def test_fingerprint_covers_every_dimension(self):
        result = self.profile_of(
            self.frame_with_everything(), group="grp", time="when"
        ).overview
        assert set(result) == {
            "shape",
            "types",
            "missingness",
            "target",
            "features",
            "relationships",
            "ml_difficulty",
            "structure",
            "quality",
            "operational",
            "risk",
        }
        assert (
            result["shape"]["rows"] == 630
            and result["shape"]["effective_samples"] == 600
        )
        assert (
            result["types"]["datetime"] == 1
            and result["types"]["categorical"] == 1
        )
        assert result["missingness"]["columns_with_missing"] == 1
        assert (
            result["target"]["imbalance_ratio"] > 2
            and result["target"]["entropy_bits"] < 1
        )
        assert result["features"]["max_cardinality"] == 4
        assert result["features"][
            "mean_categorical_entropy_bits"
        ] == pytest.approx(2.0, abs=0.05)
        assert [
            (p["a"], p["b"])
            for p in result["relationships"]["redundant_numeric_pairs"]
        ] == [("num", "twin")]
        assert result["structure"]["groups"]["n_groups"] == 30
        assert (
            result["structure"]["time"]["monotonic"] is False
        )  # duplicates appended last
        assert result["quality"]["duplicate_rows"] == 30
        assert (
            result["operational"]["read_seconds"] == 0.25
            and result["operational"]["memory_mb"] > 0
        )
        assert result["risk"]["order_drift_psi"] >= 0.0

    def test_regression_target_fingerprint(self):
        rng = numpy.random.default_rng(3)
        frame = pandas.DataFrame({"x": rng.normal(size=300)})
        frame["y"] = numpy.exp(frame.x * 2)
        result = self.profile_of(frame, tasks.Task.REGRESSION).overview
        assert (
            result["target"]["skew"] > 1
            and result["target"]["outlier_rate"] > 0
        )
        assert "structure" in result and result["structure"] == {}

    def test_profile_serializes_the_fingerprint(self):
        payload = self.profile_of(self.frame_with_everything()).encode()
        assert payload["statistics"]["shape"]["columns"] == 6
        assert payload["columns"]["num"]["outlier_rate"] >= 0

    def test_ml_difficulty_reports_baselines_and_headroom(self):
        rng = numpy.random.default_rng(0)
        rows = 800
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        frame["y"] = (frame.a * frame.b > 0).astype(int)  # purely non-linear
        stats = self.profile_of(frame).overview["ml_difficulty"]
        assert stats["available"] and stats["metric"] == "roc_auc"
        assert stats["constant_baseline"] == pytest.approx(0.5, abs=0.02)
        assert stats["linear_baseline"] < 0.6  # a line cannot separate XOR
        assert stats["nonlinearity_gain"] > 0.3  # trees can
        assert stats["separability"] == stats["linear_baseline"]

    def test_ml_difficulty_fails_closed_when_scores_are_all_undefined(
        self,
        monkeypatch,
    ):
        """An undefined baseline is reported instead of becoming NaN."""
        frame = pandas.DataFrame({"x": range(30), "y": [0, 1] * 15})

        def undefined_scores(*args, **kwargs):
            del args, kwargs
            return numpy.array([numpy.nan, numpy.nan])

        monkeypatch.setattr(
            fingerprint.model_selection, "cross_val_score", undefined_scores
        )
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        task = tasks.Task.BINARY
        plan = profiler.Profiler(spec).profile(frame, manifest, task, 0.25).plan

        result = fingerprint.Fingerprint(
            frame=frame, spec=spec, task=task, plan=plan
        ).gauge()

        assert result == {
            "available": False,
            "reason": "constant baseline produced no finite scores",
        }

    def test_missingness_patterns_types_and_scale_are_described(self):
        rng = numpy.random.default_rng(1)
        rows = 600
        frame = pandas.DataFrame(
            {
                "small": rng.normal(size=rows),
                "huge": rng.normal(size=rows) * 1e6,
                "other": rng.normal(size=rows),
                "note": [
                    f"free text comment number {i} " * 3 for i in range(rows)
                ],
            }
        )
        blank = numpy.arange(rows) % 7 == 0
        frame.loc[blank, ["small", "other"]] = (
            numpy.nan
        )  # they go missing together
        frame["y"] = (rng.random(rows) < 0.5).astype(int)
        result = self.profile_of(frame).overview
        patterns = result["missingness"]["patterns"]
        assert patterns["pattern_count"] == 2
        assert patterns["co_missing"] == 1
        assert patterns["top_pattern_share"] == pytest.approx(
            blank.mean(), abs=0.01
        )
        assert result["types"]["text_like"] == 1
        assert result["features"]["scale_orders_of_magnitude"] > 5
