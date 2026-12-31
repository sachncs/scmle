"""Tests for task resolution and dataset profiling."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import tabular
import scmle.data.validation.target
from scmle.pipeline import profiler


class TestProfiling:
    """The profiling tests."""

    @staticmethod
    def make_spec(task="auto", **data_overrides):
        data = tasks.Dataset(uri="m", target="y", **data_overrides)
        return tasks.Config(data=data, task=task)

    @staticmethod
    def profile(frame, task="auto", **data_overrides):
        spec = TestProfiling.make_spec(task, **data_overrides)
        resolved = scmle.data.validation.target.Resolver.choose(spec).resolve(
            frame["y"]
        )
        manifest = tabular.Snapshot(frame=frame).manifest("y")
        result = profiler.Profiler(spec).profile(frame, manifest, resolved)
        return resolved, result

    @pytest.fixture
    def classification_frame(self):
        rng = numpy.random.default_rng(0)
        rows = 300
        return pandas.DataFrame(
            {
                "num": rng.normal(size=rows),
                "cat": rng.choice(list("abc"), rows),
                "const": 1,
                "uid": [f"u{i}" for i in range(rows)],
                "y": rng.integers(0, 2, rows),
            }
        )

    @staticmethod
    def resolve(frame, task="auto"):
        return scmle.data.validation.target.Resolver.choose(
            TestProfiling.make_spec(task)
        ).resolve(frame["y"])

    def test_task_resolution(self, classification_frame):
        frame = classification_frame
        assert self.resolve(frame) is tasks.Task.BINARY
        assert self.resolve(frame, "classification") is tasks.Task.BINARY
        multi = frame.assign(y=numpy.arange(len(frame)) % 4)
        assert self.resolve(multi, "classification") is tasks.Task.MULTICLASS
        continuous = frame.assign(
            y=numpy.random.default_rng(1).normal(size=len(frame))
        )
        assert self.resolve(continuous) is tasks.Task.REGRESSION
        strings = frame.assign(y=numpy.where(frame.y == 1, "yes", "no"))
        assert self.resolve(strings) is tasks.Task.BINARY

    def test_ambiguous_integer_target_blocks(self, classification_frame):
        # Enforces README.md:151.
        # Enforces website/src/pages/index.astro:326.
        # Enforces website/src/pages/docs/architecture.astro:48.
        ambiguous = classification_frame.assign(
            y=numpy.arange(len(classification_frame)) % 5
        )
        with pytest.raises(errors.BlockedError, match="ambiguous"):
            self.resolve(ambiguous)

    def test_explicit_requests_must_match_data(self, classification_frame):
        with pytest.raises(errors.BlockedError):
            self.resolve(classification_frame, "multiclass_classification")
        two_class = classification_frame.assign(y=numpy.arange(300) % 3)
        with pytest.raises(errors.BlockedError):
            self.resolve(two_class, "binary_classification")
        text = classification_frame.assign(
            y=numpy.where(numpy.arange(300) % 2, "a", "b")
        )
        with pytest.raises(errors.BlockedError):
            self.resolve(text, "regression")
        with pytest.raises(errors.BlockedError):
            self.resolve(classification_frame.assign(y=1), "classification")

    def test_feature_plan_drops_constant_and_id_like(
        self, classification_frame
    ):
        result = self.profile(classification_frame)[1]
        plan = result.plan
        assert plan.numeric == ("num",) and plan.categorical == ("cat",)
        assert plan.dropped["const"] == "constant"
        assert "id-like" in plan.dropped["uid"]

    def test_roles_are_excluded_from_features(self, classification_frame):
        frame = classification_frame.assign(
            grp=numpy.arange(300) % 30, rid=range(300)
        )
        result = self.profile(frame, group="grp", identifiers=["rid"])[1]
        dropped = result.plan.dropped
        assert "splitting" in dropped["grp"] and dropped["rid"] == "id column"
        assert "grp" not in result.plan.features

    def test_missing_configured_column(self, classification_frame):
        with pytest.raises(errors.DataError, match="not found"):
            self.profile(classification_frame, excluded=["ghost"])

    def test_leaky_feature_flagged(self, classification_frame):
        # Enforces docs/ARTIFACTS.md:37.
        # Enforces website/src/pages/docs/artifacts.astro:15.
        leaky = classification_frame.assign(
            leak=classification_frame["y"] * 10 + 1
        )
        result = self.profile(leaky)[1]
        assert any("'leak'" in finding for finding in result.risks)
        assert not any("'num'" in finding for finding in result.risks)
        assert result.statistics["leak"]["target_association"] >= 0.98
        screen = result.leakage
        assert screen["suspects"] == ["leak"]
        assert screen["blocking"] == ["leak"]
        assert screen["rule"] == "benjamini-yekutieli"
        (found,) = [f for f in screen["findings"] if f["suspect"]]
        assert found["adjusted_p"] <= screen["alpha"]
        assert found["lower_bound"] > screen["ceilings"]["skill"]
        assert result.blockers == ("leak",)
        assert "leakage" in result.encode()

    def test_clean_table_has_an_empty_screen_result(self, classification_frame):
        result = self.profile(classification_frame)[1]
        assert result.leakage["suspects"] == []
        assert result.leakage["blocking"] == []
        assert result.blockers == ()
        assert not result.risks

    def test_a_strong_legitimate_predictor_is_not_a_leakage_risk(self):
        rng = numpy.random.default_rng(3)
        rows = 600
        y = rng.integers(0, 2, rows)
        frame = pandas.DataFrame(
            {"strong": y + rng.normal(scale=0.8, size=rows), "y": y}
        )
        result = self.profile(frame)[1]
        assert not any("leakage" in r for r in result.risks)
        screen = result.leakage
        # The column was tested (it is in the family, none is unchecked), but its
        # skill is below the ceiling, so `sift` spends no permutations on it and
        # it is neither significant nor suspect, and no finding is written.
        assert screen["family"] >= 1 and screen["unchecked"] == []
        assert screen["suspects"] == [] and screen["blocking"] == []
        assert screen["findings"] == []

    def test_the_screen_uses_groups_and_the_time_order(
        self, classification_frame
    ):
        frame = classification_frame.assign(
            leak=classification_frame["y"] + 0.0,
            grp=numpy.arange(300) % 30,
            when=numpy.arange(300)[::-1],
        )
        grouped = self.profile(frame, group="grp")[1]
        timed = self.profile(frame, time="when")[1]
        assert grouped.leakage["suspects"] == ["leak"]
        assert timed.leakage["suspects"] == ["leak"]

    def test_the_screen_is_skipped_for_a_non_numeric_non_class_target(self):
        frame = pandas.DataFrame({"a": range(120), "y": ["x"] * 120})
        spec = self.make_spec("auto")
        report = profiler.Profiler(spec).screen(
            frame, ["a"], tasks.Task.MULTILABEL
        )
        assert report is None

    def test_missing_target_blocks(self, classification_frame):
        broken = classification_frame.copy()
        broken.loc[0, "y"] = numpy.nan
        with pytest.raises(errors.BlockedError, match="missing"):
            self.profile(broken)

    def test_no_usable_features_blocks(self):
        frame = pandas.DataFrame({"c": 1, "y": [0, 1] * 20})
        with pytest.raises(errors.BlockedError, match="no usable"):
            self.profile(frame)

    def test_imbalance_and_duplicates(self, classification_frame):
        frame = classification_frame
        skewed = pandas.concat(
            [frame[frame.y == 0], frame[frame.y == 1].head(5)]
        )
        result = self.profile(skewed)[1]
        assert any("imbalance" in r for r in result.risks)
        duplicated = pandas.concat([frame, frame.head(5)])
        result = self.profile(duplicated)[1]
        assert any("duplicate" in q for q in result.quality)

    def test_regression_target_summary(self):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame({"x": rng.normal(size=100)})
        frame["y"] = frame.x * 2
        task, result = self.profile(frame)
        assert task is tasks.Task.REGRESSION
        assert {"mean", "std", "skew"} <= set(result.summary)
        assert any("'x'" in r for r in result.risks)

    def test_profile_serializes(self, classification_frame):
        result = self.profile(classification_frame)[1]
        payload = result.encode()
        assert payload["plan"]["numeric"] == ["num"]

    def test_outcome_dependent_recording_is_reported_as_possible_leakage(self):
        rng = numpy.random.default_rng(4)
        rows = 400
        frame = pandas.DataFrame({"signal": rng.normal(size=rows)})
        frame["y"] = rng.integers(0, 2, rows)
        frame["discharge_code"] = numpy.where(
            frame.y == 1, rng.integers(1, 5, rows), numpy.nan
        )
        result = self.profile(frame)[1]
        assert any(
            "'discharge_code'" in finding and "recorded" in finding
            for finding in result.risks
        )
        assert (
            result.statistics["discharge_code"]["missingness_association"]
            >= 0.9
        )
        assert result.statistics["signal"]["missingness_association"] == 0.0

    def test_features_unavailable_at_prediction_time_are_excluded_with_a_reason(
        self,
        classification_frame,
    ):
        frame = classification_frame.assign(
            refund_issued=lambda f: f["y"] * 3.0
        )
        result = self.profile(frame, unavailable=["refund_issued"])[1]
        reason = result.plan.dropped["refund_issued"]
        assert "not available at prediction time" in reason
        assert "refund_issued" not in result.plan.features

    def test_target_cannot_be_declared_unavailable(self):
        with pytest.raises(Exception, match="unavailable"):
            self.make_spec(unavailable=["y"])

    def test_datetime_columns_become_calendar_and_trend_features(self):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "signed_up": pandas.date_range(
                    "2022-01-01", periods=400, freq="40h"
                ),
                "constant_day": pandas.Timestamp("2024-03-04"),
                "x": rng.normal(size=400),
                "y": rng.integers(0, 2, 400),
            }
        )
        spec = tasks.Config(data=tasks.Dataset(uri="m", target="y"))
        manifest = tabular.Snapshot(frame=frame).manifest("y")

        profile = profiler.Profiler(spec).profile(
            frame, manifest, tasks.Task.BINARY
        )

        plan = profile.plan
        names = {n.name for n in plan.derived}
        assert {
            "signed_up__year",
            "signed_up__month",
            "signed_up__dayofweek",
            "signed_up__hour",
            "signed_up__timestamp",
        } <= names
        assert not any(
            n.startswith("constant_day__") and "year" in n for n in names
        )
        assert "signed_up" in plan.extras and "signed_up" not in plan.features
        assert set(names) <= set(plan.numeric)
