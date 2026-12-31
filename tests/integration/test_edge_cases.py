"""Awkward but legitimate datasets must work or be refused clearly."""

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors


class TestEdgeCases:
    """The edge cases tests."""

    @staticmethod
    def base(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        frame["y"] = (frame.a + rng.normal(scale=0.5, size=rows) > 0).astype(
            int
        )
        return frame

    @staticmethod
    def run(frame, tmp_path, target="y", **kwargs):
        return support.make_project(
            frame, target, budget=300, directory=tmp_path, **kwargs
        ).run()

    @staticmethod
    def infer(result, frame, target="y"):
        features = frame.drop(columns=[target])
        predictions = result.bundle.predict(features)
        assert len(predictions) == len(features)
        return predictions

    def test_tiny_dataset(self, tmp_path):
        frame = self.base(60)
        result = self.run(frame, tmp_path, folds=3)
        self.infer(result, frame)

    def test_single_feature(self, tmp_path):
        frame = self.base()[["a", "y"]]
        self.infer(self.run(frame, tmp_path), frame)

    def test_all_missing_and_constant_columns_are_dropped(self, tmp_path):
        frame = self.base().assign(empty=numpy.nan, same=7)
        result = self.run(frame, tmp_path)
        dropped = result.profile.plan.dropped
        assert (
            dropped["empty"] == "missing >95%" and dropped["same"] == "constant"
        )
        self.infer(result, frame)

    def test_unicode_and_spaced_column_names(self, tmp_path):
        frame = self.base().rename(
            columns={"a": "año de ingreso", "b": "col with space"}
        )
        result = self.run(frame, tmp_path)
        assert "año de ingreso" in result.bundle.features
        self.infer(result, frame)

    def test_boolean_target_and_features(self, tmp_path):
        frame = self.base()
        frame["flag"] = frame.a > 0.2
        frame["y"] = frame["y"].astype(bool)
        result = self.run(frame, tmp_path)
        assert set(result.bundle.predict(frame.drop(columns="y"))) <= {
            False,
            True,
        }

    def test_pandas_nullable_and_string_dtypes(self, tmp_path):
        frame = self.base()
        frame["count"] = pandas.array(
            numpy.arange(len(frame)) % 7, dtype="Int64"
        )
        frame.loc[::9, "count"] = pandas.NA
        frame["label"] = pandas.array(
            numpy.where(frame.a > 0, "p", "q"), dtype="string"
        )
        frame["ok"] = pandas.array(frame.b > 0, dtype="boolean")
        result = self.run(frame, tmp_path)
        self.infer(result, frame)

    def test_categorical_dtype_column(self, tmp_path):
        frame = self.base()
        frame["segment"] = pandas.Categorical(
            numpy.where(frame.a > 0, "hi", "lo")
        )
        self.infer(self.run(frame, tmp_path), frame)

    def test_very_high_cardinality_categorical(self, tmp_path):
        rng = numpy.random.default_rng(1)
        frame = self.base(400)
        frame["code"] = rng.choice([f"c{i}" for i in range(150)], 400)
        result = self.run(frame, tmp_path)
        self.infer(result, frame)

    def test_infinite_values_are_treated_as_missing(self, tmp_path):
        frame = self.base()
        frame.loc[::17, "a"] = numpy.inf
        frame.loc[::23, "b"] = -numpy.inf
        result = self.run(frame, tmp_path)
        self.infer(result, frame)
        notes = [q for q in result.profile.quality if "infinite" in q]
        assert len(notes) == 2 and "treated as missing" in notes[0]
        assert numpy.isfinite(
            result.bundle.predict_proba(frame.drop(columns="y"))
        ).all()

    def test_duplicate_rows_and_conflicting_labels(self, tmp_path):
        frame = pandas.concat(
            [self.base(120), self.base(120)], ignore_index=True
        )
        frame.loc[:20, "y"] = 1 - frame.loc[:20, "y"]
        result = self.run(frame, tmp_path)
        assert any("duplicate" in q for q in result.profile.quality)

    def test_wide_dataset_with_few_rows(self, tmp_path):
        rng = numpy.random.default_rng(2)
        frame = pandas.DataFrame(
            rng.normal(size=(150, 200)), columns=[f"f{i}" for i in range(200)]
        )
        frame["y"] = (frame.f0 + frame.f1 > 0).astype(int)
        result = self.run(frame, tmp_path)
        self.infer(result, frame)

    def test_datetime_feature_becomes_date_parts_and_inference_needs_the_raw_column(
        self,
        tmp_path,
    ):
        frame = self.base().assign(
            when=pandas.date_range("2024-01-01", periods=200, freq="D")
        )
        result = self.run(frame, tmp_path)
        plan = result.profile.plan
        assert "when" in plan.extras
        assert {"when__month", "when__dayofweek"} <= set(plan.numeric)
        self.infer(result, frame)

    def test_rare_class_is_blocked_or_reduced_clearly(self, tmp_path):
        frame = self.base(300)
        frame["y"] = numpy.where(
            numpy.arange(300) < 2, "rare", numpy.where(frame.a > 0, "x", "z")
        )
        blocked = None
        result = None
        try:
            result = self.run(frame, tmp_path, task="classification")
        except errors.BlockedError as error:
            blocked = error
        if blocked is not None:
            assert "class" in str(blocked)
        else:
            self.infer(result, frame)

    def test_regression_with_outliers_and_nans(self, tmp_path):
        frame = self.base()
        frame["y"] = frame.a * 3
        frame.loc[::31, "y"] = 1e6
        frame.loc[::13, "b"] = numpy.nan
        result = self.run(frame, tmp_path, task="regression")
        self.infer(result, frame)

    def test_numeric_strings_in_object_columns(self, tmp_path):
        frame = self.base().assign(code=lambda f: (f.index % 5).astype(str))
        self.infer(self.run(frame, tmp_path), frame)

    def test_target_named_like_a_feature_prefix(self, tmp_path):
        frame = (
            self.base()
            .rename(columns={"y": "outcome"})
            .assign(outcome_date_id=lambda f: f.index)
        )
        result = self.run(frame, tmp_path, target="outcome")
        self.infer(result, frame, "outcome")

    def test_shuffled_columns_at_inference(self, tmp_path):
        frame = self.base()
        result = self.run(frame, tmp_path)
        features = frame.drop(columns="y")[["b", "a"]]
        numpy.testing.assert_array_equal(
            result.bundle.predict(features),
            result.bundle.predict(frame.drop(columns="y")),
        )

    def test_dataset_with_index_not_starting_at_zero(self, tmp_path):
        frame = self.base()
        frame.index = frame.index + 1000
        self.infer(self.run(frame, tmp_path), frame)

    def test_degenerate_targets_block_the_run_with_a_clear_reason(
        self, tmp_path
    ):
        features = self.base().drop(columns="y")
        rows = len(features)
        cases = {
            "single": features.assign(y="only"),
            "identifier": features.assign(y=[f"id{i}" for i in range(rows)]),
            "constant": features.assign(y=1.0),
        }
        reasons = {
            "single": "nothing to learn",
            "identifier": "identifier or free text",
            "constant": "nothing to learn",
        }
        for name, frame in cases.items():
            with pytest.raises(errors.BlockedError, match=reasons[name]):
                self.run(frame, tmp_path / name)
