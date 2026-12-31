"""Tests for the typed project specification."""

import pydantic
import pytest

from scmle.contracts import tasks


class TestTasks:
    """The tasks tests."""

    @staticmethod
    def make_spec(data_overrides=None, **kwargs):
        data = tasks.Dataset(uri="x.csv", target="y", **(data_overrides or {}))
        return tasks.Config(data=data, **kwargs)

    def test_hash_is_stable_and_sensitive(self):
        assert self.make_spec().digest() == self.make_spec().digest()
        assert self.make_spec().digest() != self.make_spec(metric="r2").digest()

    def test_json_roundtrip(self):
        spec = self.make_spec(task="classification", metric="roc_auc")
        assert tasks.Config.model_validate_json(spec.model_dump_json()) == spec

    def test_group_strategy_requires_group_column(self):
        validation = tasks.Validation(strategy="group")
        with pytest.raises(pydantic.ValidationError, match=r"data\.group"):
            self.make_spec(validation=validation)

    def test_temporal_strategy_requires_time_column(self):
        validation = tasks.Validation(strategy="temporal")
        with pytest.raises(pydantic.ValidationError, match=r"data\.time"):
            self.make_spec(validation=validation)

    def test_stratified_regression_rejected(self):
        validation = tasks.Validation(strategy="stratified")
        with pytest.raises(pydantic.ValidationError):
            self.make_spec(task="regression", validation=validation)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"group": "y"},
            {"time": "y"},
            {"identifiers": ["y"]},
            {"excluded": ["y"]},
        ],
    )
    def test_target_cannot_play_another_role(self, overrides):
        with pytest.raises(pydantic.ValidationError):
            self.make_spec(overrides)

    def test_unknown_fields_rejected(self):
        payload = {"data": {"uri": "a", "target": "y"}, "bogus": 1}
        with pytest.raises(pydantic.ValidationError):
            tasks.Config.model_validate(payload)

    def test_spec_is_immutable(self):
        with pytest.raises(pydantic.ValidationError):
            self.make_spec().metric = "r2"

    def test_task_type_classification_flag(self):
        assert tasks.Task.BINARY.classification
        assert not tasks.Task.REGRESSION.classification
