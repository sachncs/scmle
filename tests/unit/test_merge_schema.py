"""The model schema keeps a rare training level as a token, not by name."""

import types

import pandas

from scmle.artifacts.bundle import model
from scmle.contracts import artifacts
from scmle.contracts import data
from scmle.inference import validation

PLAN = data.Blueprint(numeric=("num",), categorical=("cat",))


class TestMergeSchema:
    """The merge schema tests."""

    @staticmethod
    def features():
        common = ["a"] * 20 + ["b"] * 20
        return pandas.DataFrame(
            {"num": range(len(common) + 1), "cat": [*common, "secret"]}
        )

    @staticmethod
    def schema():
        pipeline = types.SimpleNamespace(classes_=[0, 1])
        return model.Training(
            plan=PLAN,
            features=TestMergeSchema.features(),
            target="y",
            task="binary",
        ).describe(pipeline)

    def test_a_rare_level_is_stored_as_its_token(self):
        found = self.schema()
        stored = found.categories["cat"]
        assert "secret" not in stored
        assert stored[:2] == ["a", "b"]
        assert stored[2].startswith(artifacts.MARK)
        assert found.salt
        assert found.admits("cat", "secret")
        assert not found.admits("cat", "never")

    def test_a_schema_with_no_rare_level_has_no_salt(self):
        pipeline = types.SimpleNamespace(classes_=[0, 1])
        frame = self.features().iloc[:-1]
        found = model.Training(
            plan=PLAN, features=frame, target="y", task="binary"
        ).describe(pipeline)
        assert found.categories == {"cat": ["a", "b"]}
        assert found.salt == ""

    def test_a_rare_training_level_is_not_reported_unseen(self):
        checker = validation.Validator(self.schema())
        frame = pandas.DataFrame(
            {"num": [1.0, 2.0], "cat": ["secret", "never"]}
        )
        assert checker.report(frame).unseen == {"cat": ["never"]}
        rows = checker.describe(frame)
        assert [row["unseen"] for row in rows] == [{}, {"cat": "never"}]
