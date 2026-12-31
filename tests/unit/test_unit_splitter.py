"""Behavioural tests for the split strategy registry and the splitter."""

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.splitting.splitters import partitions
from scmle.data.splitting.splitters import spatial
from scmle.data.splitting.splitters import splits
from scmle.data.splitting.splitters import splitter
from scmle.data.splitting.splitters import temporal


class TestUnitSplitter:
    """The unit splitter tests."""

    @staticmethod
    def spec(strategy="auto", **data):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y", **data),
            validation=tasks.Validation(strategy=strategy, seed=3),
        )

    @staticmethod
    def frame(rows=200, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "x": rng.normal(size=rows),
                "g": rng.integers(0, 20, rows),
                "t": pandas.date_range("2024-01-01", periods=rows, freq="h"),
                "y": (rng.random(rows) < 0.3).astype(int),
            }
        )

    def test_the_registry_names_every_strategy(self):
        assert {
            "random": splits.Random,
            "stratified": splits.Stratified,
            "stratified_events": splits.Events,
            "multilabel_stratified": splits.Multilabel,
            "treatment_stratified": splits.Treatment,
            "preset": splits.Preset,
            "group": splits.Group,
            "temporal": temporal.Chronology,
            "rolling": temporal.Rolling,
            "grouped_temporal": temporal.Succession,
            "spatial_block": spatial.Tiling,
        } == partitions.Partitioner.strategies
        assert splitter.TASK_STRATEGIES == {
            tasks.Task.SURVIVAL: "stratified_events",
            tasks.Task.RANKING: "group",
            tasks.Task.MULTILABEL: "multilabel_stratified",
            tasks.Task.UPLIFT: "treatment_stratified",
        }

    @pytest.mark.parametrize(
        ("data", "task", "expected"),
        [
            (
                {"time": "t", "group": "g"},
                tasks.Task.BINARY,
                "temporal",
            ),
            ({"group": "g"}, tasks.Task.SURVIVAL, "group"),
            ({}, tasks.Task.SURVIVAL, "stratified_events"),
            ({}, tasks.Task.RANKING, "group"),
            ({}, tasks.Task.BINARY, "stratified"),
            ({}, tasks.Task.MULTICLASS, "stratified"),
            ({}, tasks.Task.REGRESSION, "random"),
        ],
    )
    def test_scheme_chooses_by_data_structure(self, data, task, expected):
        assert splitter.Splitter(self.spec(**data), task).strategy == expected

    def test_scheme_respects_an_explicit_strategy(self):
        assert splitter.Splitter(
            self.spec("random", time="t"), tasks.Task.BINARY
        ).strategy == ("random")
        built = splitter.Splitter(
            self.spec("group", group="g"), tasks.Task.BINARY
        )
        assert built.strategy == "group"
        assert built.task is tasks.Task.BINARY

    def test_feature_columns_drop_every_role(self):
        data = pandas.DataFrame(
            columns=["x", "y", "g", "t", "w", "i", "e", "u", "z"]
        )
        built = splitter.Splitter(
            self.spec(
                group="g",
                time="t",
                weight="w",
                identifiers=["i"],
                excluded=["e"],
                unavailable=["u"],
            ),
            tasks.Task.REGRESSION,
        )
        assert built.select(data) == ["x", "z"]

    def test_split_is_disjoint_and_records_its_manifest(self):
        data = self.frame()
        result = splitter.Splitter(self.spec(), tasks.Task.BINARY).split(data)
        manifest = result.manifest
        assert manifest.strategy == "stratified"
        assert manifest.seed == 3
        assert not set(manifest.training) & set(manifest.test)
        assert len(manifest.training) + len(manifest.test) == 200
        assert len(manifest.test) == 40
        assert len(result.features) == len(manifest.training)
        assert "y" not in result.features.columns
        assert (
            result.target.tolist()
            == data["y"].iloc[list(manifest.training)].tolist()
        )
        assert list(result.features.index) == list(range(160))
        assert len(manifest.folds) == 5

    def test_split_uses_a_preset_side_column(self):
        data = self.frame(10)
        data["split_side"] = [0] * 8 + [1] * 2
        result = splitter.Splitter(self.spec(), tasks.Task.REGRESSION).split(
            data
        )
        assert result.manifest.strategy == "preset"
        assert result.manifest.test == (8, 9)
        # two test rows cannot score both classes of a binary task
        with pytest.raises(errors.BlockedError, match="test rows"):
            splitter.Splitter(self.spec(), tasks.Task.BINARY).split(data)

    def test_disclose_counts_test_rows_that_repeat_development(self):
        data = pandas.DataFrame(
            {"x": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [0, 0, 1, 0, 1, 0]}
        )
        built = splitter.Splitter(self.spec(), tasks.Task.BINARY)
        part = partitions.Partition(
            development=numpy.array([0, 2, 3, 4]),
            test=numpy.array([1, 5]),
            folds=[],
            notes=["n"],
        )
        told = built.disclose(data, part)
        assert told.development.tolist() == [0, 2, 3, 4]
        assert told.test.tolist() == [1, 5]
        assert told.notes[0] == "n"
        assert told.notes[1].startswith(
            "1 of 2 test rows repeat a development record"
        )
        unique = pandas.DataFrame({"x": [1.0, 2.0], "y": [0, 1]})
        plain = partitions.Partition(
            development=numpy.array([0]), test=numpy.array([1]), folds=[]
        )
        assert built.disclose(unique, plain) is plain

    def test_duplicates_are_ignored_by_identity_columns(self):
        data = pandas.DataFrame({"i": [1, 2], "x": [1.0, 1.0], "y": [0, 1]})
        built = splitter.Splitter(
            self.spec(identifiers=["i"]), tasks.Task.BINARY
        )
        part = partitions.Partition(
            development=numpy.array([0]), test=numpy.array([1]), folds=[]
        )
        assert built.disclose(data, part) is not part
        keyed = splitter.Splitter(self.spec(), tasks.Task.BINARY)
        assert keyed.disclose(data, part) is part
