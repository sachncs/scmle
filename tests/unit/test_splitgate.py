"""The split gate splits a table whose rare classes no split can score.

A class with fewer than `MIN_SCORED_ROWS` rows is thin: no split can give it
the test minimum and keep two training rows. The stratified strategy gives
such a class one test row and keeps the rest for its folds, so it is in
every validation fold and has two rows in every training fold; a model that
learns it can be scored everywhere, and the class is disclosed. The gate refuses when
a class has fewer than `MIN_CLASS_ROWS` rows, when fewer than
`MIN_SCORED_CLASSES` classes can be scored, when a class the split could
have scored was left short, and when a thin class is missing from a part.
"""

import json

import numpy
import pandas
import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.splitting import splitters
from scmle.data.splitting.splitters import partitions

THIN = partitions.MIN_SCORED_ROWS - 1


class TestSplitgate:
    """The splitgate tests."""

    @staticmethod
    def make_spec(strategy="auto", test=0.2):
        return tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            validation=tasks.Validation(strategy=strategy, test=test),
        )

    @staticmethod
    def split(frame, spec=None, task=tasks.Task.MULTICLASS):
        return splitters.Splitter(
            spec or TestSplitgate.make_spec(), task
        ).split(frame)

    @staticmethod
    def table(sizes):
        """A frame whose class `k` has `sizes[k]` rows."""
        labels = numpy.concatenate(
            [numpy.full(size, str(k)) for k, size in enumerate(sizes)]
        )
        rng = numpy.random.default_rng(0)
        rng.shuffle(labels)
        return pandas.DataFrame(
            {"x": rng.normal(size=len(labels)), "y": labels}
        )

    @staticmethod
    def counts(frame, ids):
        return frame["y"].iloc[list(ids)].value_counts().to_dict()

    @staticmethod
    def present(frame, manifest, label):
        """Whether `label` is in every scored part, two rows per training fold."""
        labels = frame["y"].to_numpy()
        dev = labels[list(manifest.training)]
        parts = [(labels[list(manifest.test)], 1)]
        for fit, check in manifest.folds:
            parts += [(dev[list(fit)], partitions.MIN_STRATUM_ROWS)]
            parts += [(dev[list(check)], 1)]
        return all((part == label).sum() >= least for part, least in parts)

    @pytest.mark.parametrize("rows", range(partitions.MIN_CLASS_ROWS, THIN + 1))
    def test_a_thin_class_is_split_into_every_part_and_disclosed(self, rows):
        frame = self.table([300, 200, rows])
        manifest = self.split(frame).manifest
        held = self.counts(frame, manifest.test)
        kept = self.counts(frame, manifest.training)
        assert held["2"] == partitions.THIN_TEST_ROWS
        assert kept["2"] == rows - partitions.THIN_TEST_ROWS
        assert held["0"] >= partitions.MIN_TEST_CLASS_ROWS
        assert held["1"] >= partitions.MIN_TEST_CLASS_ROWS
        assert self.present(frame, manifest, "2")
        assert set(manifest.test).isdisjoint(manifest.training)
        assert len(manifest.test) + len(manifest.training) == len(frame)
        assert any(
            "'2'" in note and "not evidence" in note for note in manifest.notes
        )
        assert manifest == self.split(frame.copy()).manifest
        assert len(manifest.folds) == min(
            tasks.Validation().folds, rows - partitions.THIN_TEST_ROWS
        )

    @pytest.mark.parametrize("rows", range(1, partitions.MIN_CLASS_ROWS))
    def test_a_class_too_thin_for_every_part_refuses(self, rows):
        frame = self.table([300, 200, rows])
        with pytest.raises(errors.BlockedError):
            self.split(frame)

    def test_a_class_too_thin_for_its_training_folds_names_them(self):
        # three rows: one test row leaves two development rows, so K = 2 and a
        # training fold keeps one, which a fit's own holdout can drop
        frame = self.table([300, 200, partitions.MIN_CLASS_ROWS - 1])
        with pytest.raises(errors.BlockedError, match="too thin") as raised:
            self.split(frame)
        assert any(
            "training" in part for part in raised.value.details["absent"]["2"]
        )

    def test_many_thin_classes_are_split_into_every_part(self):
        frame = self.table([900, 700, 500, 4, 4, 5, 5, 6])
        manifest = self.split(frame).manifest
        held = self.counts(frame, manifest.test)
        for label in "012":
            assert held[label] >= partitions.MIN_TEST_CLASS_ROWS
        for label in "34567":
            assert self.present(frame, manifest, label)

    def test_a_binary_task_with_a_thin_class_refuses_with_the_reason(self):
        frame = self.table([400, THIN]).assign(
            y=lambda f: (f["y"] == "1").astype(int)
        )
        with pytest.raises(errors.BlockedError, match="no split") as raised:
            self.split(frame, task=tasks.Task.BINARY)
        assert raised.value.details["thin"] == {"1": THIN}

    def test_one_scored_class_refuses(self):
        frame = self.table([400, 4, 5])
        with pytest.raises(errors.BlockedError, match="no split") as raised:
            self.split(frame)
        assert set(raised.value.details["thin"]) == {"1", "2"}

    def test_a_short_class_a_split_could_score_still_refuses(self):
        # 20 rows of class 2 can reach the minimum; a 2% random holdout leaves
        # it short, which the stratified strategy would not
        frame = self.table([600, 400, 20])
        with pytest.raises(errors.BlockedError, match="test rows") as raised:
            self.split(frame, self.make_spec("random", 0.02))
        assert "2" in raised.value.details["short"]

    def test_a_random_split_missing_a_thin_class_refuses(self):
        # a random holdout and K-fold do not place a class of four rows in the
        # test rows and every fold, so a model that learns it cannot be scored
        frame = self.table([600, 400, 4])
        with pytest.raises(errors.BlockedError, match="too thin") as raised:
            self.split(frame, self.make_spec("random"))
        assert "2" in raised.value.details["absent"]

    @pytest.mark.parametrize("rows", [partitions.MIN_CLASS_ROWS, THIN])
    def test_a_thin_class_table_runs_end_to_end(
        self, multiclass_frame, rows, tmp_path, monkeypatch
    ):
        import support

        monkeypatch.chdir(tmp_path)
        frame = multiclass_frame.copy()
        frame.loc[: rows - 1, "y"] = "rare"
        result = support.make_project(frame, "y").run()
        failed = [t.error for t in result.trials if "classes" in t.error]
        assert not failed
        assert any(not trial.error for trial in result.trials)
        manifest = json.loads(
            (result.directory / "validation_manifest.json").read_text()
        )
        assert any("'rare'" in note for note in manifest["notes"])
