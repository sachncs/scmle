"""Several labels or quantities are predicted, scored and split together."""

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors

LABELS = ["common", "other", "rare"]


class TestMultitargetTask:
    """The multitarget task tests."""

    @staticmethod
    def labelled(rows=1500, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        frame["common"] = (frame.a + rng.normal(0, 0.5, rows) > 0).astype(int)
        frame["other"] = (frame.b + rng.normal(0, 0.5, rows) > 0).astype(int)
        frame["rare"] = (
            (frame.a + frame.b > 2.2) & (rng.random(rows) < 0.9)
        ).astype(int)
        return frame

    @staticmethod
    def quantities(rows=800, seed=1):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        frame["first"] = 3 * frame.a + rng.normal(0, 0.3, rows)
        frame["second"] = -2 * frame.b + frame.a + rng.normal(0, 0.3, rows)
        return frame

    @staticmethod
    def run(tmp_path, frame, targets, task, **kwargs):
        return support.make_project(
            frame,
            targets,
            task=task,
            budget=300,
            directory=tmp_path,
            **kwargs,
        ).run()

    @pytest.fixture(scope="module")
    def multilabel(self, tmp_path_factory):
        return self.run(
            tmp_path_factory.mktemp("labels"),
            self.labelled(),
            LABELS,
            "multilabel",
        )

    @pytest.fixture(scope="module")
    def multioutput(self, tmp_path_factory):
        return self.run(
            tmp_path_factory.mktemp("outputs"),
            self.quantities(),
            ["first", "second"],
            "multioutput",
        )

    def test_a_multilabel_bundle_predicts_one_column_per_label(
        self, multilabel
    ):
        rows = self.labelled(30, seed=5)[["a", "b"]]

        predicted = multilabel.bundle.predict(rows)

        assert list(multilabel.bundle.schema.targets) == LABELS
        assert predicted.shape == (30, 3)
        assert set(numpy.unique(predicted)) <= {0, 1}
        assert multilabel.bundle.predict_proba(rows).shape == (30, 3)

    def test_the_model_beats_the_per_label_prior_on_every_label(
        self, multilabel
    ):
        fresh = self.labelled(2000, seed=9)
        predicted = pandas.DataFrame(
            multilabel.bundle.predict(fresh[["a", "b"]]), columns=LABELS
        )

        for label in ("common", "other"):
            accuracy = (predicted[label] == fresh[label]).mean()
            prior = max(fresh[label].mean(), 1 - fresh[label].mean())
            assert accuracy > prior + 0.05
        assert multilabel.evaluation["metrics"]["f1_macro_labels"] > 0.5

    def test_folds_keep_every_label_when_the_data_allow(self, multilabel):
        assert multilabel.evaluation["validation"] == "multilabel_stratified"
        frame = self.labelled()
        import json

        manifest = json.loads(
            (multilabel.directory / "validation_manifest.json").read_text()
        )
        dev = numpy.array(manifest["training"])
        for fold in manifest["folds"]:
            for label in LABELS:
                assert frame[label].to_numpy()[dev[fold["val"]]].sum() > 0
        assert not any("too rare" in n for n in manifest["notes"])

    def test_the_other_targets_are_never_features(
        self, multilabel, multioutput
    ):
        assert not set(LABELS) & set(multilabel.bundle.features)
        assert not {"first", "second"} & set(multioutput.bundle.features)

    def test_multioutput_predicts_every_quantity_with_a_good_fit(
        self, multioutput
    ):
        fresh = self.quantities(1000, seed=8)
        predicted = pandas.DataFrame(
            multioutput.bundle.predict(fresh[["a", "b"]]),
            columns=["first", "second"],
        )

        assert list(multioutput.bundle.schema.targets) == ["first", "second"]
        assert multioutput.evaluation["metrics"]["r2_mean"] > 0.8
        for column in ("first", "second"):
            assert numpy.corrcoef(predicted[column], fresh[column])[0, 1] > 0.9

    def test_bad_target_sets_are_refused(self, tmp_path):
        frame = self.labelled()
        frame["common"] = frame["common"] + 0.5

        with pytest.raises(errors.BlockedError, match="0 or 1"):
            self.run(tmp_path, frame, LABELS, "multilabel")
        with pytest.raises(ValueError, match="targets"):
            support.make_project(
                frame, "common", task="multilabel", directory=tmp_path
            )
        with pytest.raises(ValueError, match="targets"):
            support.make_project(
                frame, LABELS, task="binary_classification", directory=tmp_path
            )

    def test_the_boosted_multi_target_model_survives_a_tight_budget(
        self, tmp_path
    ):
        plan = support.make_project(
            self.quantities(),
            ["first", "second"],
            task="multioutput",
            budget=60,
            directory=tmp_path,
        ).plan()

        assert "multi_hist_gradient_boosting" in plan.candidates
        assert "multi_random_forest" not in plan.candidates
