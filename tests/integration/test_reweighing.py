"""Reweighing removes the group-label association and narrows the model gap."""

import json

import numpy
import pandas
import pytest

from scmle import cli
import scmle.api.project
from scmle.cli import training
from scmle.contracts import tasks
from scmle.evaluation.fairness import weights


class TestReweighing:
    """The reweighing tests."""

    @staticmethod
    def biased(rows=1600, seed=0):
        rng = numpy.random.default_rng(seed)
        group = rng.choice(["a", "b"], rows, p=[0.6, 0.4])
        signal = rng.normal(size=rows)
        # Group b receives fewer positives for the same signal.
        label = signal - 0.9 * (group == "b") + rng.normal(0, 0.5, rows) > 0
        return pandas.DataFrame(
            {"group": group, "signal": signal, "y": label.astype(int)}
        )

    def test_weights_make_group_and_label_independent(self):
        frame = self.biased()
        found = weights.Weights(groups=frame.group, labels=frame.y).weigh()
        weighted = frame.assign(w=found)

        rates = weighted.groupby("group").apply(
            lambda part: numpy.average(part.y, weights=part.w),
            include_groups=False,
        )

        assert rates.max() - rates.min() < 1e-9
        assert found.mean() == pytest.approx(1.0)
        raw = frame.groupby("group").y.mean()
        assert raw.max() - raw.min() > 0.2

    def test_bad_inputs_are_refused(self):
        with pytest.raises(ValueError, match="same non-zero length"):
            weights.Weights(
                groups=pandas.Series(["a"]), labels=pandas.Series([1, 0])
            ).weigh()

    def test_a_project_trained_on_the_weights_selects_more_evenly(self):
        frame = self.biased()
        frame["w"] = weights.Weights(groups=frame.group, labels=frame.y).weigh()

        def gap(weight_column):
            result = scmle.api.project.Project(
                data=frame,
                target="y",
                metric="roc_auc",
                budget=60,
                weight=weight_column,
                fairness=tasks.Fairness(sensitive=["group"]),
            ).run()
            scored = result.bundle.predict(frame.drop(columns="y"))
            rates = pandas.Series(scored).groupby(frame.group.to_numpy()).mean()
            return float(rates.max() - rates.min())

        assert gap("w") < gap(None)

    def test_the_fairness_option_reweights_development_rows_automatically(self):
        frame = self.biased()

        def run(mitigation):
            result = scmle.api.project.Project(
                data=frame,
                target="y",
                metric="roc_auc",
                budget=60,
                fairness=tasks.Fairness(
                    sensitive=["group"], mitigation=mitigation
                ),
            ).run()
            scored = result.bundle.predict(frame.drop(columns="y"))
            rates = pandas.Series(scored).groupby(frame.group.to_numpy()).mean()
            return result, float(rates.max() - rates.min())

        reweighed, narrow = run(tasks.REWEIGHING)
        unchanged, wide = run(None)

        assert narrow < wide
        log = json.loads(
            (reweighed.directory / "diagnostics/decision_log.json").read_text()
        )
        notes = [
            o["reason"]
            for o in log["outcomes"]
            if o["technique"] == "fairness:group"
        ]
        assert notes and "reweighted" in notes[0]
        assert (
            unchanged.bundle.predict(frame.drop(columns="y")).shape[0] == 1600
        )

    def test_reweighing_cannot_be_combined_with_a_weight_column(self):
        with pytest.raises(ValueError, match=r"data\.weight\b"):
            scmle.api.project.Project(
                data=self.biased().assign(w=1.0),
                target="y",
                weight="w",
                fairness=tasks.Fairness(
                    sensitive=["group"], mitigation=tasks.REWEIGHING
                ),
            )

    def test_a_regression_project_reweights_by_outcome_bins(self):
        rng = numpy.random.default_rng(2)
        rows = 1200
        group = rng.choice(["a", "b"], rows, p=[0.6, 0.4])
        signal = rng.normal(size=rows)
        outcome = signal - 1.2 * (group == "b") + rng.normal(0, 0.5, rows)
        frame = pandas.DataFrame(
            {"group": group, "signal": signal, "y": outcome}
        )

        def run(mitigation):
            result = scmle.api.project.Project(
                data=frame,
                target="y",
                task="regression",
                budget=60,
                fairness=tasks.Fairness(
                    sensitive=["group"], mitigation=mitigation
                ),
            ).run()
            scored = pandas.Series(
                result.bundle.predict(frame.drop(columns="y"))
            )
            means = scored.groupby(frame.group.to_numpy()).mean()
            return result, float(means.max() - means.min())

        reweighed, narrow = run(tasks.REWEIGHING)
        unchanged, wide = run(None)

        assert narrow < wide
        assert unchanged.directory != reweighed.directory
        log = json.loads(
            (reweighed.directory / "diagnostics/decision_log.json").read_text()
        )
        notes = [
            (o["action"], o["reason"])
            for o in log["outcomes"]
            if o["technique"] == "fairness:group"
        ]
        assert len(notes) == 1
        assert notes[0][0] == "include"
        assert notes[0][1].startswith(
            "development rows reweighted so group and label are independent"
        )

    def test_the_cli_mitigation_option_reweights_a_regression_run(
        self, tmp_path
    ):
        rng = numpy.random.default_rng(5)
        rows = 400
        group = rng.choice(["a", "b"], rows)
        signal = rng.normal(size=rows)
        outcome = signal - (group == "b") + rng.normal(0, 0.5, rows)
        path = tmp_path / "data.csv"
        pandas.DataFrame(
            {"group": group, "signal": signal, "y": outcome}
        ).to_csv(path, index=False)

        code = cli.Registry.main(
            [
                "run",
                str(path),
                "--target",
                "y",
                "--task",
                "regression",
                "--budget",
                "30",
                "--sensitive",
                "group",
                "--mitigation",
                tasks.REWEIGHING,
                "--output-dir",
                str(tmp_path / "runs"),
            ]
        )

        assert code == cli.EXIT_OK
        run = next((tmp_path / "runs").glob("run_*"))
        log = json.loads((run / "diagnostics/decision_log.json").read_text())
        notes = [
            o["action"]
            for o in log["outcomes"]
            if o["technique"] == "fairness:group"
        ]
        assert notes == ["include"]

    def test_the_cli_refuses_a_retired_mitigation_name(self):
        args = cli.Registry.build().parse_args(
            [
                "run",
                "d.csv",
                "--target",
                "y",
                "--sensitive",
                "group",
                "--mitigation",
                "reweighing",
            ]
        )

        with pytest.raises(ValueError, match="use Reweighing"):
            training.Builder.declarations(args)
