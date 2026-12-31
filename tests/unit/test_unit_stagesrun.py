"""The standard stage sequence, run once end to end on a small table.

The stages are mixins: the profile, final-evaluation and packaging stages
inherit the work of the modules below them. One short run exercises every
stage module; the tests then read what each stage left in the run
directory, and pin the composition the sequence relies on.
"""

import json

import numpy
import pandas
import pytest
from sklearn import base
from sklearn import metrics

import scmle.api.project
from scmle.pipeline.stages import admission
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import bracketing
from scmle.pipeline.stages import calibration
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import defaults
from scmle.pipeline.stages import diagnosis
from scmle.pipeline.stages import documentation
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import identification
from scmle.pipeline.stages import impounding
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import qualification
from scmle.pipeline.stages import relabelling
from scmle.pipeline.stages import releasing
from scmle.pipeline.stages import remedy
from scmle.pipeline.stages import reporting
from scmle.pipeline.stages import reservation
from scmle.pipeline.stages import screening
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import summary
from scmle.pipeline.stages import surveying
from scmle.pipeline.stages import tracing
from tests import budget

# The budget the run states; a loaded machine may need the larger one an
# honest refusal names (`tests.budget.attempt`).
BUDGET_SECONDS = 30


class TestUnitStagesrun:
    """The unit stagesrun tests."""

    @pytest.fixture(scope="module")
    def outcome(self, tmp_path_factory):
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            rng.normal(size=(240, 3)), columns=["a", "b", "c"]
        )
        frame["y"] = (frame.a + rng.normal(scale=0.5, size=240) > 0).astype(int)
        root = tmp_path_factory.mktemp("stages")
        result, used = budget.Budget.attempt(
            lambda seconds: scmle.api.project.Project(
                data=frame, target="y", budget=seconds, directory=root
            ).run(),
            BUDGET_SECONDS,
            budget.Budget.starved,
        )
        return result, frame, used

    @pytest.fixture(scope="module")
    def run(self, outcome):
        return outcome[0], outcome[1]

    @staticmethod
    def read(result, relative):
        return json.loads((result.directory / relative).read_text("utf-8"))

    @staticmethod
    def kinds(result):
        lines = (
            (result.directory / "events.jsonl").read_text("utf-8").splitlines()
        )
        return [json.loads(line)["kind"] for line in lines]

    def test_the_default_sequence_is_in_lifecycle_order(self):
        assert [type(s).__name__ for s in defaults.Confined.sequence()] == [
            "Ingest",
            "Reservation",
            "Profiling",
            "Planning",
            "Training",
            "Selection",
            "Assessment",
            "Packaging",
        ]

    def test_the_profile_stage_inherits_the_charter_work_in_order(self):
        assert profiling.Profiling.__mro__[1:11] == (
            impounding.Impounding,
            exploration.Exploration,
            admission.Admission,
            admission.Quarantine,
            identification.Identification,
            qualification.Qualification,
            screening.Screening,
            surveying.Surveying,
            labelling.Labelling,
            profiling.Profiling.__mro__[10],
        )

    def test_the_final_evaluation_inherits_scoring_and_remedies_in_order(self):
        assert assessment.Assessment.__mro__[1:8] == (
            assessment.Refitting,
            summary.Summary,
            summary.Inspection,
            reporting.Reporting,
            relabelling.Relabelling,
            remedy.Remedy,
            examination.Examination,
        )

    def test_packaging_inherits_the_diagnostics_and_release_in_order(self):
        assert packaging.Packaging.__mro__[1:8] == (
            tracing.Tracing,
            bracketing.Bracketing,
            diagnosis.Diagnosis,
            diagnosis.Resampling,
            calibration.Calibration,
            documentation.Documentation,
            releasing.Releasing,
        )

    def test_each_stage_names_what_it_needs_and_makes(self):
        assert reservation.Reservation.makes is reservation.Reserve
        assert selecting.Selection.makes is selecting.Choice
        assert planning.Planning.makes is planning.Blueprint
        assert profiling.Profiling.makes is profiling.Partition
        assert assessment.Assessment.makes is assessment.Exam
        assert packaging.Packaging.makes is packaging.Package

    def test_every_stage_left_a_record_in_order(self, run):
        result = run[0]
        records = sorted((result.directory / "stages").glob("*.json"))
        assert [p.name for p in records] == [
            "00-ingeststage.json",
            "01-reservation.json",
            "02-profilestage.json",
            "03-planning.json",
            "04-trainstage.json",
            "05-selectstage.json",
            "06-finalevaluationstage.json",
            "07-packagestage.json",
        ]
        loaded = [json.loads(p.read_text("utf-8")) for p in records]
        assert [r["index"] for r in loaded] == list(range(8))
        assert [r["state"] for r in loaded] == [
            "VALIDATING",
            "VALIDATING",
            "PROFILING",
            "PLANNING",
            "TRAINING",
            "SELECTING",
            "TESTING",
            "PACKAGING",
        ]
        assert loaded[1]["needs"] == {"IngestStage": loaded[0]["product"]}
        assert set(loaded[7]["needs"]) == {
            "IngestStage",
            "Reservation",
            "ProfileStage",
            "Planning",
            "TrainStage",
            "SelectStage",
            "FinalEvaluationStage",
        }

    def test_the_states_are_announced_in_order(self, run):
        result = run[0]
        states = [k for k in self.kinds(result) if k.startswith("state.")]
        assert states == [
            "state.CREATED",
            "state.VALIDATING",
            "state.PROFILING",
            "state.PLANNING",
            "state.TRAINING",
            "state.SELECTING",
            "state.TESTING",
            "state.PACKAGING",
            "state.COMPLETED",
        ]

    def test_the_reserve_comes_before_profiling_and_selection_before_test(
        self, run
    ):
        result = run[0]
        found = self.kinds(result)
        assert found.index("budget.reserved") < found.index("state.PROFILING")
        assert found.index("split.created") < found.index("state.PLANNING")
        assert found.index("selection.frozen") < found.index("test.opened")
        assert found.count("test.opened") == 1
        assert found.index("test.opened") < found.index("state.PACKAGING")

    def test_the_reserve_event_reports_the_seconds_held(self, outcome):
        result, ignored, used = outcome
        lines = (
            (result.directory / "events.jsonl").read_text("utf-8").splitlines()
        )
        reserved = next(
            json.loads(line)
            for line in lines
            if json.loads(line)["kind"] == "budget.reserved"
        )
        assert reserved["reason"].endswith(
            " s budget held for the final refit, diagnostics and packaging"
        )
        assert f"of the {used} s budget" in reserved["reason"]
        assert set(reserved["data"]["reserve_seconds"]) >= {"package"}

    def test_each_trial_is_written_once(self, run):
        result = run[0]
        written = sorted(
            p.stem for p in (result.directory / "trials").glob("*.json")
        )
        assert written == sorted(t.identifier for t in result.trials)
        assert len(set(written)) == len(written)

    def test_the_selected_trial_is_evaluated_on_the_test_rows(self, run):
        result = run[0]
        evaluation = self.read(result, "evaluation.json")
        chosen = evaluation["selected"]
        assert chosen["model"] == result.model
        assert chosen["trial"] in {t.identifier for t in result.trials}
        assert set(evaluation["metrics"]) == {
            "roc_auc",
            "pr_auc",
            "log_loss",
            "f1",
            "balanced_accuracy",
            "accuracy",
        }
        assert 0.5 < evaluation["metrics"]["roc_auc"] <= 1.0
        assert evaluation["task"] == "binary_classification"

    def test_the_package_serves_the_selected_model(self, run):
        result, frame = run
        rows = frame.drop(columns="y").head(4)
        predictions = result.bundle.predict(rows)
        assert len(predictions) == 4
        assert set(numpy.asarray(predictions).tolist()) <= {0, 1}
        probabilities = numpy.asarray(result.bundle.predict_proba(rows))
        numpy.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        assert (result.directory / "model" / "model_manifest.json").exists()
        assert (
            (result.directory / "report.html")
            .read_text("utf-8")
            .startswith("<!doctype html>")
        )

    def test_the_package_serves_the_choice_refit_on_every_row(self, run):
        result, frame = run
        evaluation = self.read(result, "evaluation.json")
        features, target = frame.drop(columns="y"), frame["y"]
        served = result.bundle.pipeline
        again = base.clone(served).fit(features, target)
        numpy.testing.assert_allclose(
            served.predict_proba(features), again.predict_proba(features)
        )
        assert evaluation["shipped"] == {
            "refit": True,
            "rows": len(frame),
            "reason": "",
        }

    def test_the_test_metrics_come_from_the_fit_without_the_test_rows(
        self, run
    ):
        result, frame = run
        evaluation = self.read(result, "evaluation.json")
        manifest = self.read(result, "validation_manifest.json")
        features, target = frame.drop(columns="y"), frame["y"]
        dev, test = manifest["training"], manifest["test"]
        evaluated = base.clone(result.bundle.pipeline).fit(
            features.iloc[dev], target.iloc[dev]
        )
        held = evaluated.predict_proba(features.iloc[test])[:, 1]
        served = result.bundle.pipeline.predict_proba(features.iloc[test])[:, 1]
        assert evaluation["metrics"]["roc_auc"] == pytest.approx(
            metrics.roc_auc_score(target.iloc[test], held)
        )
        assert not numpy.allclose(held, served)

    def test_the_run_completes_with_a_record_of_the_whole(self, run):
        result = run[0]
        complete = self.read(result, "complete.json")
        assert complete["schema_version"] == 1
        assert complete["elapsed"] > 0
        assert str(result.state).rsplit(".", 1)[-1].upper() == "COMPLETED"

    def test_the_cost_helpers_size_this_run(self, run):
        result = run[0]
        chosen = next(
            t
            for t in result.trials
            if t.identifier
            == self.read(result, "evaluation.json")["selected"]["trial"]
        )
        assert cost.Schedule.foldcost(chosen) == pytest.approx(
            cost.FIT_MARGIN * chosen.seconds / max(len(chosen.folds), 1)
        )
        held = selecting.Choice(
            selected=chosen,
            refits={},
            front=None,
            ledger=None,
            outcomes=[],
            skipped=[],
        )
        assert len(held.pin(None)) == 64
