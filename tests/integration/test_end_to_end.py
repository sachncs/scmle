"""End-to-end runs over every task type and split strategy."""

import dataclasses
import json
import pathlib

import numpy
import pandas
import pytest
import support

import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import tasks


class TestEndToEnd:
    """The end to end tests."""

    @staticmethod
    def read_kinds(run_dir):
        lines = (
            (pathlib.Path(run_dir) / "events.jsonl").read_text().splitlines()
        )
        return [json.loads(line)["kind"] for line in lines]

    @staticmethod
    def run(frame, tmp_path, **kwargs):
        project = support.make_project(
            frame, "y", budget=120, directory=tmp_path, **kwargs
        )
        return project.run()

    def test_binary_end_to_end_artifacts_and_inference(
        self, binary_frame, tmp_path
    ):
        # Enforces website/src/pages/docs/architecture.astro:32.
        # Enforces website/src/pages/docs/modeling.astro:31.
        # Enforces website/src/pages/docs/operations.astro:8.
        result = self.run(binary_frame, tmp_path)
        evaluation = result.evaluation
        assert evaluation["metrics"]["roc_auc"] > 0.8
        assert evaluation["selected"]["score"] > evaluation["baseline"]
        assert (
            evaluation["opened"] is True and evaluation["rows"]["test"] == 100
        )
        expected = [
            "config.json",
            "environment.lock",
            "dataset_manifest.json",
            "dataset_profile.json",
            "curation_report.json",
            "dataset_card.json",
            "validation_manifest.json",
            "execution_plan.json",
            "evidence_graph.json",
            "events.jsonl",
            "leaderboard.parquet",
            "evaluation.json",
            "report.html",
            "model/pipeline.joblib",
            "model/schema.json",
            "model/model_manifest.json",
            "diagnostics/decision_log.json",
            "trials/trial_001.json",
        ]
        for relative in expected:
            assert (result.directory / relative).exists(), relative
        evidence_graph = json.loads(
            (result.directory / "evidence_graph.json").read_text()
        )
        assert evidence_graph["graph_digest"]
        assert evidence_graph["topological_order"][0] == "raw-source"
        assert evidence_graph["topological_order"][-1] == "bundle"
        states = [
            k
            for k in self.read_kinds(result.directory)
            if k.startswith("state.")
        ]
        assert states == [
            f"state.{name}"
            for name in (
                "CREATED",
                "VALIDATING",
                "PROFILING",
                "PLANNING",
                "TRAINING",
                "SELECTING",
                "TESTING",
                "PACKAGING",
                "COMPLETED",
            )
        ]
        assert result.leaderboard().iloc[0]["selected"]
        assert "trial.ok" in self.read_kinds(result.directory)

        exported = result.bundle.save(tmp_path / "exported")
        loaded = scmle.artifacts.bundle.Bundle.load(exported, trusted=True)
        features = binary_frame.drop(columns="y")
        numpy.testing.assert_allclose(
            result.bundle.predict_proba(features),
            loaded.predict_proba(features),
        )
        assert result.bundle.predict(features.head(7)).shape == (7,)
        assert "run_" in result.summary()

    def test_multiclass_with_string_labels(self, multiclass_frame, tmp_path):
        result = self.run(multiclass_frame, tmp_path, task="classification")
        assert result.evaluation["task"] == "multiclass_classification"
        features = multiclass_frame.drop(columns="y")
        assert set(result.bundle.predict(features)) <= {"lo", "mid", "hi"}
        assert result.bundle.predict_proba(features).shape[1] == 3

    def test_regression_is_ranked_by_lower_rmse(
        self, regression_frame, tmp_path
    ):
        result = self.run(regression_frame, tmp_path, metric="rmse")
        assert result.evaluation["metrics"]["r2"] > 0.9
        assert (
            result.evaluation["selected"]["score"]
            < result.evaluation["baseline"]
        )
        board = result.leaderboard()
        succeeded = board[board.status == "ok"]
        assert board.iloc[0]["score"] == succeeded["score"].min()

    def test_csv_input_and_plan_without_side_effects(
        self, binary_frame, tmp_path
    ):
        binary_frame.to_csv(tmp_path / "d.csv", index=False)
        project = support.make_project(
            tmp_path / "d.csv", "y", directory=tmp_path / "runs"
        )
        plan = project.plan()
        assert not (tmp_path / "runs").exists()
        assert project.profile is not None and "dummy" in plan.candidates
        assert project.run(plan).plan.identifier == plan.identifier

    def test_approved_plan_restricts_models(self, binary_frame, tmp_path):
        project = support.make_project(binary_frame, "y", directory=tmp_path)
        plan = dataclasses.replace(
            project.plan(), candidates=("dummy", "logistic_regression")
        )
        result = project.run(plan)
        assert {t.model for t in result.trials} == {
            "dummy",
            "logistic_regression",
        }

    def test_group_and_temporal_runs(self, binary_frame, tmp_path):
        frame = binary_frame.assign(
            g=numpy.arange(len(binary_frame)) % 50,
            t=numpy.arange(len(binary_frame)),
        )
        assert (
            self.run(frame, tmp_path, group="g").evaluation["validation"]
            == "group"
        )
        assert (
            self.run(frame, tmp_path, timestamp="t").evaluation["validation"]
            == "temporal"
        )

    def test_blocked_run_records_terminal_state(self, binary_frame, tmp_path):
        # Enforces README.md:151.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:83.
        # Enforces website/src/learn/when-things-go-wrong.html:50.
        # Enforces website/src/pages/index.astro:326.
        # Enforces website/src/pages/docs/architecture.astro:48.
        # Enforces website/src/pages/docs/modeling.astro:19.
        ambiguous = binary_frame.assign(y=numpy.arange(len(binary_frame)) % 5)
        with pytest.raises(errors.BlockedError) as caught:
            self.run(ambiguous, tmp_path)
        assert (
            self.read_kinds(caught.value.details["run_dir"])[-1]
            == "state.BLOCKED"
        )

    def test_unknown_metric_fails_fast_and_is_recorded(
        self, binary_frame, tmp_path
    ):
        with pytest.raises(errors.ConfigError) as caught:
            self.run(binary_frame, tmp_path, metric="nope")
        assert (
            self.read_kinds(caught.value.details["run_dir"])[-1]
            == "state.FAILED"
        )

    def test_reruns_are_isolated_and_reproducible(self, binary_frame, tmp_path):
        first, second = (
            self.run(binary_frame, tmp_path),
            self.run(binary_frame, tmp_path),
        )
        assert first.directory != second.directory
        assert (
            first.evaluation["digests"]["split"]
            == second.evaluation["digests"]["split"]
        )
        assert first.evaluation["selected"]["score"] == pytest.approx(
            second.evaluation["selected"]["score"]
        )

    @pytest.mark.parametrize("metric", ["pr_auc", "f1", "roc_auc"])
    def test_string_labelled_binary_target_supports_every_binary_metric(
        self, binary_frame, tmp_path, metric
    ):
        labelled = binary_frame.assign(
            y=binary_frame.y.map({0: "false", 1: "true"})
        )
        result = self.run(labelled, tmp_path, metric=metric)
        assert result.evaluation["metric"] == metric
        assert not numpy.isnan(result.evaluation["selected"]["score"])
        assert not any(
            numpy.isnan(v) for v in result.evaluation["metrics"].values()
        )
        assert set(result.bundle.predict(labelled.drop(columns="y"))) <= {
            "false",
            "true",
        }

    def test_diagnostics_are_written_and_exposed(self, binary_frame, tmp_path):
        result = self.run(binary_frame, tmp_path)
        names = set(result.evaluation["diagnostics"])
        assert {
            "classification_report",
            "calibration",
            "permutation_importance",
        } <= names
        for name in names:
            assert (result.directory / "diagnostics" / f"{name}.json").exists()
        importance = result.salience()
        assert list(importance.columns) == ["feature", "importance", "std"]
        assert importance.iloc[0]["feature"] in {"a", "b", "c"}
        html = (result.directory / "report.html").read_text()
        assert "Feature importance" in html and "Brier score" in html

    def test_regression_diagnostics_include_residuals(
        self, regression_frame, tmp_path
    ):
        result = self.run(regression_frame, tmp_path, task="regression")
        assert "residuals" in result.diagnostics
        assert result.salience().iloc[0]["feature"] in {"a", "b"}

    def test_exported_bundle_can_be_signed_and_loaded_without_trust(
        self, binary_frame, tmp_path
    ):
        result = self.run(binary_frame, tmp_path)
        exported = result.bundle.save(
            tmp_path / "signed", signing_key="shared-secret"
        )
        loaded = scmle.artifacts.bundle.Bundle.load(
            exported, signing_key="shared-secret"
        )
        features = binary_frame.drop(columns="y")
        numpy.testing.assert_array_equal(
            loaded.predict(features), result.bundle.predict(features)
        )
        with pytest.raises(Exception, match="unauthenticated"):
            scmle.artifacts.bundle.Bundle.load(exported)

    def test_confidence_intervals_follow_the_data_structure(
        self, binary_frame, tmp_path
    ):
        frame = binary_frame.assign(
            g=numpy.arange(len(binary_frame)) % 40,
            t=numpy.arange(len(binary_frame)),
        )
        plain = self.run(frame, tmp_path / "p").diagnostics[
            "metric_uncertainty"
        ]
        grouped = self.run(frame, tmp_path / "g", group="g").diagnostics[
            "metric_uncertainty"
        ]
        temporal = self.run(frame, tmp_path / "t", timestamp="t").diagnostics[
            "metric_uncertainty"
        ]
        assert plain["resampling_unit"] == "rows"
        assert (
            grouped["resampling_unit"] == "groups"
            and grouped["independent_units"] < 40
        )
        assert temporal["resampling_unit"] == "blocks"
        low, high = plain["ci_95"]
        assert low <= plain["estimate"] <= high

    def test_time_series_contracts_end_to_end(self, binary_frame, tmp_path):
        frame = binary_frame.assign(
            t=numpy.arange(len(binary_frame)), outcome_code=binary_frame.y * 9.0
        )
        project = support.make_project(
            frame,
            "y",
            budget=300,
            timestamp="t",
            unavailable=["outcome_code"],
            directory=tmp_path,
        )
        result = project.run()
        assert "outcome_code" not in result.bundle.features
        assert "not available" in result.profile.plan.dropped["outcome_code"]
        assert result.evaluation["validation"] == "temporal"

    def test_a_modified_plan_changes_validation_budget_and_metric(
        self, binary_frame, tmp_path
    ):
        project = support.make_project(binary_frame, "y", directory=tmp_path)
        plan = project.plan()
        modified = dataclasses.replace(
            plan,
            validation="random",
            metric="pr_auc",
            budget=250,
            candidates=("dummy", "logistic_regression"),
        )
        result = project.run(modified)
        assert result.evaluation["validation"] == "random"
        assert result.evaluation["metric"] == "pr_auc"
        saved = json.loads((result.directory / "config.json").read_text())
        assert saved["validation"]["strategy"] == "random"
        assert saved["resources"]["budget"] == 250
        assert saved["metric"] == "pr_auc"
        assert {t.model for t in result.trials} == {
            "dummy",
            "logistic_regression",
        }

    def test_a_plan_for_another_task_or_an_impossible_strategy_is_refused(
        self, binary_frame, tmp_path
    ):
        import pydantic

        project = support.make_project(binary_frame, "y", directory=tmp_path)
        plan = project.plan()
        wrong_task = dataclasses.replace(plan, task="regression")
        with pytest.raises(errors.ConfigError, match="approved plan is for"):
            project.run(wrong_task)
        impossible = dataclasses.replace(plan, validation="group")
        with pytest.raises(pydantic.ValidationError, match=r"data\.group\b"):
            support.make_project(
                binary_frame, "y", directory=tmp_path / "x"
            ).run(impossible)

    def test_a_run_explains_individual_predictions_against_a_background(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()
        rows = binary_frame.drop(columns="y").head(3)
        background = binary_frame.drop(columns="y").iloc[100:160]

        table = result.bundle.explain(rows, background)

        assert list(table.columns) == ["prediction", "a", "b", "c"]
        assert len(table) == 3 and table["prediction"].between(0, 1).all()
        assert table[["a", "b", "c"]].abs().to_numpy().sum() > 0
        assert "partial_dependence" in result.diagnostics

    def test_planning_writes_recommendations_the_project_can_return(
        self, binary_frame, tmp_path
    ):
        project = support.make_project(
            binary_frame.head(150), "y", budget=300, directory=tmp_path
        )

        advice = project.recommendations()
        result = project.run()

        assert any(item.topic == "small data" for item in advice)
        written = json.loads(
            (
                result.directory / "diagnostics" / "recommendations.json"
            ).read_text()
        )
        assert [item["topic"] for item in written] == [i.topic for i in advice]

    def test_fit_health_is_recorded_for_the_selected_model_and_each_trial(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()

        health = result.evaluation["health"]
        board = result.leaderboard()

        assert health["verdict"] in {
            "healthy",
            "overfit",
            "underfit",
            "unstable",
        }
        assert set(board["fit_health"]) <= {
            "",
            "healthy",
            "overfit",
            "underfit",
            "unstable",
        }
        assert "training" not in board.columns
        assert all(len(t.training) == len(t.folds) for t in result.trials)

    def test_reliability_checks_run_and_reach_the_report(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()

        assert "slice_performance" in result.diagnostics
        stored = result.directory / "diagnostics"
        # The holistic probes replace the old robustness and adversarial
        # validation reports: I6 corruption and I1 domain drift.
        for name in ("corruption_severity", "drift_domain", "assessment"):
            assert (stored / f"{name}.json").exists()
        page = (result.directory / "report.html").read_text()
        assert "Reliability checks" in page and "Fit health" in page

    def test_regression_bundles_return_calibrated_intervals(self, tmp_path):
        rng = numpy.random.default_rng(11)
        frame = pandas.DataFrame({"x": rng.normal(size=900)})
        frame["y"] = 4 * frame.x + rng.normal(0, 1.0, 900)
        result = support.make_project(
            frame, "y", budget=300, directory=tmp_path
        ).run()

        new = pandas.DataFrame({"x": rng.normal(size=3000)})
        truth = 4 * new.x + rng.normal(0, 1.0, 3000)
        narrow = result.bundle.interval(new, coverage=0.5)
        wide = result.bundle.interval(new, coverage=0.95)

        covered_wide = (
            (truth >= wide["lower"]) & (truth <= wide["upper"])
        ).mean()
        assert covered_wide > 0.9
        assert (wide["upper"] - wide["lower"]).mean() > (
            narrow["upper"] - narrow["lower"]
        ).mean()
        with pytest.raises(errors.ArtifactError, match="classification"):
            result.bundle.sets(new)

    def test_classification_bundles_return_prediction_sets_that_survive_saving(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()
        result.bundle.save(tmp_path / "model")
        reloaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "model", trusted=True
        )
        rows = binary_frame.drop(columns="y")

        sets = reloaded.sets(rows, coverage=0.9)
        covered = numpy.mean(
            [
                label in s
                for label, s in zip(binary_frame["y"], sets, strict=True)
            ]
        )

        assert covered > 0.85
        assert sets == result.bundle.sets(rows, coverage=0.9)
        by_class = reloaded.sets(rows, coverage=0.9, conditional="class")
        for label in sorted(set(binary_frame["y"])):
            rows_of_class = (binary_frame["y"] == label).to_numpy()
            inside = [
                label in s
                for s, keep in zip(by_class, rows_of_class, strict=True)
                if keep
            ]
            assert numpy.mean(inside) > 0.8
        with pytest.raises(errors.ArtifactError, match="regression"):
            reloaded.interval(rows)

    @staticmethod
    def series_frame(rows=600, seed=8):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "when": pandas.date_range("2024-01-01", periods=rows, freq="h"),
                "demand": rng.normal(size=rows).cumsum(),
            }
        )
        # `report` describes the previous 3 rows' outcome and becomes known
        # only 3 rows later; using it undelayed would leak the future.
        frame["y"] = (frame["demand"].diff().shift(-1) > 0).astype(int)
        frame["report"] = frame["y"]
        return frame.dropna().reset_index(drop=True)

    def test_rolling_validation_runs_end_to_end_with_a_time_aware_report(
        self, tmp_path
    ):
        frame = self.series_frame()
        result = support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            timestamp="when",
            validation="rolling",
            folds=3,
            span=60,
            window=200,
            excluded=["report"],
        ).run()

        manifest = json.loads(
            (result.directory / "validation_manifest.json").read_text()
        )
        assert manifest["strategy"] == "rolling" and len(manifest["folds"]) == 3
        assert result.evaluation["confidence"]["note"]

    def test_a_delayed_column_is_used_only_through_its_lagged_copy(
        self, tmp_path
    ):
        frame = self.series_frame()
        project = support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            timestamp="when",
            delays={"report": 3},
        )
        result = project.run()

        features = result.profile.plan
        assert "report" not in features.numeric
        assert "report" in project.spec.data.excluded
        assert any(
            n.name == "report__available" for n in project.spec.derivation.nodes
        )
        assert "report__available" in result.bundle.features or (
            "report__available" in result.bundle.schema.derived
        )

    def test_datetime_features_train_and_predict_from_raw_timestamps(
        self, tmp_path
    ):
        rng = numpy.random.default_rng(14)
        rows = 700
        frame = pandas.DataFrame(
            {
                "seen": pandas.date_range(
                    "2023-01-01", periods=rows, freq="7h"
                ),
                "x": rng.normal(size=rows),
            }
        )
        frame["y"] = (
            frame["seen"].dt.dayofweek.isin([5, 6]).astype(int)
            + (rng.random(rows) < 0.05)
        ).clip(0, 1)
        result = support.make_project(
            frame, "y", budget=300, directory=tmp_path
        ).run()

        assert result.evaluation["metrics"]["roc_auc"] > 0.9
        as_text = (
            frame.drop(columns="y")
            .head(12)
            .assign(seen=lambda d: d["seen"].astype(str))
        )
        numpy.testing.assert_array_equal(
            result.bundle.predict(as_text),
            result.bundle.predict(frame.drop(columns="y").head(12)),
        )

    def test_free_text_is_encoded_and_scored_from_raw_strings(self, tmp_path):
        rng = numpy.random.default_rng(31)
        good = [
            "great product works well",
            "love it fantastic quality",
            "excellent value recommend",
        ]
        bad = [
            "terrible broke after day",
            "awful waste of money",
            "poor quality disappointed refund",
        ]
        rows = 600
        label = rng.integers(0, 2, rows)
        frame = pandas.DataFrame(
            {
                "review": [
                    f"{rng.choice(good if y else bad)} number {i} thanks"
                    for i, y in enumerate(label)
                ],
                "price": rng.normal(size=rows),
                "y": label,
            }
        )
        result = support.make_project(
            frame, "y", budget=300, directory=tmp_path
        ).run()

        assert "review" in result.profile.plan.text
        assert result.evaluation["metrics"]["roc_auc"] > 0.95
        fresh = pandas.DataFrame(
            {
                "review": ["great product recommend", "awful waste refund"],
                "price": [0.0, 0.0],
            }
        )
        assert list(result.bundle.predict(fresh)) == [1, 0]

    def test_the_fairness_probes_read_the_sensitive_columns(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame,
            "y",
            budget=300,
            directory=tmp_path,
            fairness=tasks.Fairness(sensitive=["c"]),
        ).run()

        assert "fairness" not in result.diagnostics
        stored = result.directory / "diagnostics"
        parity = json.loads((stored / "fairness_parity.json").read_text())
        assert parity["ids"] == ["C1"]
        assert parity["reason"] != "sensitive not declared"

    def test_bundles_flag_rows_unlike_the_training_data_and_keep_the_detector(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()
        rows = binary_frame.drop(columns="y").head(5).copy()
        rows.loc[rows.index[0], "b"] = 500.0

        flags = result.bundle.atypical(rows)["out_of_distribution"]
        scored = result.bundle.score(rows)
        result.bundle.save(tmp_path / "net")
        reloaded = scmle.artifacts.bundle.Bundle.load(
            tmp_path / "net", trusted=True
        )

        assert bool(flags.iloc[0]) is True
        assert scored["out_of_distribution"][0] is True
        assert reloaded.atypical(rows)["out_of_distribution"].tolist() == (
            flags.tolist()
        )

    def test_the_run_reports_whether_more_data_would_help(
        self, binary_frame, tmp_path
    ):
        result = support.make_project(
            binary_frame, "y", budget=300, directory=tmp_path
        ).run()

        curve = result.evaluation["learning"]
        assert curve["verdict"] in {
            "more data likely helps",
            "plateau",
            "unclear",
        }
        assert len(curve["sizes"]) == 5 and curve["sizes"] == sorted(
            curve["sizes"]
        )
        assert (
            "Learning curve" in (result.directory / "report.html").read_text()
        )
