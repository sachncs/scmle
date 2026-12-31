"""The feature graph inside real runs: fitting, packaging and inference."""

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


class FeatureGraphRuns:
    """Fixtures and helpers the feature graph runs tests share."""

    @staticmethod
    def node(name, op, inputs, **params):
        return tasks.Node(name=name, op=op, inputs=list(inputs), params=params)


GRAPH = tasks.Derivation(
    nodes=[
        FeatureGraphRuns.node("unit_price", "ratio", ["price", "area"]),
        FeatureGraphRuns.node("log_unit", "log1p", ["unit_price"]),
        FeatureGraphRuns.node("month", "datepart", ["when"], part="month"),
        FeatureGraphRuns.node("area_band", "bin", ["area"], bins=4),
        FeatureGraphRuns.node(
            "price_clip", "clip", ["price"], lower=0.02, upper=0.98
        ),
    ]
)


SERIES = tasks.Derivation(
    nodes=[
        FeatureGraphRuns.node("load_prev", "lag", ["load"], k=1),
        FeatureGraphRuns.node("load_change", "diff", ["load"], k=1),
        FeatureGraphRuns.node("load_avg3", "rolling_mean", ["load"], window=3),
        FeatureGraphRuns.node(
            "hour_proxy", "datepart", ["day"], part="dayofweek"
        ),
    ]
)


class TestFeatureGraphRuns:
    """The feature graph runs tests."""

    @staticmethod
    def graph_frame(rows=700, seed=0):
        rng = numpy.random.default_rng(seed)
        price = numpy.exp(rng.normal(3, 1, rows))
        area = numpy.exp(rng.normal(4, 0.5, rows))
        when = pandas.date_range("2024-01-01", periods=rows, freq="6h")
        frame = pandas.DataFrame(
            {
                "price": price,
                "area": area,
                "when": when,
                "seg": rng.choice(["x", "y"], rows),
            }
        )
        unit = (
            price / area
        )  # the signal is a *ratio*, invisible to simple models
        frame["y"] = (
            numpy.log(unit) + 0.3 * (when.month % 2) + rng.normal(0, 0.3, rows)
            > numpy.log(unit).mean()
        ).astype(int)
        return frame

    @staticmethod
    def run(frame, tmp_path, graph=GRAPH, models=None, **kwargs):
        project = support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            graph=graph,
            **kwargs,
        )
        if models is None:
            return project.run()
        plan = dataclasses.replace(project.plan(), candidates=tuple(models))
        return project.run(plan)

    @staticmethod
    def interaction_frame(rows=800, seed=3):
        """The label is the sign of x1 * x2: invisible to any linear model."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"x1": rng.normal(size=rows), "x2": rng.normal(size=rows)}
        )
        frame["when"] = pandas.date_range("2024-01-01", periods=rows, freq="h")
        frame["y"] = (
            frame.x1 * frame.x2 + rng.normal(0, 0.1, rows) > 0
        ).astype(int)
        return frame

    def test_derived_features_are_used_and_inference_needs_only_raw_columns(
        self,
        tmp_path,
    ):
        frame = self.interaction_frame()
        graph = tasks.Derivation(
            nodes=[
                FeatureGraphRuns.node("cross", "product", ["x1", "x2"]),
                FeatureGraphRuns.node(
                    "month", "datepart", ["when"], part="month"
                ),
            ]
        )
        linear = ("dummy", "logistic_regression")
        result = self.run(frame, tmp_path / "with", graph=graph, models=linear)
        plain = self.run(
            frame,
            tmp_path / "without",
            graph=tasks.Derivation(),
            models=linear,
        )
        plan = result.profile.plan
        assert {"cross", "month"} <= set(plan.numeric)
        assert "when" in plan.extras
        assert set(result.bundle.features) == {"x1", "x2", "when"}
        assert "cross" not in result.bundle.features  # computed, not supplied
        with_graph = result.evaluation["metrics"]["roc_auc"]
        without = plain.evaluation["metrics"]["roc_auc"]
        assert (
            without < 0.6 and with_graph > 0.95
        )  # XOR is linear in the product
        raw = frame.drop(columns=["y"])
        assert len(result.bundle.predict(raw)) == len(frame)
        with pytest.raises(errors.SchemaError, match="missing"):
            result.bundle.predict(raw.drop(columns=["when"]))

    def test_bundle_with_a_graph_roundtrips_and_records_its_fingerprint(
        self, tmp_path
    ):
        frame = self.graph_frame()
        result = self.run(frame, tmp_path)
        loaded = scmle.artifacts.bundle.Bundle.load(
            result.bundle.save(tmp_path / "export"), trusted=True
        )
        raw = frame.drop(columns=["y"])
        numpy.testing.assert_allclose(
            loaded.predict_proba(raw), result.bundle.predict_proba(raw)
        )
        assert loaded.schema.digests["graph"] == GRAPH.fingerprint()
        events = (result.directory / "events.jsonl").read_text().splitlines()
        graph_events = [
            json.loads(e)
            for e in events
            if json.loads(e)["kind"] == "features.graph"
        ]
        assert graph_events[0]["data"]["fingerprint"] == GRAPH.fingerprint()
        assert len(graph_events[0]["data"]["nodes"]) == 5

    def test_fitted_nodes_are_learned_from_the_rows_the_model_was_fitted_on(
        self,
        tmp_path,
    ):
        # The served model is the choice refit on the development and test rows
        # once the test is scored (`evaluation.json` `shipped`); the scored fit
        # never sees the test rows (test_unit_stagesrun).
        frame = self.graph_frame()
        result = self.run(frame, tmp_path)
        manifest = json.loads(
            (result.directory / "validation_manifest.json").read_text()
        )
        shipped = result.evaluation["shipped"]
        rows = list(manifest["training"])
        if shipped["refit"]:
            rows += list(manifest["test"])
        assert shipped["rows"] == len(rows)
        fitted = frame.iloc[rows]
        final = result.bundle.pipeline
        while not hasattr(final, "named_steps") and hasattr(
            final, "estimator_"
        ):
            final = final.estimator_
        if (
            not hasattr(final, "named_steps")
            or "graph" not in final.named_steps
        ):
            pytest.skip("final estimator hides the graph step")
        states = final.named_steps["graph"].states_
        low, high = numpy.quantile(fitted["price"], [0.02, 0.98])
        assert states["price_clip"] == pytest.approx((low, high))
        development = frame.iloc[manifest["training"]]
        learned = numpy.quantile(development["price"], [0.02, 0.98])
        assert shipped["refit"] != numpy.allclose(states["price_clip"], learned)

    def test_a_different_graph_is_a_different_configuration(self, tmp_path):
        frame = self.graph_frame()
        other = tasks.Derivation(
            nodes=[
                FeatureGraphRuns.node(
                    "unit_price", "difference", ["price", "area"]
                )
            ]
        )
        one, two = (
            self.run(frame, tmp_path / "a"),
            self.run(frame, tmp_path / "b", graph=other),
        )
        first = json.loads((one.directory / "config.json").read_text())
        second = json.loads((two.directory / "config.json").read_text())
        assert first["derivation"] != second["derivation"]

    def test_invalid_graphs_are_refused_before_training(self, tmp_path):
        frame = self.graph_frame()
        bad = tasks.Derivation(
            nodes=[FeatureGraphRuns.node("oops", "log1p", ["not_a_column"])]
        )
        with pytest.raises(
            errors.ConfigError, match="unknown columns"
        ) as caught:
            self.run(frame, tmp_path, graph=bad)
        events_path = (
            pathlib.Path(caught.value.details["run_dir"]) / "events.jsonl"
        )
        last = json.loads(events_path.read_text().splitlines()[-1])
        assert last["kind"] == "state.FAILED"
        leaky = tasks.Derivation(
            nodes=[FeatureGraphRuns.node("t", "square", ["y"])]
        )
        with pytest.raises(errors.ConfigError, match="target"):
            self.run(frame, tmp_path / "leak", graph=leaky)

    @staticmethod
    def series_frame(entities=25, steps=40, seed=1):
        rng = numpy.random.default_rng(seed)
        rows = []
        for entity in range(entities):
            level = rng.normal(0, 1)
            for step in range(steps):
                level = 0.8 * level + rng.normal(0, 0.5)
                rows.append(
                    {
                        "unit": f"u{entity}",
                        "day": pandas.Timestamp("2024-01-01")
                        + pandas.Timedelta(days=step),
                        "load": level,
                        "extra": rng.normal(),
                    }
                )
        frame = (
            pandas.DataFrame(rows)
            .sample(frac=1, random_state=0)
            .reset_index(drop=True)
        )
        ordered = frame.sort_values(["unit", "day"])
        next_load = ordered.groupby("unit")["load"].shift(
            -1
        )  # outcome known only afterwards
        frame["y"] = (
            next_load.reindex(frame.index)
            > ordered.groupby("unit")["load"]
            .transform("mean")
            .reindex(frame.index)
        ).astype(int)
        return frame.dropna(subset=["y"])

    @staticmethod
    def run_series(frame, tmp_path, **kwargs):
        return support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            timestamp="day",
            group="unit",
            graph=SERIES,
            validation="group",
            **kwargs,
        ).run()

    def test_time_series_features_are_generated_within_groups_and_scored_with_history(
        self,
        tmp_path,
    ):
        frame = self.series_frame()
        result = self.run_series(frame, tmp_path)
        plan = result.profile.plan
        assert {"load_prev", "load_change", "load_avg3"} <= set(plan.numeric)
        assert [n.name for n in plan.series] == [
            "load_prev",
            "load_change",
            "load_avg3",
        ]
        assert {"unit", "day"} <= set(result.bundle.schema.extras)
        raw = frame.drop(columns=["y"])
        predictions = result.bundle.predict(
            raw
        )  # batch carries its own history
        assert len(predictions) == len(raw)
        batch = raw[raw.unit.isin(["u0", "u1"])]
        assert len(result.bundle.predict(batch)) == len(batch)
        # Features of a row never depend on later rows of the same entity.
        truncated = batch[
            batch.day <= batch.day.sort_values().iloc[len(batch) // 2]
        ]
        full_view = result.bundle.prepare(batch)
        cut_view = result.bundle.prepare(truncated)
        shared = cut_view.index
        pandas.testing.assert_frame_equal(cut_view, full_view.loc[shared])

    def test_search_is_invariant_to_future_target_rewrites_with_a_graph(
        self, tmp_path
    ):
        frame = self.series_frame()
        first = self.run_series(frame, tmp_path / "a")
        manifest = json.loads(
            (first.directory / "validation_manifest.json").read_text()
        )
        altered = frame.copy()
        rng = numpy.random.default_rng(5)
        test_rows = frame.index[manifest["test"]]
        altered.loc[test_rows, "y"] = rng.permutation(
            altered.loc[test_rows, "y"].to_numpy()
        )
        altered.loc[test_rows, "load"] = rng.normal(9, 1, len(test_rows))
        second = self.run_series(altered, tmp_path / "b")
        assert [t.params for t in first.trials] == [
            t.params for t in second.trials
        ]
        for a, b in zip(first.trials, second.trials, strict=True):
            assert a.folds == pytest.approx(b.folds)

    def test_a_single_new_record_gets_lag_and_rolling_values_from_stored_history(
        self,
        tmp_path,
    ):
        # Enforces docs/TUTORIAL.md:142.
        frame = self.series_frame()
        result = self.run_series(frame, tmp_path)
        raw = frame.drop(columns=["y"])
        unit = raw[raw.unit == "u3"].sort_values("day")
        last, history = unit.iloc[[-1]], unit.iloc[:-1]
        # A new day after everything the model saw: the record arrives alone.
        new = last.copy()
        new["day"] = last.day + pandas.Timedelta(days=1)
        new["load"] = 0.5
        alone = result.bundle.prepare(new)
        assert (
            alone[["load_prev", "load_change", "load_avg3"]].notna().all().all()
        )
        # It equals the features computed with the full history in the batch.
        together = result.bundle.prepare(pandas.concat([unit, new]))
        expected = together.iloc[[-1]]
        pandas.testing.assert_frame_equal(
            alone.reset_index(drop=True), expected.reset_index(drop=True)
        )
        assert alone["load_prev"].iloc[0] == pytest.approx(last["load"].iloc[0])
        assert len(history) > 0

    def test_history_survives_save_and_load_and_tampering_is_detected(
        self, tmp_path
    ):
        result = self.run_series(self.series_frame(), tmp_path / "run")
        from scmle.artifacts import bundle

        directory = tmp_path / "saved"
        result.bundle.save(directory)
        assert (directory / bundle.HISTORY_FILE).exists()
        loaded = bundle.Bundle.load(directory, trusted=True)
        pandas.testing.assert_frame_equal(loaded.history, result.bundle.history)
        (directory / bundle.HISTORY_FILE).write_bytes(b"tampered")
        with pytest.raises(errors.ArtifactError, match="series history"):
            bundle.Bundle.load(directory, trusted=True)

    def test_serving_remembers_records_so_the_next_single_record_sees_them(
        self,
        tmp_path,
    ):
        # Enforces docs/TUTORIAL.md:142.
        from scmle.serving import server

        result = self.run_series(self.series_frame(), tmp_path)
        adapter = server.Batcher(result.bundle)
        raw = self.series_frame().drop(columns=["y"])
        last_day = raw.day.max()
        first = raw[raw.unit == "u1"].iloc[[0]].copy()
        first["day"] = last_day + pandas.Timedelta(days=1)
        first["load"] = 7.0
        adapter.respond(first.to_dict(orient="records"))
        second = first.copy()
        second["day"] = last_day + pandas.Timedelta(days=2)
        second["load"] = 1.0
        view = result.bundle.prepare(second)
        assert view["load_prev"].iloc[0] == pytest.approx(7.0)
