"""Drift, delayed labels, retraining advice and champion-challenger."""

import json

import numpy
import pandas
import pytest
import support

from scmle.contracts import errors
from scmle.contracts import observability
from scmle.monitoring import champion
from scmle.monitoring import events
import scmle.monitoring.monitor


class Monitoring:
    """Fixtures and helpers the monitoring tests share."""

    @staticmethod
    def make_frame(rows, seed, shift=0.0, relabel=False):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows) + shift,
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y", "z"], rows),
            }
        )
        signal = frame.a - shift + 0.5 * frame.b + (frame.c == "x")
        if relabel:
            signal = -signal
        frame["y"] = (signal + rng.normal(scale=0.5, size=rows) > 0.5).astype(
            int
        )
        return frame


class TestMonitoring:
    """The monitoring tests."""

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        directory = tmp_path_factory.mktemp("monitoring")
        frame = Monitoring.make_frame(800, 0)
        return support.make_project(
            frame, "y", budget=300, directory=directory
        ).run()

    def test_stable_data_is_stable(self, trained):
        monitor = scmle.monitoring.monitor.Watcher(trained.bundle)
        report = monitor.assess(Monitoring.make_frame(600, 1).drop(columns="y"))
        assert report.drift.output_status == "stable"
        assert all(f.status == "stable" for f in report.drift.features)
        assert report.recommendation.action == "none"

    def test_a_shifted_feature_is_found_and_ranked_first(self, trained):
        shifted = Monitoring.make_frame(600, 2, shift=2.5).drop(columns="y")
        report = scmle.monitoring.monitor.Watcher(trained.bundle).assess(
            shifted
        )
        worst = report.drift.features[0]
        assert (
            worst.feature == "a" and worst.status == "high" and worst.psi > 0.25
        )
        assert report.recommendation.action in {"investigate", "retrain"}
        assert any("'a'" in reason for reason in report.recommendation.reasons)

    def test_unseen_categories_trigger_investigation(self, trained):
        data = Monitoring.make_frame(500, 3).drop(columns="y")
        data["c"] = numpy.where(
            numpy.arange(500) % 3 == 0, "brand_new", data["c"]
        )
        report = scmle.monitoring.monitor.Watcher(trained.bundle).assess(data)
        category = next(f for f in report.drift.features if f.feature == "c")
        assert category.unseen_rate > 0.2
        assert any("unseen" in r for r in report.recommendation.reasons)

    def test_delayed_labels_are_handled_explicitly(self, trained):
        data = Monitoring.make_frame(600, 4)
        outcomes = data["y"].astype(float).copy()
        outcomes.iloc[100:] = numpy.nan  # labels still pending
        monitor = scmle.monitoring.monitor.Watcher(trained.bundle)
        report = monitor.assess(data.drop(columns="y"), outcomes)
        performance = report.performance
        assert (
            performance.labeled_rows == 100
            and performance.labeled_fraction == pytest.approx(100 / 600)
        )
        assert performance.status in {"ok", "degraded"}
        few = outcomes.copy()
        few.iloc[10:] = numpy.nan
        sparse = monitor.assess(data.drop(columns="y"), few).performance
        assert sparse.status == "insufficient_labels" and sparse.metrics == {}

    def test_concept_drift_is_caught_by_performance_not_features(self, trained):
        flipped = Monitoring.make_frame(800, 5, relabel=True)
        monitor = scmle.monitoring.monitor.Watcher(trained.bundle)
        report = monitor.assess(flipped.drop(columns="y"), flipped["y"])
        assert all(f.status == "stable" for f in report.drift.features)
        assert report.performance.status == "degraded"
        assert report.recommendation.action == "retrain"
        assert any(
            "degraded" in reason for reason in report.recommendation.reasons
        )

    def test_prediction_log_joins_late_outcomes(self, trained, tmp_path):
        log = events.Journal(tmp_path / "log" / "events.jsonl")
        frame = Monitoring.make_frame(60, 6)
        logged = log.chronicle(trained.bundle, frame.drop(columns="y"))
        assert (
            len(logged) == 60
            and logged[0].model_version == trained.bundle.info.version
        )
        assert logged[0].probability is not None
        truth = {
            e.event_id: int(y)
            for e, y in zip(logged[:40], frame["y"][:40], strict=True)
        }
        log.record(truth)
        features, predictions, outcomes = log.load()
        assert len(features) == len(predictions) == len(outcomes) == 60
        assert outcomes.notna().sum() == 40 and outcomes.isna().sum() == 20
        report = scmle.monitoring.monitor.Watcher(trained.bundle).assess(
            features, outcomes
        )
        assert report.performance.labeled_rows == 40

    def test_prediction_log_can_emit_redacted_observability_sidecar(
        self, trained, tmp_path
    ):
        policy = observability.Requirements(
            retention=30,
            signals=(
                observability.Indicator.LATENCY,
                observability.Indicator.ERROR,
            ),
            fields=("features",),
            thresholds={},
        )
        log = events.Journal(
            tmp_path / "log" / "events.jsonl",
            policy=policy,
            run="serve-1",
        )
        frame = Monitoring.make_frame(3, 7).drop(columns="y")
        log.chronicle(trained.bundle, frame, event_ids=["a", "b", "c"])

        records = [
            json.loads(line) for line in log.sidecar.read_text().splitlines()
        ]
        assert [record["request"] for record in records] == ["a", "b", "c"]
        assert all(record["run"] == "serve-1" for record in records)
        assert all(record["outcome"] == "success" for record in records)
        assert all(record["redacted"] == ["features"] for record in records)
        assert all("features" not in record for record in records)

    def test_empty_log_is_empty(self, tmp_path):
        features, predictions, outcomes = events.Journal(
            tmp_path / "none.jsonl"
        ).load()
        assert features.empty and predictions.empty and outcomes.empty

    def test_bundles_without_reference_cannot_be_monitored(self, trained):
        import copy

        bare = copy.copy(trained.bundle)
        bare.reference = None
        with pytest.raises(errors.ArtifactError, match="reference"):
            scmle.monitoring.monitor.Watcher(bare)

    def test_advisor_combines_rules_and_keeps_all_reasons(self):
        drift = scmle.monitoring.monitor.Drift(
            rows=100, features=[], output_psi=0.4, output_status="high"
        )
        performance = scmle.monitoring.monitor.Performance(
            rows=100,
            labeled_rows=100,
            labeled_fraction=1.0,
            metrics={},
            reference_metrics={},
            rise={"roc_auc": -0.3},
            status="degraded",
        )
        verdict = scmle.monitoring.monitor.Recommendation.advise(
            drift, performance, scmle.monitoring.monitor.Thresholds()
        )
        assert verdict.action == "retrain" and len(verdict.reasons) == 2
        calm = scmle.monitoring.monitor.Recommendation.advise(
            scmle.monitoring.monitor.Drift(
                rows=10, features=[], output_psi=0.01, output_status="stable"
            ),
            None,
            scmle.monitoring.monitor.Thresholds(),
        )
        assert calm.action == "none" and calm.reasons == []

    def test_champion_challenger_promotes_only_a_clearly_better_model(
        self, tmp_path
    ):
        train = Monitoring.make_frame(1500, 7)
        strong = support.make_project(
            train, "y", budget=300, directory=tmp_path / "s"
        ).run()
        weak = support.make_project(
            train.drop(columns=["a"]),
            "y",
            budget=300,
            directory=tmp_path / "w",
        ).run()
        holdout = Monitoring.make_frame(1500, 8)
        features = holdout.drop(columns="y")
        promote = champion.Referee(
            weak.bundle, strong.bundle, bootstraps=80
        ).compare(features, holdout["y"])
        assert (
            promote.decision == "promote"
            and promote.advantage > 0
            and promote.interval[0] > 0
        )
        keep = champion.Referee(
            strong.bundle, weak.bundle, bootstraps=80
        ).compare(features, holdout["y"])
        assert keep.decision == "keep" and keep.advantage < 0
        same = champion.Referee(
            strong.bundle, strong.bundle, bootstraps=80
        ).compare(features, holdout["y"])
        assert same.decision == "keep" and same.advantage == pytest.approx(0.0)

    def test_comparison_validates_inputs(self, trained, tmp_path):
        regression = support.make_project(
            Monitoring.make_frame(300, 9).assign(y=lambda f: f.a * 2),
            "y",
            task="regression",
            directory=tmp_path,
        ).run()
        with pytest.raises(errors.ConfigError, match="different tasks"):
            champion.Referee(trained.bundle, regression.bundle)
        pair = champion.Referee(trained.bundle, trained.bundle)
        few = Monitoring.make_frame(10, 10)
        with pytest.raises(errors.ConfigError, match="at least"):
            pair.compare(few.drop(columns="y"), few["y"])

    def test_comparison_resamples_whole_groups_and_time_blocks(
        self, trained, monkeypatch
    ):
        import copy
        import dataclasses

        from scmle.evaluation import bootstrap

        seen = []
        real = bootstrap.Resampler.draw

        def spy(resampler):
            seen.append((resampler.groups is not None, resampler.temporal))
            return real(resampler)

        monkeypatch.setattr(bootstrap.Resampler, "draw", spy)
        holdout = Monitoring.make_frame(300, 12)
        holdout["entity"] = numpy.arange(300) % 20
        holdout["when"] = pandas.date_range("2024-01-01", periods=300, freq="D")
        features = holdout.drop(columns="y")

        clustered = copy.copy(trained.bundle)
        clustered.schema = dataclasses.replace(
            trained.bundle.schema, group="entity"
        )
        champion.Referee(clustered, clustered, bootstraps=5).compare(
            features, holdout["y"]
        )
        assert seen and all(group and not block for group, block in seen)

        seen.clear()
        timed = copy.copy(trained.bundle)
        timed.schema = dataclasses.replace(trained.bundle.schema, time="when")
        champion.Referee(timed, timed, bootstraps=5).compare(
            features, holdout["y"]
        )
        assert seen and all(block and not group for group, block in seen)
