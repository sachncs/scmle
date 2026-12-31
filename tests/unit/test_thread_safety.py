"""Concurrency tests: the public API is safe to call from several threads.

Every test starts its workers behind a barrier so they begin together, then
asserts a deterministic outcome (no exception, no lost update, results equal
to a sequential run). The interpreter is free-threaded, so these are real
data races, not simulated ones.
"""

import collections
from collections.abc import Callable
import copy
import dataclasses
import json
import os
import sqlite3
import sys
import threading
import time
from typing import Any

import numpy
import pandas
import pytest
from sklearn import naive_bayes
import support

import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import observability
from scmle.contracts import tasks
from scmle.evaluation import metrics
import scmle.evaluation.metrics
from scmle.governance import keyring
import scmle.governance.registry
import scmle.models.custom
import scmle.models.registry
from scmle.monitoring import alerts
from scmle.monitoring import events
from scmle.monitoring import incidents
from scmle.monitoring import shadow
from scmle.monitoring import slo
from scmle.operations import lifecycle
from scmle.runtime import launcher
from scmle.runtime import plugins
from scmle.runtime import worker
from scmle.storage import stores

THREADS = 8
APPROVAL_KEY = "thread-safety-key"


class TestThreadSafety:
    """The thread safety tests."""

    @staticmethod
    def run_together(
        count: int, work: Callable[[int], Any]
    ) -> tuple[list[Any], list[BaseException]]:
        """Runs `work(index)` in `count` threads released by one barrier.

        Returns:
            Results (None for a failed worker) and the exceptions raised.
        """
        barrier = threading.Barrier(count)
        results: list[Any] = [None] * count
        failures: list[BaseException] = []
        guard = threading.Lock()

        def target(index: int) -> None:
            try:
                barrier.wait(timeout=30)
                results[index] = work(index)
            except BaseException as error:  # noqa: BLE001 -- reported to the test, not lost
                with guard:
                    failures.append(error)

        threads = [
            threading.Thread(target=target, args=(index,))
            for index in range(count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in threads), "deadlock"
        return results, failures

    @staticmethod
    def failures_of(
        count: int, work: Callable[[int], Any]
    ) -> list[BaseException]:
        """Runs `work` in `count` threads together; returns only the failures."""
        return TestThreadSafety.run_together(count, work)[1]

    @staticmethod
    def frame(rows: int = 200, seed: int = 0) -> pandas.DataFrame:
        """A small separable binary problem."""
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        data["y"] = (data.a + data.b + rng.normal(0, 0.5, rows) > 0).astype(int)
        return data

    @pytest.fixture(autouse=True)
    def clean_registries(self):
        """Removes whatever these tests register."""
        yield
        for name in list(plugins.REGISTRY.entries(plugins.Kind.ESTIMATORS)):
            if name.startswith("ts_"):
                plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, name)
        for name in list(metrics.CATALOG.metrics):
            if name.startswith("ts_"):
                metrics.CATALOG.unregister(name)

    # --- estimator and metric registries -------------------------------------

    def test_concurrent_register_estimator_keeps_every_registration(self):
        def work(index):
            name = f"ts_nb_{index}"
            scmle.models.custom.Registration(
                name=name, classifier=naive_bayes.GaussianNB
            ).register()
            return name

        names, failures = self.run_together(THREADS, work)

        assert not failures
        built = scmle.models.registry.Catalog.stock()
        assert set(names) <= set(built.adapters)

    def test_register_same_estimator_name_has_exactly_one_winner(self):
        def work(index):
            scmle.models.custom.Registration(
                name="ts_same", classifier=naive_bayes.GaussianNB
            ).register()

        for round_number in range(5):
            plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, "ts_same")
            failures = self.failures_of(THREADS, work)
            winners = THREADS - len(failures)
            assert winners == 1, (round_number, winners)
            assert all(isinstance(f, errors.ConfigError) for f in failures)

    def test_builtin_name_check_does_not_hide_registered_estimators(self):
        scmle.models.custom.Registration(
            name="ts_persist", classifier=naive_bayes.GaussianNB
        ).register()
        stop = threading.Event()

        def churn(index):
            if index == 0:
                for round_number in range(40):  # noqa: B007
                    scmle.models.registry.Catalog.inventory()
                stop.set()
                return True
            missing = 0
            while not stop.is_set():
                adapters = scmle.models.registry.Catalog.stock().adapters
                missing += "ts_persist" not in adapters
            return missing

        results, failures = self.run_together(4, churn)

        assert not failures
        assert results[1:] == [0, 0, 0]

    def test_register_unregister_and_lookup_never_raise(self):
        def work(index):
            name = f"ts_churn_{index}"
            for round_number in range(15):  # noqa: B007
                scmle.models.custom.Registration(
                    name=name, classifier=naive_bayes.GaussianNB
                ).register(replace=True)
                scmle.models.registry.Catalog.stock().get(name)
                plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, name)

        failures = self.failures_of(4, work)

        assert not failures

    @staticmethod
    def score(truth, predicted):
        """A module-level metric function."""
        return float(
            numpy.mean(numpy.asarray(truth) == numpy.asarray(predicted))
        )

    def test_concurrent_register_metric_and_lookup(self):
        def work(index):
            name = f"ts_metric_{index}"
            scmle.evaluation.metrics.CATALOG.enrol(
                name, self.score, maximize=True
            )
            for round_number in range(50):  # noqa: B007
                sorted(metrics.CATALOG.metrics)
                metrics.CATALOG.resolve(name, tasks.Task.BINARY)
            return name

        names, failures = self.run_together(THREADS, work)

        assert not failures
        for name in names:
            assert name in metrics.CATALOG.reported[tasks.Task.BINARY]

    def test_register_same_metric_name_has_exactly_one_winner(self):
        def work(index):
            scmle.evaluation.metrics.CATALOG.enrol(
                "ts_metric_same", self.score, maximize=True
            )

        for round_number in range(5):  # noqa: B007
            metrics.CATALOG.unregister("ts_metric_same")
            failures = self.failures_of(THREADS, work)
            assert len(failures) == THREADS - 1

    def test_metric_unregister_during_report_names_update_is_consistent(self):
        def work(index):
            name = f"ts_metric_c{index}"
            for round_number in range(40):  # noqa: B007
                scmle.evaluation.metrics.CATALOG.enrol(
                    name, self.score, True, replace=True
                )
                metrics.CATALOG.unregister(name)

        failures = self.failures_of(THREADS, work)

        assert not failures
        for names in metrics.CATALOG.reported.values():
            assert not [n for n in names if n.startswith("ts_metric_c")]

    # --- projects, bundles ----------------------------------------------------

    @staticmethod
    def small_project(data, output_dir):
        """A cooperative project with a small real search."""
        return support.make_project(
            data,
            "y",
            directory=output_dir,
            seed=7,
            search=tasks.Search(leaders=1, configurations=2),
            budget=300,
        )

    @pytest.fixture(scope="module")
    def sequential_results(self, tmp_path_factory):
        """The same two runs, one after another."""
        root = tmp_path_factory.mktemp("sequential")
        out = []
        for index in range(2):
            result = self.small_project(
                self.frame(seed=index), root / str(index)
            ).run()
            out.append(
                (
                    result.model,
                    result.evaluation["metrics"],
                    result.bundle.predict(self.frame(60, seed=99)),
                )
            )
        return out

    def test_parallel_projects_match_sequential_runs(
        self, tmp_path, sequential_results
    ):
        shared = tmp_path / "runs"

        def work(index):
            result = self.small_project(self.frame(seed=index), shared).run()
            return (
                result.model,
                result.evaluation["metrics"],
                result.bundle.predict(self.frame(60, seed=99)),
                result.directory,
            )

        outcomes, failures = self.run_together(2, work)

        assert not failures
        for index, (model, test, predicted, run_dir) in enumerate(outcomes):  # noqa: B007
            want_model, want_test, want_predicted = sequential_results[index]
            assert model == want_model
            assert test == pytest.approx(want_test)
            numpy.testing.assert_array_equal(predicted, want_predicted)
        run_dirs = {str(outcome[3]) for outcome in outcomes}
        assert len(run_dirs) == 2
        with sqlite3.connect(shared / "experiments.sqlite") as connection:
            rows = connection.execute("SELECT run_id FROM runs").fetchall()
        assert len({row[0] for row in rows}) == 2

    def test_parallel_plan_calls_agree(self):
        project = support.make_project(self.frame(), "y")
        want = repr(project.plan())

        def work(index):
            return repr(project.plan())

        outcomes, failures = self.run_together(3, work)

        assert not failures
        assert outcomes == [want] * 3

    @pytest.fixture(scope="module")
    def trained(self, tmp_path_factory):
        """One small fitted run, reused by the read-only tests."""
        out = tmp_path_factory.mktemp("trained")
        return self.small_project(self.frame(), out).run()

    def test_concurrent_predict_on_one_bundle_matches_sequential(self, trained):
        bundle = trained.bundle
        batches = [
            self.frame(40 + index, seed=50 + index) for index in range(THREADS)
        ]
        want = [bundle.predict(batch) for batch in batches]
        want_proba = [bundle.predict_proba(batch) for batch in batches]

        def work(index):
            return [
                (
                    bundle.predict(batches[index]),
                    bundle.predict_proba(batches[index]),
                )
                for round_number in range(10)
            ]

        outcomes, failures = self.run_together(THREADS, work)

        assert not failures
        for index, rounds in enumerate(outcomes):
            for labels, probabilities in rounds:
                numpy.testing.assert_array_equal(labels, want[index])
                numpy.testing.assert_allclose(probabilities, want_proba[index])

    def test_concurrent_load_model_and_predict(self, trained, tmp_path):
        directory = trained.bundle.save(tmp_path / "export")
        data = self.frame(50, seed=3)
        want = trained.bundle.predict(data)

        def work(index):
            model = scmle.artifacts.bundle.Bundle.load(directory, trusted=True)
            return model.predict(data), scmle.artifacts.bundle.Bundle.load(
                directory, trusted=True
            ).predict(data)

        outcomes, failures = self.run_together(4, work)

        assert not failures
        for first, second in outcomes:
            numpy.testing.assert_array_equal(first, want)
            numpy.testing.assert_array_equal(second, want)

    # --- stores ---------------------------------------------------------------

    @staticmethod
    def legacy_database(path):
        """A database from before the later columns were added."""
        with sqlite3.connect(path) as connection:
            connection.executescript(
                "CREATE TABLE runs (run_id TEXT PRIMARY KEY, "
                "config_hash TEXT NOT NULL, state TEXT NOT NULL, "
                "started_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                "run_dir TEXT, dataset_id TEXT, data_hash TEXT, "
                "split_fingerprint TEXT, selected_model TEXT, metric TEXT, "
                "cv_score REAL, test_metrics TEXT);"
                "CREATE TABLE trials (run_id TEXT NOT NULL, "
                "trial_id TEXT NOT NULL, model_name TEXT NOT NULL, "
                "status TEXT NOT NULL, metric TEXT, score_mean REAL, "
                "score_std REAL, fit_seconds REAL, params TEXT, "
                "fold_scores TEXT, error TEXT, PRIMARY KEY (run_id, trial_id));"
            )
        sqlite3.connect(path).close()

    def test_concurrent_store_open_refuses_an_old_layout_in_every_thread(
        self, tmp_path
    ):
        path = tmp_path / "legacy.sqlite"
        self.legacy_database(path)

        def work(index):
            return stores.Sqlite(path)

        opened, failures = self.run_together(THREADS, work)

        assert opened == [None] * THREADS
        assert len(failures) == THREADS
        for failure in failures:
            assert isinstance(failure, errors.ArtifactError)
            assert "reads only the current layout" in str(failure)

    def test_concurrent_store_writes_are_all_recorded(self, tmp_path):
        store = stores.Sqlite(tmp_path / "tracking.sqlite")
        per_thread = 20

        def work(index):
            run_id = f"run_{index}"
            store.commence(
                run_id, "hash", str(tmp_path), "2026-01-01T00:00:00Z"
            )
            for number in range(per_thread):
                store.transcribe(
                    run_id,
                    experiments.Trial(
                        identifier=f"t{number}",
                        model="m",
                        status=experiments.Termination.OK,
                        metric="accuracy",
                        score=0.5,
                    ),
                )
                store.revise(run_id, state="RUNNING")
            return run_id

        ids, failures = self.run_together(THREADS, work)

        assert not failures
        assert sorted(row["run_id"] for row in store.runs()) == sorted(ids)
        for run_id in ids:
            assert len(store.trials(run_id)) == per_thread

    @pytest.fixture(scope="module")
    def two_bundles(self, trained, tmp_path_factory):
        """Distinct saved bundles for registry tests."""
        root = tmp_path_factory.mktemp("bundles")
        paths = []
        for index in range(4):
            changed = copy.copy(trained.bundle)
            changed.info = dataclasses.replace(
                trained.bundle.info, version=f"v{index}"
            )
            paths.append(changed.save(root / f"b{index}"))
        return paths

    def test_concurrent_registry_register_assigns_distinct_versions(
        self, two_bundles, tmp_path
    ):
        store = scmle.governance.registry.Registry(tmp_path / "registry")

        def work(index):
            return store.register(
                "churn", two_bundles[index], run_id=f"r{index}", trusted=True
            )

        records, failures = self.run_together(len(two_bundles), work)

        assert not failures
        assert sorted(record.version for record in records) == [1, 2, 3, 4]
        listed = store.versions("churn")
        assert [record.version for record in listed] == [1, 2, 3, 4]
        audit = (
            tmp_path / "registry" / scmle.governance.registry.AUDIT_FILE
        ).read_text()
        assert len(audit.splitlines()) == 4

    def test_concurrent_registry_same_bundle_registers_once(
        self, two_bundles, tmp_path
    ):
        store = scmle.governance.registry.Registry(tmp_path / "registry")

        def work(index):
            return store.register("churn", two_bundles[0], trusted=True)

        records, failures = self.run_together(THREADS, work)

        assert not failures
        assert {record.version for record in records} == {1}
        assert len(store.versions("churn")) == 1

    def test_concurrent_alias_moves_do_not_corrupt_the_index(
        self, two_bundles, tmp_path
    ):
        store = scmle.governance.registry.Registry(tmp_path / "registry")
        for index in range(len(two_bundles)):
            store.register("churn", two_bundles[index], trusted=True)

        def work(index):
            for round_number in range(10):  # noqa: B007
                store.promote("churn", index + 1, f"stage_{index}")
                store.aliases("churn")

        failures = self.failures_of(len(two_bundles), work)

        assert not failures
        assert store.aliases("churn") == {
            f"stage_{index}": index + 1 for index in range(len(two_bundles))
        }

    def test_concurrent_lifecycle_state_writes(self, tmp_path):
        store = scmle.governance.registry.Registry(tmp_path / "registry")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "w"))

        def work(index):
            for round_number in range(25):  # noqa: B007
                manager.persist(
                    {"last_digest": str(index), "rows_since_attempt": index}
                )
                manager.recall()

        failures = self.failures_of(THREADS, work)

        assert not failures
        assert manager.recall()["rows_since_attempt"] in range(THREADS)

    # --- monitoring journals --------------------------------------------------

    @staticmethod
    def breach() -> slo.Assessment:
        """A breached latency SLO evaluation."""
        target = slo.Slo(
            name="latency",
            metric="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            maximum=250.0,
            window=7,
            samples=1,
            owner="ml-on-call",
            runbook="https://runbooks.example/latency",
            route="on-call",
        )
        sample = observability.Sample(
            name="p95_latency_ms",
            kind=observability.Indicator.LATENCY,
            value=400.0,
            unit="ms",
            timestamp="2026-10-20T12:00:00+00:00",
        )
        return slo.Assessment.evaluate(
            target, (sample,), observed_at="2026-10-20T12:00:00+00:00"
        )

    def test_concurrent_incident_open_keeps_a_valid_chain(self, tmp_path):
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        evaluation = self.breach()

        def work(index):
            return workflow.open(
                evaluation,
                opened_at="2026-10-20T12:01:00+00:00",
                run_id="run-1",
                rollback_target="previous",
            )

        opened, failures = self.run_together(THREADS, work)

        assert not failures
        assert len({incident.identifier for incident in opened}) == 1
        assert len(workflow.read()) == 1

    def test_concurrent_incident_transitions_keep_a_valid_chain(self, tmp_path):
        workflow = incidents.Incidents(tmp_path / "incidents.jsonl")
        evaluation = self.breach()
        first = workflow.open(
            evaluation,
            opened_at="2026-10-20T12:01:00+00:00",
            run_id="run-1",
            rollback_target="previous",
        )

        def work(index):
            workflow.acknowledge(
                first.identifier,
                actor=f"op{index}",
                acknowledged_at="2026-10-20T12:02:00+00:00",
            )

        failures = self.failures_of(THREADS, work)

        assert not failures
        assert [e["event_type"] for e in workflow.read()] == [
            "opened",
            "acknowledged",
        ]

    def test_concurrent_alert_dispatch_delivers_once(self, tmp_path):
        sink_path = tmp_path / "sink.jsonl"
        dispatcher = alerts.Dispatcher(
            {"on-call": alerts.Jsonl(sink_path)},
            tmp_path / "deliveries.jsonl",
        )
        alert = alerts.Alert.assemble(
            route="on-call",
            severity="high",
            title="model SLO breached",
            details={"run_id": "run-1"},
            evidence={"slo_status": "breached"},
            created_at="2026-10-20T12:00:00+00:00",
        )

        outcomes, failures = self.run_together(
            THREADS, lambda index: dispatcher.dispatch(alert)
        )

        assert not failures
        counts = collections.Counter(delivery.status for delivery in outcomes)
        assert counts["delivered"] == 1
        assert len(sink_path.read_text().splitlines()) == 1

    def test_concurrent_prediction_log_appends_whole_lines(self, tmp_path):
        log = events.Journal(tmp_path / "log.jsonl")
        payload = {"event_id": "x", "blob": "z" * 20000}

        def work(index):
            for number in range(20):
                log.append(
                    "prediction", {**payload, "event_id": f"{index}-{number}"}
                )

        failures = self.failures_of(THREADS, work)

        assert not failures
        lines = (tmp_path / "log.jsonl").read_text().splitlines()
        assert len(lines) == THREADS * 20
        assert len({json.loads(line)["event_id"] for line in lines}) == len(
            lines
        )

    def test_shadow_evaluator_keeps_observations_aligned(self, trained):
        bundle = trained.bundle
        evaluator = shadow.Understudy(bundle, bundle)
        batches = [
            self.frame(10 + index, seed=70 + index) for index in range(THREADS)
        ]

        def work(index):
            for round_number in range(10):  # noqa: B007
                evaluator.observe(batches[index])

        failures = self.failures_of(THREADS, work)

        assert not failures
        sizes = [len(rows) for rows in evaluator.rows]
        assert sizes == [len(out) for out in evaluator.incumbent]
        assert sizes == [len(out) for out in evaluator.output]
        assert len(evaluator.gaps) == len(sizes)
        assert [len(g) for g in evaluator.gaps] == sizes

    def test_key_registry_register_has_exactly_one_winner(self):
        registry = keyring.Keyring()
        record = keyring.Credential(
            key_id="k1", owner="release", created="2026-01-01T00:00:00+00:00"
        )

        def register(index):
            registry.register(record)

        for round_number in range(5):  # noqa: B007
            registry.records.clear()
            failures = self.failures_of(THREADS, register)
            assert len(failures) == THREADS - 1
            assert all(isinstance(f, ValueError) for f in failures)

    # --- process-wide state ---------------------------------------------------

    def test_forkserver_environment_restores_the_variable(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.delenv(launcher.ACCELERATE_THREADS, raising=False)
        inside = threading.Barrier(THREADS)

        def work(index):
            with launcher.Launcher.preforked():
                inside.wait(timeout=30)
                time.sleep(0.001 * index)  # Stagger the exits only.

        failures = self.failures_of(THREADS, work)

        assert not failures
        assert launcher.ACCELERATE_THREADS not in os.environ

    def test_worker_client_is_a_singleton_per_process(self, monkeypatch):
        created = []

        class Slow(worker.Client):
            """Counts constructions and widens the race window."""

            def __init__(self):
                created.append(self)
                time.sleep(0.01)

            def shutdown(self):
                """Nothing to stop."""

        monkeypatch.setattr(worker.Client, "instances", {})

        clients, failures = self.run_together(
            THREADS, lambda index: Slow.shared()
        )

        assert not failures
        assert len(created) == 1
        assert all(client is clients[0] for client in clients)

    def test_bundle_remember_does_not_lose_rows(self):
        bundle = object.__new__(scmle.artifacts.bundle.Bundle)
        bundle.schema = type(
            "Schema", (), {"series": [1], "group": "g", "time": "t"}
        )()

        class Builder:
            """Keeps every remembered row as the history."""

            historical = ["g", "t", "v"]

            def retain(self, combined):
                return combined

        bundle.history = None
        bundle.assemble = Builder
        bundle.read = lambda data: data
        bundle.lock = threading.RLock()

        def work(index):
            for number in range(30):
                row = index * 1000 + number
                bundle.remember(
                    pandas.DataFrame({"g": [row], "t": [row], "v": [row]})
                )

        failures = self.failures_of(THREADS, work)

        assert not failures
        assert len(bundle.history) == THREADS * 30
