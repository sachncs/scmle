"""Guarantees of docs/ARCHITECTURE.md that no other test enforced."""

import threading

import numpy
import pandas
from sklearn import naive_bayes

from benchmarks.qualification import ingest_worlds
from scmle import durability
from scmle.assurance.ingest import grain
from scmle.assurance.ingest import joins
from scmle.assurance.ingest import profile
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks
import scmle.contracts.metrics
from scmle.data.readers import tabular
from scmle.evaluation import metrics
import scmle.governance.registry
from scmle.models import custom
from scmle.models import registry
from scmle.operations import lifecycle
from scmle.pipeline import planner
from scmle.pipeline import profiler
from scmle.pipeline import rules
from scmle.runtime import plugins


class Broken(models.Model):
    """An adapter whose estimator cannot predict."""

    name = "doc_broken_plugin"
    family = "x"
    capabilities = models.Capabilities(tasks=frozenset({tasks.Task.BINARY}))

    def build(self, task, seed, params=None):
        class Estimator:
            def fit(self, features, target):
                return self

        return Estimator()


class Entry:
    """A stand-in for an `importlib.metadata` entry point."""

    name = "doc_broken_plugin"

    def load(self):
        return Broken


class DocArchitecture:
    """Fixtures and helpers the doc architecture tests share."""

    @staticmethod
    def lock_is_free(lock, wait=1.0):
        """Reports whether another thread can take `lock` within `wait` seconds."""
        taken = []

        def attempt():
            if lock.acquire(timeout=wait):
                lock.release()
                taken.append(True)

        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()
        return bool(taken)


SEEN = []


class Probing(naive_bayes.GaussianNB):
    """A user estimator that checks the registry lock while it fits."""

    def fit(self, features, target, sample_weight=None):
        SEEN.append(DocArchitecture.lock_is_free(plugins.REGISTRY.lock))
        return super().fit(features, target, sample_weight)


class TestDocArchitecture:
    """The doc architecture tests."""

    def test_the_plan_records_included_rejected_and_deferred_techniques(self):
        """Enforces docs/ARCHITECTURE.md:63."""
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"x": rng.normal(size=300), "y": rng.integers(0, 2, 300)}
        )
        spec = tasks.Config(
            data=tasks.Dataset(uri="m", target="y"),
            resources=tasks.Resources(budget=60),
        )
        task = tasks.Task.BINARY
        found = profiler.Profiler(spec).profile(
            frame, tabular.Snapshot(frame=frame).manifest("y"), task
        )
        plan = planner.Planner(registry.Catalog.stock()).plan(
            rules.Situation(spec=spec, profile=found, task=task)
        )
        actions = {d.action for d in plan.decisions}
        assert actions == set(experiments.Edict)
        assert all(d.technique and d.reason for d in plan.decisions)
        included = {
            d.technique
            for d in plan.decisions
            if d.action is experiments.Edict.INCLUDE
        }
        assert set(plan.candidates) <= included

    @staticmethod
    def recorded(monkeypatch):
        """Records every statement `profile.Sql` sends and the rows it got."""
        log = []
        fetch = profile.Sql.fetch

        def spy(self, sql, *arguments, **keywords):
            rows = fetch(self, sql, *arguments, **keywords)
            log.append((sql, rows))
            return rows

        monkeypatch.setattr(profile.Sql, "fetch", spy)
        return log

    def test_table_statistics_are_aggregate_queries_run_in_the_source(
        self,
        monkeypatch,
    ):
        """Enforces docs/ARCHITECTURE.md:105.

        Counts, distinct counts, keys and inclusion all come back as one row of
        aggregates computed by the database; no query returns the table's rows.
        """
        db = ingest_worlds.new_database("aggregates")
        ingest_worlds.load(
            db, "customer", pandas.DataFrame({"id": numpy.arange(1, 41)})
        )
        ingest_worlds.load(
            db,
            "fact",
            pandas.DataFrame(
                {
                    "id": numpy.arange(100),
                    "customer_id": numpy.arange(1, 101) % 40 + 1,
                }
            ),
        )
        log = self.recorded(monkeypatch)
        source = db.source()
        catalog = profile.Catalog.inventory(source, ["customer", "fact"])
        scans = {
            t.name: grain.Lattice(source=source, table=t).search()
            for t in catalog.tables
        }
        graph = joins.Discovery(
            source=source, catalog=catalog, scans=scans
        ).discover()
        assert catalog.table("fact").rows == 100
        assert any(s.keys for s in scans.values())
        assert any(
            link.child_columns == ("customer_id",) for link in graph.links
        )
        assert len(log) > 5
        for sql, rows in log:
            assert "COUNT(" in sql.upper(), sql
            assert rows is not None and len(rows) <= 1, sql

    def test_a_plugin_that_fails_conformance_is_not_registered(
        self, monkeypatch
    ):
        """Enforces docs/ARCHITECTURE.md:221 (the entry-point half)."""
        monkeypatch.setattr(
            plugins.metadata, "entry_points", lambda group: [Entry()]
        )
        catalog = registry.Catalog()
        assert catalog.load() == ["doc_broken_plugin"]
        assert "doc_broken_plugin" not in catalog.adapters
        assert "doc_broken_plugin" in catalog.failures

    @staticmethod
    def score(truth, predicted):
        """A module-level metric function."""
        return float(
            numpy.mean(numpy.asarray(truth) == numpy.asarray(predicted))
        )

    def test_readers_keep_their_snapshot_while_registrations_change(self):
        """Enforces docs/ARCHITECTURE.md:241."""
        custom.Registration(
            name="doc_snapshot", classifier=naive_bayes.GaussianNB
        ).register()
        try:
            before = registry.Catalog.stock()
            plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, "doc_snapshot")
            assert "doc_snapshot" in before.adapters
            assert "doc_snapshot" not in registry.Catalog.stock().adapters
        finally:
            plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, "doc_snapshot")
        catalog = metrics.Repertoire()
        table = catalog.metrics
        names = catalog.reported
        held = dict(table)
        catalog.register(
            scmle.contracts.metrics.Formula(
                name="doc_metric",
                scoring="",
                maximize=True,
                tasks=frozenset(tasks.STANDARD_TASKS),
                function=self.score,
            )
        )
        catalog.unregister("roc_auc")
        assert table == held and "roc_auc" in table
        assert "doc_metric" not in table
        assert "roc_auc" in names[tasks.Task.BINARY]
        assert "roc_auc" not in catalog.metrics

    def test_the_registry_lock_is_free_while_a_user_estimator_fits(self):
        """Enforces docs/ARCHITECTURE.md:271 (the registry half)."""
        SEEN.clear()
        try:
            custom.Registration(
                name="doc_probing", classifier=Probing
            ).register()
        finally:
            plugins.REGISTRY.withdraw(plugins.Kind.ESTIMATORS, "doc_probing")
        assert SEEN and all(SEEN)

    def test_review_holds_the_state_lock_for_the_whole_retrain(self, tmp_path):
        """Enforces docs/ARCHITECTURE.md:271 (the `Maintainer.review` half).

        The retrain runs inside `locked`; while it runs no other thread can take
        the state file's lock.
        """
        store = scmle.governance.registry.Registry(tmp_path / "r")
        manager = lifecycle.Maintainer(store, "churn", str(tmp_path / "w"))
        seen = []

        def work(fresh, target, retrain, configure):
            seen.append(
                DocArchitecture.lock_is_free(
                    durability.disk.latch(manager.statefile), 0.2
                )
            )
            return "verdict"

        manager.locked = work
        assert manager.review(pandas.DataFrame({"y": [0, 1]}), "y") == "verdict"
        assert seen == [False]
        assert DocArchitecture.lock_is_free(
            durability.disk.latch(manager.statefile)
        )
