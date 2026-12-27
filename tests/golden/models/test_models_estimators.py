"""Characterisation of every built-in model adapter and the catalog.

For each adapter in `registry.Catalog.stock` the record holds its declared
metadata, its objection for every task, a seeded search sample and, when its
library is installed and it can stand alone, what a seed-0 estimator built
for each supported task predicts on the shared toy problem
(`conformance.Toy.draw`). The record is taken with every optional extra hidden,
so an adapter that needs one is recorded by metadata and objection only;
`TestAdapters.test_extra` records it again with its extra installed.
"""

import random

import numpy
import pytest

from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models import registry
from tests.golden import extras

CATALOG = registry.Catalog.stock(user=False)
NAMES = sorted(CATALOG.adapters)
SHOWN = 12
OPTIONAL = [
    name
    for name in NAMES
    if any(extras.Extras.owner(module) for module in CATALOG.get(name).requires)
]
# Adapters whose fit downloads weights behind a license token: what they
# predict depends on the machine's credentials, so only metadata is kept.
LICENSED = frozenset({"tabpfn"})


class TestAdapters:
    """One record per built-in adapter."""

    @staticmethod
    def metadata(adapter):
        """The declared attributes of an adapter."""
        space = adapter.space
        return {
            "class": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
            "name": adapter.name,
            "family": adapter.family,
            "boundary": adapter.boundary,
            "candidate": adapter.candidate,
            "capabilities": adapter.capabilities,
            "requires": adapter.requires,
            "params": adapter.params,
            "param": adapter.param,
            "space": space,
            "sample": None if space is None else space.sample(random.Random(0)),
            "nominals": adapter.nominals([0, 2]),
            "accelerated": adapter.accelerated(),
            "available": adapter.available(),
            "objections": {
                task.value: adapter.objection(task, row_count)
                for task in tasks.Task
                for row_count in (None,)
            },
            "large": {
                task.value: adapter.objection(task, 10**9)
                for task in sorted(adapter.capabilities.tasks, key=str)
            },
        }

    @staticmethod
    def exercise(adapter, task):
        """What a seed-0 estimator for `task` predicts on the toy problem."""
        features, target = conformance.Toy.draw(task)
        estimator = adapter.build(task, 0, adapter.params)
        estimator.fit(features, target)
        found = {
            "class": type(estimator).__name__,
            "predict": numpy.asarray(estimator.predict(features))[:SHOWN],
            "mean": float(
                numpy.asarray(estimator.predict(features), dtype=float).mean()
            ),
        }
        if task.classification and adapter.capabilities.probabilities:
            found["proba"] = numpy.asarray(estimator.predict_proba(features))[
                :4
            ]
        if hasattr(estimator, "predict_survival"):
            found["survival"] = estimator.predict_survival(
                features.iloc[:3], numpy.array([0.5, 1.0, 2.0])
            )
        return found

    def record(self, adapter, golden):
        """The metadata and, when it can run here, the fits of `adapter`."""
        found = self.metadata(adapter)
        if (
            adapter.available()
            and adapter.capabilities.standalone
            and adapter.name not in LICENSED
        ):
            found["fits"] = {
                task.value: golden.attempt(self.exercise, adapter, task)
                for task in sorted(adapter.capabilities.tasks, key=str)
            }
        return found

    @pytest.mark.parametrize("name", NAMES)
    def test_adapter(self, name, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        found = self.record(CATALOG.get(name), golden)
        golden.check(f"estimators.{name}", found)

    @pytest.mark.parametrize("name", OPTIONAL)
    def test_extra(self, name, golden, monkeypatch):
        adapter = CATALOG.get(name)
        owners = {extras.Extras.owner(module) for module in adapter.requires}
        owners.discard(None)
        extras.Extras.need(*sorted(owners))
        extras.Extras.hide(monkeypatch, keep=owners)
        found = self.record(adapter, golden)
        golden.check(f"estimators.{name}.extra", found)


class TestCatalog:
    """The catalog that names, filters and loads adapters."""

    def test_candidates(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        found = {}
        for task in tasks.Task:
            compatible, rejected = CATALOG.candidates(task, rows=1000)
            found[task.value] = {
                "compatible": [adapter.name for adapter in compatible],
                "rejected": rejected,
            }
        found["experimental"] = golden.attempt(
            CATALOG.candidates, tasks.Task.BINARY, None, ("torch_jepa",)
        )
        found["unknown"] = golden.attempt(
            CATALOG.candidates, tasks.Task.BINARY, None, ("nonexistent",)
        )
        golden.check("estimators.catalog.candidates", found)

    def test_catalog(self, golden):
        catalog = registry.Catalog()
        ridge = CATALOG.get("ridge")
        catalog.register(ridge)
        twice = golden.attempt(catalog.register, ridge)
        catalog.register(ridge, overwrite=True)
        got = catalog.get("ridge").name
        missing = golden.attempt(catalog.get, "absent")
        catalog.unregister("ridge")
        catalog.unregister("absent")
        failures = registry.Catalog().load()
        golden.check(
            "estimators.catalog.basics",
            {
                "names": NAMES,
                "inventory": registry.Catalog.inventory(),
                "twice": twice,
                "got": got,
                "missing": missing,
                "empty": sorted(catalog.adapters),
                "load": failures,
                "stacking": {
                    "enlist": CATALOG.get("stacking").enlist(
                        {"members": ["ridge", "lasso"]}
                    )
                    if hasattr(CATALOG.get("stacking"), "enlist")
                    else None,
                },
            },
        )
