"""Characterisation of the public contract classes of `scmle.contracts`.

The stored records in `tests/fixtures/records` are loaded, written back
and digested; the registries, search spaces, metrics, errors and
performance budgets are driven through their public methods on fixed
inputs. Whatever comes out (or the error raised) is recorded.
"""

import inspect
import json
import pathlib
import random

import numpy
import pandas
from sklearn import linear_model

from scmle.contracts import artifacts
from scmle.contracts import budgets
from scmle.contracts import capabilities
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import evaluation
from scmle.contracts import events
from scmle.contracts import evidence
from scmle.contracts import experiments
from scmle.contracts import explanations
from scmle.contracts import lineage
from scmle.contracts import metrics
from scmle.contracts import modalities
from scmle.contracts import performance
from scmle.contracts import qualification
from scmle.contracts import reliability
from scmle.contracts import search
from scmle.contracts import tasks

FIXTURES = pathlib.Path(__file__).parents[2] / "fixtures" / "records"
KEY = "fixture-signing-key"
STANDALONE = {
    "interface": artifacts.Interface,
    "dataset_manifest": data.Manifest,
    "passport": data.Passport,
    "experiment_plan": experiments.Plan,
    "performance_run": performance.Run,
    "qualification_check": qualification.Check,
    "qualification_claim": qualification.Claim,
    "qualification_certificate": qualification.Certificate,
    "evidence_index": evidence.Index,
    "lineage_graph": lineage.Graph,
    "reliability_registry": reliability.Registry,
}
VALIDATED = {
    "evaluation_policy": evaluation.Criteria,
    "explanation_evidence": explanations.Evidence,
}


class Records:
    """Reads stored record fixtures and their read-only outputs."""

    @staticmethod
    def stored(path):
        """A parsed record fixture below `tests/fixtures/records`."""
        return json.loads((FIXTURES / path).read_text(encoding="utf-8"))

    @staticmethod
    def surface(record):
        """The outputs of the optional read-only methods a record offers."""
        found = {}
        for name in ("anchor", "canonize", "digest", "summary", "ordered"):
            method = getattr(record, name, None)
            if callable(method) and not any(
                parameter.default is inspect.Parameter.empty
                for parameter in inspect.signature(method).parameters.values()
            ):
                found[name] = method()
        return found


class TestFixtures:
    """Stored records load, write back and keep their identities."""

    def test_standalone(self, golden):
        found = {}
        for name, kind in sorted(STANDALONE.items()):
            old = Records.stored(f"contracts/{name}.json")
            record = kind.decode(old)
            current = record.encode()
            found[name] = {
                "current": current,
                "reloaded": kind.decode(current).encode() == current,
                **Records.surface(record),
                "newer": golden.attempt(
                    kind.decode, {**current, "schema_version": 99}
                ),
            }
        # The registry's canonical JSON (its former `to_json`) is checked by
        # TestReliability; this characterisation predates its `canonize` name.
        found["reliability_registry"].pop("canonize")
        found["evidence_index"]["verify"] = [
            evidence.Index.decode(
                Records.stored("contracts/evidence_index.json")
            ).verify(key)
            for key in (KEY, "another-key")
        ]
        found["lineage_graph"]["pinned"] = (
            (FIXTURES / "contracts" / "lineage_graph.digest")
            .read_text("utf-8")
            .strip()
        )
        golden.check("contracts.fixtures.standalone", found)

    def test_validated(self, golden):
        found = {}
        for name, kind in sorted(VALIDATED.items()):
            layout = Records.stored(f"contracts/{name}.json")
            record = kind.model_validate(layout)
            found[name] = {
                "current": record.model_dump(mode="json"),
                "same": record.model_dump(mode="json") == layout,
                **Records.surface(record),
            }
        golden.check("contracts.fixtures.validated", found)

    def test_signing(self, golden):
        index = evidence.Index.decode(
            Records.stored("contracts/evidence_index.json")
        )
        fresh = evidence.Index(index.ordered())
        signature = fresh.sign(KEY)
        tampered = Records.stored("contracts/evidence_index.json")
        tampered["records"][0]["claim"] = "a different claim"
        golden.check(
            "contracts.fixtures.signing",
            {
                "signature": signature,
                "record": fresh.encode(),
                "verify": [fresh.verify(KEY), fresh.verify("other")],
                "tampered": evidence.Index.decode(tampered).verify(KEY),
                "ready": fresh.ready(),
                "pending": fresh.pending(),
                "preimage": fresh.preimage(),
            },
        )


class TestCapabilities:
    """The capability registry and its declarations."""

    @staticmethod
    def coordinate(**overrides):
        """A complete capability request."""
        values = {
            "modality": capabilities.Modality.TABULAR,
            "task": tasks.Task.BINARY,
            "family": "tree",
            "evaluation": capabilities.Evaluation.CALIBRATED,
            "uncertainty": capabilities.Uncertainty.CALIBRATED_PROBABILITY,
            "fairness": capabilities.Fairness.GROUP_REPORT,
            "explainability": capabilities.Explainability.FULL,
            "inference": capabilities.Inference.LIBRARY,
        }
        values.update(overrides)
        return capabilities.Coordinate(**values)

    def capability(self, status, **overrides):
        """A capability record for `coordinate(**overrides)`."""
        return capabilities.Capability(
            key=self.coordinate(**overrides),
            status=status,
            extras=("core",),
            resources=capabilities.Resources(
                cores=2, memory=4.0, disk=1.0, notes=("bounded batches",)
            ),
            modes=("calibration failure",),
            links=("tests/golden/models",),
            limitations=("library inference only",),
        )

    def test_registry(self, golden):
        supported = self.capability(capabilities.Status.SUPPORTED)
        experimental = self.capability(
            capabilities.Status.EXPERIMENTAL, family="linear"
        )
        registry = capabilities.Registry.seed((supported, experimental))
        asks = {
            "supported": self.coordinate(),
            "experimental": self.coordinate(family="linear"),
            "unknown": self.coordinate(family="unknown"),
            "regression": self.coordinate(task=tasks.Task.REGRESSION),
        }
        golden.check(
            "contracts.capabilities.registry",
            {
                "axes": {
                    kind.__name__: [member.value for member in kind]
                    for kind in (
                        capabilities.Modality,
                        capabilities.Evaluation,
                        capabilities.Uncertainty,
                        capabilities.Fairness,
                        capabilities.Explainability,
                        capabilities.Inference,
                        capabilities.Status,
                    )
                },
                "record": registry.encode(),
                "canonize": registry.canonize(),
                "json": json.loads(registry.canonize()),
                "diagnose": {
                    label: golden.attempt(registry.diagnose, key)
                    for label, key in asks.items()
                },
                "diagnose_allowed": golden.attempt(
                    registry.diagnose,
                    asks["experimental"],
                    {capabilities.Status.EXPERIMENTAL},
                ),
                "require": {
                    label: golden.attempt(registry.require, key)
                    for label, key in asks.items()
                },
                "duplicate": golden.attempt(
                    capabilities.Registry, (supported, supported)
                ),
            },
        )


class TestSearch:
    """Seeded sampling of `scmle.contracts.search` spaces."""

    def test_space(self, golden):
        space = search.Space(
            parameters=(
                search.Real(name="rate", low=0.01, high=1.0, log=True),
                search.Real(name="share", low=0.0, high=1.0),
                search.Integer(name="depth", low=1, high=12),
                search.Integer(name="leaves", low=8, high=256, log=True),
                search.Choice(name="kind", choices=("a", "b", None)),
            )
        )
        rng = random.Random(7)
        golden.check(
            "contracts.search.space",
            {
                "names": space.names(),
                "samples": [space.sample(rng) for draw in range(4)],
                "invalid": [
                    golden.attempt(search.Real, name="x", low=2.0, high=1.0),
                    golden.attempt(
                        search.Real, name="x", low=0.0, high=1.0, log=True
                    ),
                    golden.attempt(search.Integer, name="x", low=3, high=1),
                    golden.attempt(search.Choice, name="x", choices=()),
                    golden.attempt(
                        search.Space,
                        parameters=(
                            search.Integer(name="x", low=1, high=2),
                            search.Integer(name="x", low=1, high=2),
                        ),
                    ),
                ],
            },
        )


class TestMetrics:
    """Scoring of `scmle.contracts.metrics` on a fixed model."""

    def test_scores(self, golden):
        rng = numpy.random.default_rng(8)
        features = pandas.DataFrame(
            rng.normal(size=(80, 2)), columns=["a", "b"]
        )
        target = pandas.Series(
            (features.a + rng.normal(size=80) > 0).astype(int)
        )
        fitted = linear_model.LogisticRegression().fit(features, target)
        binary = frozenset({tasks.Task.BINARY})
        found = {}
        for name, metric in (
            (
                "plain",
                metrics.Metric(
                    name="accuracy",
                    scoring="accuracy",
                    maximize=True,
                    tasks=binary,
                ),
            ),
            (
                "loss",
                metrics.Metric(
                    name="log_loss",
                    scoring="neg_log_loss",
                    maximize=False,
                    tasks=binary,
                ),
            ),
            (
                "binary",
                metrics.Binary(
                    name="f1", scoring="f1", maximize=True, tasks=binary
                ),
            ),
            (
                "formula",
                metrics.Formula(
                    name="accuracy",
                    scoring="accuracy",
                    maximize=True,
                    tasks=binary,
                ),
            ),
        ):
            found[name] = {
                "score": golden.attempt(metric.score, fitted, features, target),
                "positive": golden.attempt(
                    metric.score, fitted, features, target, positive=0
                ),
                "weighted": golden.attempt(
                    metric.score,
                    fitted,
                    features,
                    target,
                    sample_weight=numpy.linspace(0.5, 1.5, 80),
                ),
                "weightable": metric.weightable(),
                "naturalise": metric.naturalise(-0.25),
            }
        found["tasks"] = {
            task.value: task.classification for task in tasks.Task
        }
        golden.check("contracts.metrics.scores", found)


class TestErrors:
    """The error hierarchy and failure records of `scmle.contracts.errors`."""

    def test_errors(self, golden):
        kinds = sorted(
            (
                value
                for value in vars(errors).values()
                if isinstance(value, type) and issubclass(value, BaseException)
            ),
            key=lambda kind: kind.__name__,
        )
        found = {
            kind.__name__: {
                "mro": [base.__name__ for base in kind.__mro__],
                "category": getattr(kind, "category", None),
            }
            for kind in kinds
        }
        error = errors.ConfigError("broken", {"field": "x"})
        try:
            try:
                raise errors.InputError("inner")
            except errors.InputError as inner:
                raise errors.DataError("outer") from inner
        except errors.DataError as outer:
            failure = errors.Failure.of(outer)
        golden.check(
            "contracts.errors.hierarchy",
            {
                "kinds": found,
                "error": [str(error), getattr(error, "details", None)],
                "failure": {
                    "kind": failure.kind,
                    "message": failure.message,
                    "causes": failure.causes,
                    "dump": {
                        k: v
                        for k, v in failure.encode().items()
                        if k != "trace"
                    },
                    "text": failure.text() if callable(failure.text) else None,
                },
            },
        )


class TestPerformance:
    """Baselines and budgets of `scmle.contracts.performance`."""

    @staticmethod
    def run(identifier, elapsed, memory):
        """A run with one fit and one predict observation."""
        return performance.Run(
            identifier=identifier,
            observations=tuple(
                performance.Observation(
                    operation=operation,
                    elapsed=seconds,
                    memory=memory,
                    samples=100,
                    machine="m",
                    observed="2026-10-20T12:00:00+00:00",
                    software="s",
                )
                for operation, seconds in zip(
                    (
                        performance.Operation.FIT,
                        performance.Operation.INFERENCE,
                    ),
                    elapsed,
                    strict=True,
                )
            ),
        )

    def test_evaluate(self, golden):
        baseline = performance.Baseline(
            runs=(
                self.run("a", (1.0, 0.1), 10.0),
                self.run("b", (1.2, 0.1), 12.0),
            )
        )
        budget = budgets.Budget(
            seconds={
                performance.Operation.FIT: 1.5,
                performance.Operation.INFERENCE: 0.05,
            },
            memory=11.0,
        )
        current = self.run("c", (1.6, 0.1), 15.0)
        golden.check(
            "contracts.performance.evaluate",
            {
                "baseline": baseline.encode(),
                "same": baseline.evaluate(self.run("d", (1.1, 0.1), 11.0)),
                "slower": baseline.evaluate(current),
                "missing": golden.attempt(
                    baseline.evaluate,
                    performance.Run(
                        identifier="e",
                        observations=current.observations[:1],
                    ),
                ),
                "budget": budget.encode(),
                "verdict": budget.evaluate(current.observations),
                "observation": current.observation(performance.Operation.FIT),
            },
        )


class TestReliability:
    """The prerelease reliability registry."""

    def test_registry(self, golden):
        registry = reliability.Registry.prerelease()
        golden.check(
            "contracts.reliability.registry",
            {
                "record": registry.encode(),
                "parsed": reliability.Registry.parse(
                    registry.canonize()
                ).encode()
                == registry.encode(),
                "insist": golden.attempt(registry.insist),
                "members": {
                    kind.__name__: [member.value for member in kind]
                    for kind in (
                        reliability.Contingency,
                        reliability.Expectation,
                        reliability.Outcome,
                        reliability.Recoverability,
                        reliability.Verification,
                    )
                },
            },
        )


class TestLineage:
    """Graph operations of `scmle.contracts.lineage`."""

    def test_graph(self, golden):
        graph = lineage.Graph.decode(
            Records.stored("contracts/lineage_graph.json")
        )
        order = graph.order()
        golden.check(
            "contracts.lineage.graph",
            {
                "order": order,
                "linearise": graph.linearise(),
                "outgoing": graph.outgoing(),
                "reachable": [
                    graph.reachable(order[0], order[-1]),
                    graph.reachable(order[-1], order[0]),
                ],
                "validate": golden.attempt(graph.validate),
                "kinds": [kind.value for kind in lineage.Kind],
                "dangling": golden.attempt(
                    graph.connect,
                    lineage.Edge(
                        source="absent", target=order[0], relationship="uses"
                    ),
                ),
            },
        )


class TestEvents:
    """Event records and the run log of `scmle.contracts.events`."""

    def test_log(self, golden, tmp_path):
        event = events.Event(
            run_id="run-1",
            kind="started",
            reason="why",
            config_hash="abc",
            artifacts=("a.json",),
            data={"rows": 3},
            timestamp="2026-10-20T12:00:00+00:00",
        )
        log = events.Log(tmp_path / "events.jsonl")
        log.emit(event)
        log.emit(events.Event(run_id="run-1", kind="finished"))
        memory = events.Log()
        memory.emit(event)
        lines = (tmp_path / "events.jsonl").read_text("utf-8").splitlines()
        second = json.loads(lines[1])
        second["timestamp"] = "<time>"
        golden.check(
            "contracts.events.log",
            {
                "json": json.loads(event.encode()),
                "lines": [json.loads(lines[0]), second],
                "kinds": list(log.kinds()),
                "memory": list(memory.kinds()),
            },
        )


class TestModalities:
    """The modality registry of `scmle.contracts.modalities`."""

    def test_registry(self, golden):
        registry = modalities.Registry()
        golden.check(
            "contracts.modalities.registry",
            {
                "empty": registry.encode(),
                "json": json.loads(registry.canonize()),
                "find": registry.find(modalities.Modality.TABULAR),
                "require": golden.attempt(
                    registry.require, modalities.Modality.TABULAR
                ),
                "phases": [phase.value for phase in modalities.Phase],
                "statuses": [status.value for status in modalities.Status],
            },
        )


class TestEvaluation:
    """The evaluation policy registry."""

    def test_registry(self, golden):
        policy = evaluation.Criteria.model_validate(
            Records.stored("contracts/evaluation_policy.json")
        )
        registry = evaluation.Registry((policy,))
        golden.check(
            "contracts.evaluation.registry",
            {
                "record": registry.encode(),
                "canonize": registry.canonize(),
                "tabulate": registry.tabulate(),
                "require": registry.require(policy.task),
                "missing": golden.attempt(
                    registry.require, tasks.Task.SURVIVAL
                ),
                "duplicate": golden.attempt(registry.register, policy),
            },
        )
