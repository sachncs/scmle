"""The frozen products of the packaging stage and of the parts it inherits.

Each part returns what it made (`Uncertainty`, `Diagnostics`, `Verdict`),
and `Packaging` returns one `Package`, whose `apply` holds it on the
run's board by type. The board and its services are fakes.
"""

import dataclasses
import types

import pytest

from scmle.assurance import coverage_confirm
from scmle.contracts import lineage
from scmle.contracts import tasks
from scmle.pipeline.stages import assessment
from scmle.pipeline.stages import bracketing
from scmle.pipeline.stages import diagnosis
from scmle.pipeline.stages import examination
from scmle.pipeline.stages import packaging
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import releasing
from scmle.pipeline.stages import selecting


class Journal:
    """A fake run journal (or run store) that keeps what is written."""

    def __init__(self):
        self.files = {}

    def write(self, name, document):
        self.files[name] = document

    def write_json(self, name, document):
        self.files[name] = document


class TestPackagingProducts:
    """The packaging products tests."""

    @staticmethod
    def blank(held=None, **fields):
        """A fake run's board holding stand-ins for products, by product type."""
        made = dict(held or {})
        return types.SimpleNamespace(
            journal=Journal(), made=made, get=made.__getitem__, **fields
        )

    @staticmethod
    def undeclared():
        """A fake board whose spec declares no success criteria."""
        partition = types.SimpleNamespace(
            task=tasks.Task.BINARY,
            metric=types.SimpleNamespace(name="roc_auc", maximize=True),
        )
        return TestPackagingProducts.blank(
            {profiling.Partition: partition},
            services=types.SimpleNamespace(
                spec=types.SimpleNamespace(
                    problem=types.SimpleNamespace(criteria={})
                )
            ),
        )

    @staticmethod
    def graph():
        made = lineage.Graph()
        made.add(
            lineage.Node(
                identifier="raw-source",
                kind=lineage.Kind.RAW_SOURCE,
                digest="0" * 64,
            )
        )
        return made

    def test_a_verdict_is_returned_without_touching_the_evaluation(self):
        store = Journal()
        evaluation = {"test_metrics": {"roc_auc": 0.99}}
        verdict = packaging.Packaging().judge(
            self.undeclared(), store, evaluation
        )
        assert evaluation == {"test_metrics": {"roc_auc": 0.99}}
        assert verdict.policy is None
        assert verdict.outcome["status"] == "policy_not_declared"
        assert verdict.evidence == {"records": [], "ready": False}
        assert list(verdict.entries()) == [
            "release_policy",
            "release_evaluation",
            "release_evidence",
        ]
        assert list(store.files) == ["release_evaluation.json"]
        with pytest.raises(dataclasses.FrozenInstanceError):
            verdict.policy = {}  # type: ignore[misc]

    def test_recording_a_verdict_adds_its_entries_in_order(self):
        evaluation = {"test_metrics": {}}
        packaging.Packaging().release(self.undeclared(), Journal(), evaluation)
        assert list(evaluation) == [
            "test_metrics",
            "release_policy",
            "release_evaluation",
            "release_evidence",
        ]

    def test_diagnostics_gathers_the_four_reports_in_record_order(
        self, monkeypatch
    ):
        for method, name in (
            ("chart", "learning_curve"),
            ("revalidate", "nested_validation"),
            ("decompose", "bias_variance"),
        ):
            monkeypatch.setattr(
                diagnosis.Diagnosis,
                method,
                lambda self, context, selected, name=name: {"part": name},
            )
        monkeypatch.setattr(
            diagnosis.Diagnosis,
            "sensitivity",
            lambda self, context, selected: None,
        )
        found = packaging.Packaging().probe(self.blank(), object())
        assert found == diagnosis.Diagnostics(
            curve={"part": "learning_curve"},
            nested={"part": "nested_validation"},
            variance={"part": "bias_variance"},
            sensitivity=None,
        )
        assert found.entries() == {
            "learning_curve": {"part": "learning_curve"},
            "nested_cv": {"part": "nested_validation"},
            "bias_variance": {"part": "bias_variance"},
            "sensitivity": None,
        }

    def test_uncertainty_without_test_rows_measures_nothing(self):
        bundle = types.SimpleNamespace(
            conformal=None, quantile=None, report=None
        )
        exam = types.SimpleNamespace(rows=None)
        found = packaging.Packaging().gauge(
            self.blank({assessment.Exam: exam}), bundle
        )
        assert found == bracketing.Uncertainty(conformal=None, quantile=None)
        assert found.entries() == {}
        found.equip(bundle)
        assert bundle.report is None

    def test_uncertainty_equips_the_bundle_with_its_report(self):
        bundle = types.SimpleNamespace(report=None)
        made = bracketing.Uncertainty(
            conformal=None,
            quantile=None,
            curve=[{"level": 0.9, "coverage": 0.88}],
            report={"methods": {}},
        )
        made.equip(bundle)
        assert bundle.report == {"methods": {}}
        assert made.entries() == {
            "quantile_coverage": [{"level": 0.9, "coverage": 0.88}]
        }

    def test_settling_opens_the_pending_ledger_without_assigning_it(
        self, monkeypatch
    ):
        concluded = []
        monkeypatch.setattr(
            profiling.Profiling,
            "conclude",
            lambda self, context, pending, subject, runner: concluded.append(
                (pending, subject, runner)
            ),
        )
        pending = types.SimpleNamespace(subject="charter")
        board = self.blank(
            {
                selecting.Choice: types.SimpleNamespace(ledger=pending),
                profiling.Partition: types.SimpleNamespace(
                    task=tasks.Task.BINARY
                ),
                examination.Decision: examination.Decision(),
            }
        )
        packaging.Packaging().settle(board, object())
        assert concluded == [(pending, "charter", None)]
        assert list(board.journal.files) == [coverage_confirm.DOCUMENT]

    def test_settling_without_a_pending_ledger_does_nothing(self):
        choice = types.SimpleNamespace(ledger=None)
        board = self.blank({selecting.Choice: choice})
        packaging.Packaging().settle(board, object())
        assert board.journal.files == {}

    def test_a_package_is_held_by_type(self):
        made = packaging.Package(
            bundle=None,
            result=None,
            graph=self.graph(),
            evaluation={"run_id": "r"},
        )
        board = types.SimpleNamespace(made={})
        made.apply(board)
        assert board.made == {packaging.Package: made}
        assert made.summary() == {
            "graph": made.graph.encode(),
            "evaluation": {"run_id": "r"},
        }
        with pytest.raises(dataclasses.FrozenInstanceError):
            made.bundle = None  # type: ignore[misc]

    def test_the_package_digest_covers_the_evaluation_record(self):
        first = packaging.Package(
            bundle=None, result=None, graph=self.graph(), evaluation={"a": 1}
        )
        second = packaging.Package(
            bundle=None, result=None, graph=self.graph(), evaluation={"b": 2}
        )
        assert first.save(None) != second.save(None)  # type: ignore[arg-type]

    def test_each_part_names_its_product(self):
        assert releasing.Verdict.__dataclass_params__.frozen
        assert diagnosis.Diagnostics.__dataclass_params__.frozen
        assert bracketing.Uncertainty.__dataclass_params__.frozen
        assert packaging.Packaging.makes is packaging.Package
