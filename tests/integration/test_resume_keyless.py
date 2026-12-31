"""A keyless resume restores planning and selection; skips digest stably.

With no signing key a kept product resumes only from its JSON form
(`products.Kept.record` and `rebuild`). The blueprint and the choice had
none, so a keyless resume planned and selected again. A run that hits its
time budget records skip reasons quoting the seconds left, so its search
and choice digests followed how loaded the host was.
"""

import dataclasses
import json

import pytest
import support

import scmle.api.project
from scmle.contracts import capabilities
from scmle.contracts import experiments
from scmle.contracts import signing
from scmle.contracts import tasks
from scmle.pipeline import journal
from scmle.pipeline import products
from scmle.pipeline import roster
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import training
from scmle.runtime import limits


class TestResumeKeyless:
    """The resume keyless tests."""

    @pytest.fixture
    def keyless(self, monkeypatch):
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)

    @staticmethod
    def plan():
        return experiments.Plan(
            identifier="plan_1",
            task="binary",
            metric="roc_auc",
            validation="stratified_kfold",
            candidates=("logistic_regression", "mine"),
            budget=300,
        )

    @staticmethod
    def coordinate():
        return capabilities.Coordinate(
            modality=capabilities.Modality.TABULAR,
            task=tasks.Task.BINARY,
            family="custom",
            evaluation=capabilities.Evaluation.STANDARD,
            uncertainty=capabilities.Uncertainty.NONE,
            fairness=capabilities.Fairness.NONE,
            explainability=capabilities.Explainability.NONE,
            inference=capabilities.Inference.LIBRARY,
        )

    @staticmethod
    def blueprint():
        registry = roster.Roster().enrol()
        registry.register(
            roster.Roster.describe(TestResumeKeyless.coordinate())
        )
        return planning.Blueprint.make(
            TestResumeKeyless.plan(),
            (),
            registry,
            (TestResumeKeyless.coordinate(),),
        )

    @staticmethod
    def trial(identifier="t1", status=experiments.Termination.OK, error=""):
        return experiments.Trial(
            identifier,
            "logistic_regression",
            status,
            "roc_auc",
            score=0.8,
            error=error,
        )

    def test_a_blueprint_resumes_keyless_from_its_json(self, keyless, tmp_path):
        path = tmp_path / "03-planning.product"
        made = self.blueprint()
        digest = made.save(path)
        assert path.read_bytes().startswith(products.JSON)
        loaded = planning.Blueprint.load(path, digest)
        assert loaded == made

    def test_a_restored_blueprint_registers_its_extensions(
        self, keyless, tmp_path
    ):
        path = tmp_path / "03-planning.product"
        made = self.blueprint()
        loaded = planning.Blueprint.load(path, made.save(path))
        fresh = roster.Roster().enrol()
        assert fresh.records.get(self.coordinate()) is None
        assert loaded.settle(fresh) is None
        assert fresh.records[self.coordinate()].status is (
            capabilities.Status.EXTENSION_ONLY
        )

    def test_a_restored_blueprint_refuses_another_registry(
        self, keyless, tmp_path
    ):
        path = tmp_path / "03-planning.product"
        loaded = planning.Blueprint.load(path, self.blueprint().save(path))
        other = capabilities.Registry()
        assert "differs" in loaded.settle(other)

    def test_an_edited_blueprint_json_is_not_rebuilt(self, keyless, tmp_path):
        path = tmp_path / "03-planning.product"
        digest = self.blueprint().save(path)
        stored = json.loads(path.read_text())
        stored["record"]["plan"]["budget"] = 9
        path.write_text(json.dumps(stored))
        assert planning.Blueprint.load(path, digest) is None

    @staticmethod
    def choice(skipped=(), refits=None):
        return selecting.Choice(
            selected=TestResumeKeyless.trial(),
            refits=refits or {},
            front=[{"model": "logistic_regression", "chosen": True}],
            ledger=None,
            outcomes=[
                experiments.Decision(
                    technique="logistic_regression/default",
                    action=experiments.Edict.INCLUDE,
                    reason="fastest",
                )
            ],
            skipped=list(skipped),
        )

    def test_a_choice_resumes_keyless_without_its_refits(
        self, keyless, tmp_path
    ):
        path = tmp_path / "05-selectstage.product"
        made = self.choice(refits={"t1": object()})
        digest = made.save(path)
        assert path.read_bytes().startswith(products.JSON)
        loaded = selecting.Choice.load(path, digest)
        assert loaded is not None
        assert loaded.refits == {}
        assert loaded.selected.identifier == "t1"
        assert loaded.front == made.front
        assert loaded.outcomes == made.outcomes

    def test_a_choice_with_a_pending_ledger_has_no_json_form(self):
        pending = dataclasses.replace(self.choice(), ledger=object())
        assert pending.record() is None

    @staticmethod
    def overdue(monkeypatch, now):
        governor = limits.Governor(tasks.Resources(budget=10), started=0.0)
        monkeypatch.setattr(limits.time, "monotonic", lambda: now)
        return governor.overdue(0.2) or "", governor.skip(first=False) or ""

    @pytest.mark.parametrize("product", ["search", "choice"])
    def test_budget_skips_digest_alike_whatever_seconds_remain(
        self, keyless, monkeypatch, tmp_path, product
    ):
        names = []
        for now in (9.95, 9.999):
            late, closed = self.overdue(monkeypatch, now)
            assert late and closed
            written = journal.Journal(None)
            written.forgo("refit on every row", late)
            if product == "search":
                made = training.Search(
                    trials=[
                        self.trial(
                            "t2", experiments.Termination.SKIPPED, closed
                        )
                    ],
                    outcomes=[],
                    counter=2,
                    skipped=written.skipped,
                )
            else:
                made = self.choice(written.skipped)
            names.append(made.save(tmp_path / f"{product}-{now}"))
        assert names[0] == names[1]

    def test_a_skip_for_other_work_still_changes_the_digest(
        self, keyless, tmp_path
    ):
        first = self.choice([{"work": "refit on every row", "reason": "late"}])
        second = self.choice([{"work": "decision threshold", "reason": "late"}])
        assert first.save(tmp_path / "a") != second.save(tmp_path / "b")

    def test_a_keyless_resume_skips_planning_and_selection(
        self, binary_frame, keyless, monkeypatch, tmp_path
    ):
        directory = support.interrupt(
            support.make_project(binary_frame, "y", directory=tmp_path)
        )

        def refuse(self, board):
            pytest.fail(f"{type(self).__name__} ran again on a keyless resume")

        monkeypatch.setattr(planning.Planning, "execute", refuse)
        monkeypatch.setattr(selecting.Selection, "execute", refuse)
        resumed = scmle.api.project.Project.resume(directory, data=binary_frame)
        assert resumed.model
