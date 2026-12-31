"""The charter stages return frozen products; the vault closes on every exit.

Each stage of a charter run (exploration, qualification, identification,
impounding) and the planning stage returns a frozen product that
`Product.apply` holds on the run's board by type. The stages run here on
fake services: a real board over services with no run directory, and fakes
for the charter, the custody and the reports.
"""

import dataclasses
import types

import pandas
import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.custody import sealed
import scmle.assurance.custody.pipeline
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import metrics
from scmle.evaluation import selection
import scmle.models.registry
from scmle.pipeline import engine
from scmle.pipeline import products
from scmle.pipeline import recommendations
from scmle.pipeline import services
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import identification
from scmle.pipeline.stages import impounding
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import qualification
from scmle.runtime import limits


class Vault(sealed.Vault):
    """A vault that never spawns a process and counts its closings."""

    made: list["Vault"] = []

    def __init__(self, log, process=True):
        del process
        super().__init__(log, process=False)
        self.closed = 0
        Vault.made.append(self)

    def close(self):
        self.closed += 1
        super().close()


FRAME = pandas.DataFrame({"a": [1, 2, 3, 4], "y": [0, 1, 0, 1]})


class TestCharterProducts:
    """The charter products tests."""

    @staticmethod
    def start(**data):
        """A run's board over fake services: no run directory, a charter path."""
        spec = tasks.Config(
            data=tasks.Dataset(uri="x.csv", target="y", **data),
            charter="charter.json",
        )
        given = services.Services(
            spec=spec,
            registry=scmle.models.registry.Catalog.stock(),
            catalog=metrics.CATALOG,
            policy=selection.Averager(spec.selection),
            governor=limits.Governor(spec.resources, 100.0),
        )
        return engine.Board.start(given)

    @staticmethod
    def manifest():
        return types.SimpleNamespace(
            sha256="m",
            scope="confirmatory",
            sets=types.SimpleNamespace(
                exploration=(1, 2, 3), confirmation=(4,), embargo=()
            ),
        )

    @staticmethod
    def outcome():
        return scmle.assurance.custody.pipeline.Outcome(
            split="restricted",
            view="view",
            manifest=TestCharterProducts.manifest(),
            feasibility="feasible",
        )

    @pytest.fixture
    def custody(self, monkeypatch):
        """Fakes the charter and the carving; returns the vaults made."""
        Vault.made = []
        charter = types.SimpleNamespace(purpose="predictive")
        monkeypatch.setattr(
            impounding.sealing.File,
            "read",
            lambda self: types.SimpleNamespace(charter=charter, signed=True),
        )
        monkeypatch.setattr(sealed, "Vault", Vault)
        monkeypatch.setattr(
            scmle.assurance.custody.pipeline.Sealing,
            "sequester",
            lambda self: TestCharterProducts.outcome(),
        )
        monkeypatch.setattr(
            impounding.Impounding, "chronicle", lambda *given: None
        )
        return Vault.made

    @staticmethod
    def impound(board, split):
        """Sequesters as the profiling stage does: applies the custody."""
        made = profiling.Profiling().sequester(
            board, tasks.Task.BINARY, FRAME, split
        )
        made.apply(board)
        return made.outcome.split

    def test_sequester_returns_the_custody_and_leaves_the_context(
        self, custody
    ):
        board = self.start()
        made = profiling.Profiling().sequester(
            board, tasks.Task.BINARY, FRAME, "split"
        )
        assert isinstance(made, exploration.Custody)
        assert made.vault is custody[0]
        assert made.column is None
        assert board.find(exploration.Custody) is None
        with pytest.raises(dataclasses.FrozenInstanceError):
            made.column = "g"  # type: ignore[misc]

    def test_applied_custody_leaves_its_vault_to_the_context_close(
        self, custody
    ):
        board = self.start()
        split = self.impound(board, "split")
        assert split == "restricted"
        assert board.get(exploration.Custody).vault is custody[0]
        assert board.get(exploration.Custody).outcome.manifest.sha256 == "m"
        assert custody[0].closed == 0
        board.close()
        assert custody[0].closed == 1

    @pytest.mark.parametrize(
        "failure", [errors.InputError("broken"), KeyboardInterrupt()]
    )
    def test_the_vault_closes_when_the_carving_fails(
        self, custody, monkeypatch, failure
    ):
        def sequester(self):
            self.vault.seal(
                "C",
                FRAME[["a"]],
                FRAME["y"],
                (0, 1, 2, 3),
            )
            raise failure

        monkeypatch.setattr(
            scmle.assurance.custody.pipeline.Sealing, "sequester", sequester
        )
        board = self.start()
        with pytest.raises(type(failure)):
            self.impound(board, "split")
        assert [vault.closed for vault in custody] == [1]
        assert board.find(exploration.Custody) is None

    def test_the_vault_closes_when_its_records_fail(self, custody, monkeypatch):
        def chronicle(*given):
            raise OSError("disk full")

        monkeypatch.setattr(impounding.Impounding, "chronicle", chronicle)
        board = self.start()
        with pytest.raises(OSError, match="disk full"):
            self.impound(board, "split")
        assert [vault.closed for vault in custody] == [1]
        board.close()
        assert [vault.closed for vault in custody] == [1]

    def test_no_vault_is_made_when_the_charter_is_refused(
        self, custody, monkeypatch
    ):
        charter = types.SimpleNamespace(purpose=contracts.NEW_ENTITY)
        monkeypatch.setattr(
            impounding.sealing.File,
            "read",
            lambda self: types.SimpleNamespace(charter=charter, signed=True),
        )
        with pytest.raises(errors.ConfigError, match=r"data\.group\b"):
            self.impound(self.start(), "split")
        assert custody == []

    def test_a_later_failure_leaves_the_vault_to_the_context_close(
        self, custody
    ):
        board = self.start()
        self.impound(board, "x")
        try:
            with pytest.raises(errors.BlockedError):
                raise errors.BlockedError("a later stage stops the run")
        finally:
            board.close()
        assert [vault.closed for vault in custody] == [1]

    def test_a_known_entity_charter_names_the_cluster_column(
        self, custody, monkeypatch
    ):
        charter = types.SimpleNamespace(purpose=contracts.KNOWN_ENTITY_FUTURE)
        monkeypatch.setattr(
            impounding.sealing.File,
            "read",
            lambda self: types.SimpleNamespace(charter=charter, signed=True),
        )
        board = self.start(group="g", time="t")
        split = types.SimpleNamespace(
            manifest=types.SimpleNamespace(strategy="temporal")
        )
        made = profiling.Profiling().sequester(
            board, tasks.Task.BINARY, FRAME, split
        )
        assert made.column == "g"
        assert board.find(exploration.Custody) is None
        made.apply(board)
        assert board.get(exploration.Custody).column == "g"
        board.close()

    def test_the_custody_digest_depends_on_the_manifest_only(self):
        first = exploration.Custody(
            outcome=self.outcome(), vault=Vault(None), column=None
        )
        second = exploration.Custody(
            outcome=self.outcome(), vault=Vault(None), column=None
        )
        other = exploration.Custody(
            outcome=self.outcome(), vault=Vault(None), column="g"
        )
        path = None
        assert first.save(path) == second.save(path)
        assert first.save(path) != other.save(path)
        assert first.summary()["confirmation"] == 1

    @staticmethod
    def escrow(coverage):
        return exploration.Escrow(
            explored="explored",
            task=tasks.Task.BINARY,
            charter=types.SimpleNamespace(digest="h"),
            view="view",
            structure=(),
            graph=None,
            found="found",
            stage="stage",
            signed=True,
            baseline=None,
            causal=None,
            sealed=coverage,
        )

    def test_claims_hold_the_pending_ledger_and_digest_their_charter(self):
        held = types.SimpleNamespace(made={})
        pending = self.escrow(coverage=True)
        exploration.Claims(pending=pending).apply(held)
        assert held.made[exploration.Claims].pending is pending
        exploration.Claims().apply(held)
        assert held.made[exploration.Claims].pending is None
        assert exploration.Claims(pending=pending).summary() == {
            "pending": True,
            "charter": "h",
            "coverage": True,
        }
        assert exploration.Claims().summary() == {"pending": False}

    def test_without_custody_the_ledger_leaves_nothing_pending(self):
        board = self.start()
        made = profiling.Profiling().ledger(board, tasks.Task.BINARY)
        assert made == exploration.Claims()
        made.apply(board)
        assert board.get(exploration.Claims).pending is None

    def test_a_task_outside_the_ledger_is_skipped_with_nothing_pending(self):
        board = self.start()
        exploration.Custody(outcome=self.outcome(), vault=Vault(None)).apply(
            board
        )
        made = profiling.Profiling().ledger(board, tasks.Task.SURVIVAL)
        assert made.pending is None
        board.close()

    def test_defer_keeps_the_ledger_off_the_context(self):
        board = self.start()
        stage = profiling.Profiling()
        assert stage.defer(board, self.escrow(coverage=True))
        assert not stage.defer(board, self.escrow(coverage=False))
        assert board.find(exploration.Claims) is None

    @staticmethod
    def found():
        return types.SimpleNamespace(
            fragile=["b"],
            gate=types.SimpleNamespace(value="certified"),
            forward=types.SimpleNamespace(status="pass"),
        )

    def test_assess_robustness_returns_the_verdicts(self, monkeypatch):
        report = qualification.scmle.assurance.robustness.report
        monkeypatch.setattr(
            report.Stability,
            "encode",
            lambda self: {"status": "stable", "counts": {}},
        )
        monkeypatch.setattr(
            report.Shift,
            "encode",
            lambda self: {"status": "unverifiable", "reason": "no reference"},
        )
        monkeypatch.setattr(report.Stability, "check", lambda document: None)
        monkeypatch.setattr(report.Shift, "check", lambda document: None)
        monkeypatch.setattr(
            qualification.html_report.Page, "render", lambda self: "<html>"
        )
        stage = types.SimpleNamespace(
            found=self.found(), note="kept", requested=True
        )
        board = self.start()
        made = profiling.Profiling().assess(board, stage)
        assert made == qualification.Robustness(
            stability="stable",
            shift="unverifiable",
            gate="certified",
            forward="pass",
            fragile=("b",),
        )
        made.apply(board)
        assert board.get(qualification.Robustness) is made
        assert isinstance(made, products.Derived)

    def test_identify_returns_the_claim_estimated_on_the_opening(self):
        block = types.SimpleNamespace()
        charter = types.SimpleNamespace(
            estimand=types.SimpleNamespace(causal=block)
        )
        run = types.SimpleNamespace(
            confirmation=types.SimpleNamespace(
                documents={
                    identification.claim.FILE: {
                        "status": "supported",
                        "tier": "B",
                    }
                }
            )
        )
        board = self.start()
        made = profiling.Profiling().identify(
            board, charter, "view", run, None, "found"
        )
        assert made == identification.Estimand(
            status="supported", tier="B", estimated=True
        )
        made.apply(board)
        assert board.get(identification.Estimand) is made

    def test_a_predictive_charter_identifies_nothing(self):
        charter = types.SimpleNamespace(
            estimand=types.SimpleNamespace(causal=None)
        )
        made = profiling.Profiling().identify(
            self.start(), charter, "view", "run", None, "found"
        )
        assert made is None

    def test_planning_returns_the_blueprint_without_applying_it(
        self, monkeypatch
    ):
        plan = types.SimpleNamespace(encode=dict, decisions=(), candidates=())
        advice = (types.SimpleNamespace(encode=dict),)
        monkeypatch.setattr(
            planning.Planning, "observe", lambda self, board: None
        )
        monkeypatch.setattr(
            planning.Planning, "devise", lambda self, board: plan
        )
        monkeypatch.setattr(
            recommendations.Advisor, "recommend", lambda *args: advice
        )
        board = self.start()
        board.made[profiling.Partition] = profiling.Partition(
            task=tasks.Task.BINARY,
            metric=None,
            profile=None,
            curation=None,
            split=None,
            frame=pandas.DataFrame(),
        )
        made = planning.Planning().execute(board)
        assert made.plan is plan
        assert made.recommendations == advice
        assert made.registry == planning.Blueprint.fingerprint(
            board.services.capabilities
        )
        assert board.find(planning.Blueprint) is None
        returned = planning.Planning().execute(board)
        assert returned.plan is plan
        assert board.find(planning.Blueprint) is None
        returned.apply(board)
        assert board.get(planning.Blueprint) is returned
        assert planning.Blueprint.fingerprint(board.services.capabilities) == (
            returned.registry
        )
