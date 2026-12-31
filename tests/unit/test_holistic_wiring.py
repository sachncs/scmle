"""Tests for the holistic suite's wiring into the summary stage.

`summary.Audit` runs `holistic.assessment.Assessment` on the run's
evaluation input with the `assurance` section, writes one diagnostics file
per probe plus `assessment.json` and `attribution.json`, and records work
the budget cut. The probe packages are imported first, so emptying
`Probe.registry` afterwards leaves only the probes a test defines.
"""

import dataclasses
import types

import pytest

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation.holistic import assessment
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import suite
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import summary
from tests import planted


class Journal:
    """Records what the stage writes and forgoes."""

    def __init__(self) -> None:
        self.files: dict[str, object] = {}
        self.forgone: list[tuple[str, str]] = []

    def write(self, name: str, body: object) -> None:
        self.files[name] = body

    def forgo(self, work: str, reason: str) -> None:
        self.forgone.append((work, reason))


class Kit:
    """A board stub, the planted input and demonstration probes."""

    @staticmethod
    def board(config: tasks.Config, left: float = 100.0) -> object:
        def get(kind: object) -> object:
            raise errors.OrderError("no product before the split")

        governor = types.SimpleNamespace(
            left=lambda name: left, reserve=types.SimpleNamespace(parts={})
        )
        return types.SimpleNamespace(
            services=types.SimpleNamespace(spec=config, governor=governor),
            journal=Journal(),
            get=get,
        )

    @staticmethod
    def config(**assurance: object) -> tasks.Config:
        return tasks.Config(
            data=tasks.Dataset(uri="x.csv", target="y"),
            assurance=tasks.Assurance(**assurance),
        )

    @staticmethod
    def define(
        label: str,
        codes: tuple[str, ...],
        outcome: verdict.Status = verdict.Status.PASS,
        detail: dict[str, object] | None = None,
    ) -> type[probe.Probe]:
        class Made(probe.Probe):
            __qualname__ = f"Made{label}"
            name = label
            ids = codes
            axis = verdict.Axis.CORRECTNESS
            cost = verdict.Cost.CHEAP
            citations = ("[1]",)

            def assess(self, inputs):
                if outcome is verdict.Status.TRUNCATED:
                    return self.truncate(done=1, planned=2, detail=detail)
                return self.issue(outcome, statistic=0.1, detail=detail)

        return Made

    @pytest.fixture
    def empty(self, monkeypatch):
        assessment.Lineup.load()
        monkeypatch.setattr(probe.Probe, "registry", {})
        monkeypatch.setattr(
            summary.Audit, "allowance", staticmethod(lambda board: 60.0)
        )


class TestAudit(Kit):
    def test_every_probe_is_written_with_the_assessment(self, empty):
        ranked = [{"feature": f"f{n}", "magnitude": 1.0} for n in range(12)]
        self.define("shapley", ("H0",), detail={"features": ranked})
        self.define("heldout", ("A1",))
        self.define("value", ("A3",), verdict.Status.TRUNCATED)
        board = self.board(self.config())
        permutation = {
            "features": [{"feature": "f0", "importance": 0.2, "std": 0.0}]
        }
        found = summary.Audit.conduct(
            board,
            planted.Planted.binary().inputs(),
            {"permutation_importance": permutation},
        )
        files = board.journal.files
        assert {"diagnostics/shapley.json", "diagnostics/heldout.json"} <= set(
            files
        )
        stored = files["diagnostics/assessment.json"]
        assert assessment.Assessment.decode(stored).verdicts.keys() == (
            found.assessment.verdicts.keys()
        )
        attribution = files["diagnostics/attribution.json"]
        assert len(attribution["shap"]) == suite.TOP
        assert attribution["permutation"][0]["feature"] == "f0"
        assert attribution["reasons"] == {}
        assert [entry[0] for entry in board.journal.forgone] == [
            "probe value (truncated)"
        ]

    def test_the_gate_variables_and_release_facts_reach_the_rulings(
        self, empty
    ):
        self.define("heldout", ("A1",))
        board = self.board(
            self.config(
                gates=tasks.Gates(floor=0.7, alpha=0.01),
                optout={"privacy": " no personal data "},
            )
        )
        found = summary.Audit.conduct(
            board, planted.Planted.binary().inputs(), {}
        ).assessment
        assert found.variables["floor"] == 0.7
        assert found.variables["alpha"] == 0.01
        assert found.variables["served"] is True
        assert found.variables["published"] is summary.PUBLISHED
        assert found.variables["claimed"] is None
        assert found.waivers == {"privacy": "no personal data"}

    def test_an_opt_in_group_spends_its_declared_budget(self, empty):
        self.define("zoo", ("D5",))
        self.define("triggers", ("E7",))
        board = self.board(self.config(extended=tasks.Extended(evasion=5.0)))
        found = summary.Audit.conduct(
            board, planted.Planted.binary().inputs(), {}
        ).assessment
        assert found.verdicts["zoo"].status is verdict.Status.PASS
        assert found.verdicts["triggers"].status is verdict.Status.SKIPPED
        assert "assurance.extended.poisoning" in (
            found.verdicts["triggers"].reason
        )

    def test_a_probe_named_like_a_report_is_refused(self, empty):
        self.define("slice_performance", ("A1",))
        with pytest.raises(errors.ConfigError, match="slice_performance"):
            summary.Audit.conduct(
                self.board(self.config()),
                planted.Planted.binary().inputs(),
                {"slice_performance": {}},
            )

    def test_no_time_left_skips_every_probe_on_record(self, monkeypatch):
        assessment.Lineup.load()
        monkeypatch.setattr(probe.Probe, "registry", {})
        self.define("heldout", ("A1",))
        board = self.board(self.config(), left=0.0)
        assert summary.Audit.allowance(board) == 0.0
        found = summary.Audit.conduct(
            board, planted.Planted.binary().inputs(), {}
        ).assessment
        assert found.verdicts["heldout"].status is verdict.Status.SKIPPED
        assert found.verdicts["heldout"].reason.startswith("budget:")
        assert board.journal.forgone[0][0] == "probe heldout (skipped)"

    def test_the_allowance_is_the_share_capped_by_the_time_left(self):
        config = self.config(budget=0.5)
        config = config.model_copy(
            update={
                "resources": config.resources.model_copy(
                    update={"budget": 100.0}
                )
            }
        )
        hold = cost.TAIL_SECONDS
        assert summary.Audit.allowance(self.board(config, 1000.0)) == 50.0
        assert summary.Audit.allowance(
            self.board(config, 20.0 + hold)
        ) == pytest.approx(20.0)

    def test_regression_serves_no_probabilities(self):
        inputs = dataclasses.replace(
            planted.Planted.binary().inputs(), task=tasks.Task.REGRESSION
        )
        assert summary.Audit.facts(inputs)["served"] is False

    def test_the_summary_leaves_the_duration_out(self):
        assert summary.Audit().summary() == {
            "assessment": None,
            "attribution": None,
        }


class TestAttribution:
    def test_both_rankings_are_cut_to_the_top(self):
        shapley = {
            "status": "pass",
            "detail": {
                "features": [
                    {"feature": f"s{n}", "magnitude": 1.0} for n in range(15)
                ]
            },
        }
        permutation = {
            "truncated": False,
            "features": [
                {"feature": f"p{n}", "importance": 1.0, "std": 0.0}
                for n in range(15)
            ],
        }
        found = suite.Attribution.pair(shapley, permutation)
        assert [e["feature"] for e in found.shap] == [
            f"s{n}" for n in range(suite.TOP)
        ]
        assert len(found.permutation) == suite.TOP
        assert found.reasons == {}
        assert suite.Attribution.decode(found.encode()) == found

    def test_a_missing_or_partial_ranking_says_why(self):
        found = suite.Attribution.pair(
            {"status": "truncated", "reason": "budget: cut", "detail": {}},
            {
                "truncated": True,
                "features_measured": 3,
                "features_total": 9,
                "features": [],
            },
        )
        assert found.reasons["shap"] == "truncated: budget: cut"
        assert "3 of 9" in found.reasons["permutation"]
        empty = suite.Attribution.pair(None, None)
        assert set(empty.reasons) == {"shap", "permutation"}
        failed = suite.Attribution.pair(
            None, {"error": "RuntimeError: [message withheld]"}
        )
        assert failed.reasons["permutation"].startswith("RuntimeError")
