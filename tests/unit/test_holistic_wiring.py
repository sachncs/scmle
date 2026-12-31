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
from scmle.runtime import budget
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
    def board(
        config: tasks.Config, left: float = 100.0, held: float = 60.0
    ) -> object:
        def get(kind: object) -> object:
            raise errors.OrderError("no product before the split")

        governor = types.SimpleNamespace(
            left=lambda name: left,
            reserve=types.SimpleNamespace(parts={budget.HOLISTIC: held}),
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

    def test_the_allowance_is_the_reserved_part_capped_by_the_time_left(
        self,
    ):
        config = self.config()
        hold = cost.TAIL_SECONDS
        assert (
            summary.Audit.allowance(self.board(config, 1000.0, held=50.0))
            == 50.0
        )
        assert summary.Audit.allowance(
            self.board(config, 20.0 + hold, held=50.0)
        ) == pytest.approx(20.0)

    def test_a_short_remainder_is_shared_with_the_reports_before(self):
        # 12 s held for the suite and 6 s for the reports still to run, but
        # only 9 s left: the suite gets 12 / 18 of them, the reports the
        # rest; once the reports have run the suite may take all that is
        # left, up to its part.
        config = self.config()
        hold = cost.TAIL_SECONDS
        board = self.board(config, 9.0 + hold, held=12.0)
        assert summary.Audit.allowance(board, before=6.0) == pytest.approx(6.0)
        assert summary.Audit.allowance(board) == pytest.approx(9.0)
        roomy = self.board(config, 100.0, held=12.0)
        assert summary.Audit.allowance(roomy, before=6.0) == 12.0

    def test_a_reserve_without_a_holistic_part_allows_nothing(self):
        board = self.board(self.config(), 1000.0)
        board.services.governor.reserve.parts = {}
        assert summary.Audit.allowance(board) == 0.0

    def test_the_reserve_holds_the_share_before_the_first_trial(self):
        # The holistic share is a part of the reserve, so the trial window
        # closes that much earlier and the report diagnostics never spend
        # it; it is elastic, so the floor (admission) holds none of it. It
        # is a share of the spare (the budget less preparation, the first
        # honest trial and the other parts), so the search keeps the rest.
        share = tasks.Assurance().budget
        plain = budget.Shape(rows=2000, columns=10, classes=2)
        assured = budget.Shape(rows=2000, columns=10, classes=2, assured=share)
        others = plain.reservation(60.0)
        assert assured.reservation(60.0) == others
        assert assured.floor(60.0) == plain.floor(60.0)
        room = 60.0 - 1.0 - plain.cheapest()
        held = assured.shrink(60.0, room)
        spare = room - sum(others.values())
        assert held[budget.HOLISTIC] == pytest.approx(share * spare)
        assert budget.HOLISTIC not in plain.shrink(60.0, room)
        reserve = budget.Reserve(60.0)
        reserve.provision(2000, 10, 2, lambda *shape: 1.0, assured=share)
        assert reserve.parts[budget.HOLISTIC] == pytest.approx(share * spare)
        tight = budget.Reserve(60.0)
        tight.provision(2000, 10, 2, lambda *shape: 45.0, assured=share)
        assert 0.0 <= tight.parts[budget.HOLISTIC] < share * spare

    def test_a_short_budget_keeps_its_trial_window(self):
        # A 15 s run on a small table: the search keeps its first honest
        # trial and (1 - share) of the spare; the suite gets the share, and
        # none at all when only the first trial fits (it then records its
        # probes skipped for budget, never omitted).
        share = tasks.Assurance().budget
        shape = budget.Shape(rows=120, columns=3, classes=2, assured=share)
        room = 15.0 - 2.0 - shape.cheapest()
        held = shape.shrink(15.0, room)
        spare = room - sum(shape.reservation(15.0).values())
        window = 15.0 - 2.0 - sum(held.values())
        assert window == pytest.approx(shape.cheapest() + (1 - share) * spare)
        starved = shape.shrink(15.0, sum(shape.floor(15.0).values()))
        assert starved[budget.HOLISTIC] == 0.0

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
