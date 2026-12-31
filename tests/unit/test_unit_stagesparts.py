"""The helper functions of the pipeline stages, one module at a time.

The stages read a run's board; each test stands one in holding stand-ins for
only the products the helper reads, and a governor whose clock is a fixed
number of seconds.
"""

import dataclasses
import hashlib
import json
import types

import numpy
import pandas
import pytest

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.decision import threshold
from scmle.evaluation import resources
from scmle.pipeline import services
from scmle.pipeline.stages import admission
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import exploration
from scmle.pipeline.stages import labelling
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import reporting
from scmle.pipeline.stages import scoring
from scmle.pipeline.stages import selecting
from scmle.pipeline.stages import summary
from scmle.pipeline.stages import surveying


class Governor:
    """Leaves `seconds` before the finish; the package reserve is `package`."""

    def __init__(self, seconds, package=0.0):
        self.seconds = seconds
        self.reserve = types.SimpleNamespace(parts={"package": package})

    def left(self, phase):
        return self.seconds

    def overdue(self, seconds, keep=0.0):
        left = self.seconds - keep
        if seconds > left:
            return f"needs {seconds:.1f} s of {left:.1f} s"
        return None


class Timed:
    def __init__(self, seconds):
        self.seconds = seconds
        self.calls = []

    def predict(self, frame):
        self.calls.append(len(frame))
        return numpy.zeros(len(frame))


class Fitted:
    classes_ = numpy.array([0, 1])

    def predict_proba(self, frame):
        return numpy.column_stack([1 - frame.a, frame.a])

    def predict(self, frame):
        return numpy.column_stack([frame.a * 2, frame.a * 3])


class ConcludedError(Exception):
    """Stops `conclude` at the confirmation, carrying what it was given."""


@dataclasses.dataclass(frozen=True)
class Profile:
    plan: object

    def encode(self):
        return {"plan": self.plan.numeric}


class TestUnitStagesparts:
    """The unit stagesparts tests."""

    @staticmethod
    def trial(name="m", seconds=10.0, folds=5, strategy="default", score=0.5):
        return experiments.Trial(
            f"t-{name}",
            name,
            experiments.Termination.OK,
            "accuracy",
            score,
            0.0,
            [score] * folds,
            seconds,
            params={"alpha": 1},
            strategy=strategy,
        )

    @staticmethod
    def holding(made, **fields):
        """A board stand-in: products (or stand-ins) by type, and `fields`."""

        def get(kind):
            if kind not in made:
                raise errors.OrderError(f"{kind.__name__} is not made yet")
            return made[kind]

        return types.SimpleNamespace(
            made=made, get=get, find=made.get, **fields
        )

    @staticmethod
    def context(seconds=100.0, folds=5, package=0.0, budget=60):
        recorded = []
        entered = []
        partition = types.SimpleNamespace(
            split=types.SimpleNamespace(
                manifest=types.SimpleNamespace(folds=[([0], [1])] * folds),
                features=pandas.DataFrame(),
            )
        )
        return TestUnitStagesparts.holding(
            {profiling.Partition: partition},
            services=types.SimpleNamespace(
                governor=Governor(seconds, package),
                spec=types.SimpleNamespace(
                    resources=types.SimpleNamespace(budget=budget)
                ),
                clock=services.Clock(),
            ),
            journal=types.SimpleNamespace(
                forgo=lambda work, reason: recorded.append((work, reason)),
                enter=lambda *args: entered.append(args),
            ),
            recorded=recorded,
            entered=entered,
        )

    def test_a_fold_costs_its_share_of_the_trial_with_the_margin(self):
        assert cost.FIT_MARGIN == 1.5
        assert cost.TAIL_SECONDS == 1.0
        assert cost.Schedule.foldcost(
            self.trial(seconds=10.0, folds=5)
        ) == pytest.approx(3.0)
        assert cost.Schedule.foldcost(
            self.trial(seconds=10.0, folds=0)
        ) == pytest.approx(15.0)

    def test_a_refit_scales_a_fold_by_k_over_k_minus_one(self):
        assert cost.Schedule(board=self.context(folds=5)).refitcost(
            self.trial()
        ) == pytest.approx(3.75)
        assert cost.Schedule(board=self.context(folds=2)).refitcost(
            self.trial()
        ) == pytest.approx(6.0)
        assert cost.Schedule(board=self.context(folds=1)).refitcost(
            self.trial()
        ) == pytest.approx(3.0)
        missing = self.context()
        missing.made.clear()
        with pytest.raises(errors.OrderError, match="Partition"):
            cost.Schedule(board=missing).refitcost(self.trial())

    def test_affordable_passes_over_late_trials_on_record(self):
        board = self.context(seconds=10.0)
        slow, quick = self.trial("slow", 100.0), self.trial("quick", 1.0)
        assert cost.Schedule(board=board).affordable([slow, quick]) is quick
        assert board.recorded == [
            ("selecting slow/default", "its refit needs 37.5 s of 10.0 s")
        ]

    def test_affordable_takes_the_cheapest_when_none_fits(self):
        board = self.context(seconds=1.0)
        slower, slow = self.trial("slower", 200.0), self.trial("slow", 100.0)
        assert cost.Schedule(board=board).affordable([slower, slow]) is slow
        assert board.recorded[-1] == (
            "selecting slow/default",
            "no refit fits before the run's end; the cheapest refit is taken",
        )
        assert len(board.recorded) == 3

    def test_late_rejects_a_candidate_whose_refit_cannot_end(self):
        board = self.context(seconds=10.0)
        assert (
            cost.Schedule(board=board).late(self.trial("quick", 1.0)) is False
        )
        assert board.entered == []
        assert (
            cost.Schedule(board=board).late(self.trial("slow", 100.0)) is True
        )
        assert board.entered == [
            (
                "slow/default",
                experiments.Edict.REJECT,
                "refit needs 37.5 s of 10.0 s",
            )
        ]
        assert board.recorded == [
            ("measuring slow/default", "its refit needs 37.5 s of 10.0 s")
        ]

    def test_halt_keeps_the_packaging_tail(self):
        board = self.context(seconds=4.0)
        assert (
            cost.Schedule(board=board).halt(self.trial(seconds=10.0), "curve")
            is None
        )
        reason = cost.Schedule(board=board).halt(
            self.trial(seconds=20.0), "curve"
        )
        assert reason == "needs 6.0 s of 3.0 s"
        assert board.recorded == [("curve", reason)]
        edge = self.context(seconds=4.0)
        assert (
            cost.Schedule(board=edge).halt(
                self.trial(seconds=10.0, folds=5), "x"
            )
            is None
        )

    def test_meter_times_every_row_when_time_allows(self, monkeypatch):
        board = self.context(seconds=1000.0)
        measured = []
        monkeypatch.setattr(
            cost.resources.Usage,
            "measure",
            lambda pipeline, features, rows: measured.append(rows) or "usage",
        )
        rows = pandas.DataFrame({"a": range(3)})
        assert cost.Schedule(board=board).meter(Timed(0), rows) == "usage"
        assert measured == [resources.LATENCY_ROWS]
        assert board.recorded == []

    def test_meter_times_fewer_rows_when_time_is_short(self, monkeypatch):
        board = self.context(seconds=10.0, package=4.0)
        measured = []
        ticks = iter([0.0, 1.0])
        board.services.clock = types.SimpleNamespace(
            monotonic=lambda: next(ticks)
        )
        monkeypatch.setattr(
            cost.resources.Usage,
            "measure",
            lambda pipeline, features, rows: measured.append(rows) or "usage",
        )
        cost.Schedule(board=board).meter(
            Timed(0), pandas.DataFrame({"a": range(3)})
        )
        assert measured == [4]
        assert board.recorded == [
            (
                "serving measurement",
                (
                    f"timed 4 of {resources.LATENCY_ROWS} rows: one prediction "
                    "takes about 1.50 s and 6.0 s remain"
                ),
            )
        ]

    def test_meter_leaves_the_diagnostics_and_holistic_parts(self, monkeypatch):
        # 40 s left, 4 s for packaging, 12 s for the reports and 18 s for the
        # holistic suite: the measurement may spend only the other 6 s.
        board = self.context(seconds=40.0, package=4.0)
        board.services.governor.reserve.parts.update(
            {"diagnostics": 12.0, cost.budget.HOLISTIC: 18.0}
        )
        measured = []
        ticks = iter([0.0, 1.0])
        board.services.clock = types.SimpleNamespace(
            monotonic=lambda: next(ticks)
        )
        monkeypatch.setattr(
            cost.resources.Usage,
            "measure",
            lambda pipeline, features, rows: measured.append(rows) or "usage",
        )
        cost.Schedule(board=board).meter(
            Timed(0), pandas.DataFrame({"a": range(3)})
        )
        assert measured == [4]
        assert "6.0 s remain" in board.recorded[0][1]

    def test_meter_times_at_least_one_row(self, monkeypatch):
        board = self.context(seconds=0.0)
        measured = []
        ticks = iter([0.0, 1.0])
        board.services.clock = types.SimpleNamespace(
            monotonic=lambda: next(ticks)
        )
        monkeypatch.setattr(
            cost.resources.Usage,
            "measure",
            lambda pipeline, features, rows: measured.append(rows),
        )
        cost.Schedule(board=board).meter(Timed(0), pandas.DataFrame({"a": [1]}))
        assert measured == [1]
        assert "0.0 s remain" in board.recorded[0][1]

    def test_dimensions_count_labelled_rows_features_and_classes(self):
        frame = pandas.DataFrame(
            {"a": [1, 2, 3, 4], "b": [1, 1, 1, 1], "y": [0, 1, None, 2], "z": 1}
        )
        spec = types.SimpleNamespace(
            data=types.SimpleNamespace(target="y", targets=["z"])
        )
        schedule = cost.Schedule(
            board=types.SimpleNamespace(
                services=types.SimpleNamespace(spec=spec)
            )
        )
        assert schedule.dimensions(frame, tasks.Task.MULTICLASS) == (3, 2, 3)
        assert schedule.dimensions(frame, tasks.Task.REGRESSION) == (3, 2, 0)

    def test_the_diagnostics_get_a_share_of_the_budget_capped_by_time_left(
        self,
    ):
        assert cost.DIAGNOSTIC_BUDGET_SHARE == 0.25
        assert cost.DIAGNOSTIC_MIN_SECONDS == 30.0
        cases = [
            ({"seconds": 1000.0, "budget": 200}, 50.0),
            ({"seconds": 1000.0, "budget": 60}, 30.0),
            ({"seconds": 40.0, "package": 15.0, "budget": 600}, 25.0),
            ({"seconds": 5.0, "package": 15.0, "budget": 600}, 0.0),
        ]
        for values, allowed in cases:
            assert (
                cost.Schedule(board=self.context(**values)).ration() == allowed
            )

    def test_reference_scores_are_probabilities_or_first_predictions(self):
        frame = pandas.DataFrame({"a": [0.25, 0.75]})
        binary = summary.Summary.anchor(Fitted(), frame, tasks.Task.BINARY)
        assert binary.name == "score"
        assert binary.tolist() == [0.25, 0.75]
        multi = summary.Summary.anchor(Fitted(), frame, tasks.Task.MULTIOUTPUT)
        assert multi.name == "prediction"
        assert multi.tolist() == [0.5, 1.5]
        assert summary.MATRIX == 2

    def test_reference_scores_keep_one_dimensional_predictions(self):
        class Flat:
            def predict(self, frame):
                return numpy.array([1.0, 2.0])

        frame = pandas.DataFrame({"a": [0.0, 1.0]})
        assert summary.Summary.anchor(
            Flat(), frame, tasks.Task.REGRESSION
        ).tolist() == [
            1.0,
            2.0,
        ]

    def test_pin_digests_the_frozen_selection(self):
        chosen = selecting.Choice(
            selected=self.trial("ridge"),
            refits={},
            front=None,
            ledger=None,
            outcomes=[],
            skipped=[],
        )
        frozen = {
            "trial": "t-ridge",
            "model": "ridge",
            "strategy": "default",
            "params": {"alpha": 1},
            "decision": {"threshold": 0.4},
        }
        text = json.dumps(frozen, sort_keys=True, default=str)
        assert chosen.pin({"threshold": 0.4}) == (
            hashlib.sha256(text.encode("utf-8")).hexdigest()
        )
        assert chosen.pin(None) != chosen.pin({"threshold": 0.4})

    def test_coverage_on_confirmation_needs_a_confirmatory_block(self):
        def charter(block):
            return types.SimpleNamespace(uncertainty=block)

        confirmatory = types.SimpleNamespace(confirmatory=True)
        assert (
            exploration.Escrow.confirmatory(
                charter(None), tasks.Task.REGRESSION
            )
            is False
        )
        assert (
            exploration.Escrow.confirmatory(
                charter(types.SimpleNamespace(confirmatory=False)),
                tasks.Task.REGRESSION,
            )
            is False
        )
        assert (
            exploration.Escrow.confirmatory(
                charter(confirmatory), tasks.Task.REGRESSION
            )
            is True
        )

    def test_without_a_charter_there_are_no_slices_or_decision_layer(self):
        board = types.SimpleNamespace(
            services=types.SimpleNamespace(
                spec=types.SimpleNamespace(charter=None)
            )
        )
        assert scoring.Appraisal(board=board).slicers() == ()
        assert scoring.Appraisal(board=board).decisional() is None
        board.services.spec.charter = ""
        assert scoring.Appraisal(board=board).slicers() == ()

    def test_freeze_needs_a_decision_layer(self):
        charter = types.SimpleNamespace(decision=None, costs=object())
        with pytest.raises(errors.ScmleError, match="no decision layer"):
            threshold.Chooser(fitted=None, charter=charter, seed=0).freeze(
                None, None, 0
            )

    def test_no_threshold_is_chosen_outside_binary_tasks(self):
        partition = types.SimpleNamespace(task=tasks.Task.REGRESSION)
        board = self.holding(
            {profiling.Partition: partition},
            services=types.SimpleNamespace(
                spec=types.SimpleNamespace(
                    decision=types.SimpleNamespace(objective="f1"),
                    charter=None,
                )
            ),
        )
        fitted = object()
        assert scoring.Appraisal(board=board).choose(fitted) == (fitted, None)
        partition.task = tasks.Task.BINARY
        board.services.spec.decision.objective = "none"
        assert scoring.Appraisal(board=board).choose(fitted) == (fitted, None)

    def test_the_threshold_search_is_skipped_on_record_when_late(self):
        board = self.context(seconds=1.0, package=0.5)
        board.services.spec = types.SimpleNamespace(
            decision=types.SimpleNamespace(objective="f1"),
            charter=None,
        )
        board.made[profiling.Partition].task = tasks.Task.BINARY
        board.made[selecting.Choice] = types.SimpleNamespace(
            selected=self.trial(seconds=10.0)
        )
        fitted = object()
        assert scoring.Appraisal(board=board).choose(fitted) == (fitted, None)
        # The 0.5 s package part is below the packaging tail (`cost.Schedule.hold`).
        assert board.recorded == [
            ("decision threshold", "needs 15.0 s of 0.0 s")
        ]

    def test_appraise_needs_a_chartered_rule(self):
        board = types.SimpleNamespace(
            services=types.SimpleNamespace(
                spec=types.SimpleNamespace(charter=None)
            )
        )
        assert (
            scoring.Appraisal(board=board).appraise(
                None, None, None, {"f11": {}}
            )
            is None
        )

    @pytest.mark.parametrize(
        ("failure", "reused"), [("thresholdout", True), ("unconfirmed", False)]
    )
    def test_a_charter_run_hands_its_reuse_session_to_the_confirmation(
        self, monkeypatch, failure, reused
    ):
        built = []

        def replication(explored, features, target):
            built.append((explored, features, target))
            return "session"

        def finalise(**given):
            raise ConcludedError(given)

        explored = types.SimpleNamespace(finalise=finalise)
        monkeypatch.setattr(
            exploration.governed.Replication, "session", replication
        )
        view = types.SimpleNamespace(features="X", target="y")
        pending = types.SimpleNamespace(
            charter=types.SimpleNamespace(
                rules=types.SimpleNamespace(
                    failure=failure, confirmation="by", ledger="e-lond"
                )
            ),
            view=view,
            baseline=None,
            causal=None,
            explored=explored,
        )
        custody = types.SimpleNamespace(
            vault=types.SimpleNamespace(sets={"C": "C"})
        )
        board = self.holding(
            {exploration.Custody: custody},
            services=types.SimpleNamespace(
                spec=types.SimpleNamespace(
                    confirmation="by",
                    failure="unconfirmed",
                ),
                store=None,
            ),
        )
        # The stage is abstract; `conclude` reads nothing of its own before the
        # confirmation when no subject is given.
        with pytest.raises(ConcludedError) as caught:
            exploration.Exploration.conclude(
                types.SimpleNamespace(), board, pending
            )
        given = caught.value.args[0]
        assert given["policy"] == failure
        assert given["reuse"] == ("session" if reused else None)
        assert built == ([(explored, "X", "y")] if reused else [])

    def test_governing_prefers_the_charter_and_refuses_a_contradiction(self):
        def choose(requested, chartered):
            return exploration.Choice(
                name="rule",
                requested=requested,
                chartered=chartered,
                default="holm",
            ).resolve()

        assert choose("holm", None) == "holm"
        assert choose("holm", "bh") == "bh"
        assert choose("bh", "bh") == "bh"
        with pytest.raises(errors.ConfigError) as caught:
            choose("bonferroni", "bh")
        assert str(caught.value) == (
            "the run specification sets rule='bonferroni' but the charter fixes "
            "'bh'; change the specification or re-sign the charter"
        )

    @staticmethod
    def plan():
        return data.Blueprint(
            numeric=("a", "b"),
            categorical=("c", "d"),
            text=("t",),
            monotonic={"a": 1, "b": -1},
            cardinal=("d",),
            dropped={"old": "constant"},
        )

    def test_prune_removes_quarantined_fields_and_records_why(self):
        pruned = admission.Quarantine.prune(
            self.plan(), {"a": "leaks", "d": "proxy", "zz": "x"}
        )
        assert pruned.numeric == ("b",)
        assert pruned.categorical == ("c",)
        assert pruned.text == ("t",)
        assert pruned.monotonic == {"b": -1}
        assert pruned.cardinal == ()
        assert pruned.dropped == {
            "old": "constant",
            "a": "quarantined by admissibility: leaks",
            "d": "quarantined by admissibility: proxy",
        }
        assert admission.Quarantine.prune(self.plan(), {}) == self.plan()

    def test_register_writes_only_what_the_qualification_holds(self):
        written = {}
        board = types.SimpleNamespace(
            journal=types.SimpleNamespace(
                write=lambda path, body: written.update({path: body})
            )
        )
        table = types.SimpleNamespace(encode=lambda: {"t": 1})
        store = types.SimpleNamespace(encode=lambda: {"s": 1})
        found = types.SimpleNamespace(table=table, store=store)
        assert admission.Quarantine.register(board, found) == [
            "admissibility_table.json",
            "detector_certificates.json",
        ]
        assert written == {
            "admissibility_table.json": {"t": 1},
            "detector_certificates.json": {"s": 1},
        }
        empty = types.SimpleNamespace(table=None, store=None)
        assert admission.Quarantine.register(board, empty) == []

    def test_select_adds_the_rows_set_aside_as_unseen(self, monkeypatch):
        seen_calls = []
        monkeypatch.setattr(
            admission.scmle.assurance.framing.baseline.Selectivity,
            "screen",
            lambda seen, decisions: seen_calls.append(
                (seen.tolist(), decisions.tolist())
            ),
        )
        view = types.SimpleNamespace(features=pandas.DataFrame({"b": [1, 0]}))
        resolution = types.SimpleNamespace(
            unlabeled=pandas.DataFrame({"b": [1.0]})
        )
        board = self.holding({labelling.Resolution: resolution})
        admission.Admission.select(board, view, "b")
        assert seen_calls[-1] == ([True, True, False], [1.0, 0.0, 1.0])
        resolution.unlabeled = pandas.DataFrame({"other": [1.0]})
        admission.Admission.select(board, view, "b")
        assert seen_calls[-1] == ([True, True], [1.0, 0.0])
        resolution.unlabeled = None
        admission.Admission.select(board, view, "b")
        assert seen_calls[-1] == ([True, True], [1.0, 0.0])

    def test_attested_loads_nothing_unless_named(self):
        assert (
            admission.Quarantine.attested(
                types.SimpleNamespace(attestations=None)
            )
            == ()
        )

    def test_attested_explains_an_invalid_file(self, tmp_path):
        (tmp_path / "a.json").write_text("{", encoding="utf-8")
        spec = types.SimpleNamespace(attestations=str(tmp_path / "a.json"))
        with pytest.raises(
            errors.ConfigError, match="invalid leakage attestations"
        ):
            admission.Quarantine.attested(spec)

    def test_amend_replaces_the_profile_without_a_curation(self):
        written = {}
        board = self.holding(
            {
                surveying.Portrait: surveying.Portrait(
                    profile=Profile(None), curation=None
                )
            },
            journal=types.SimpleNamespace(
                write=lambda path, body: written.update({path: body})
            ),
        )
        assert admission.Quarantine.amend(board, self.plan()) == []
        assert board.get(surveying.Portrait) == surveying.Portrait(
            profile=Profile(self.plan()), curation=None
        )
        assert written == {"dataset_profile.json": {"plan": ("a", "b")}}
        board.made.clear()
        with pytest.raises(errors.OrderError, match="Portrait"):
            admission.Quarantine.amend(board, self.plan())

    @staticmethod
    def usage(latency, size):
        return types.SimpleNamespace(latency=latency, size=size)

    @staticmethod
    def candidate(name, score, latency, size, broken=()):
        return selecting.Candidate(
            trial=TestUnitStagesparts.trial(name, score=score),
            candidate=object(),
            usage=TestUnitStagesparts.usage(latency, size),
            broken=list(broken),
        )

    def test_the_frontier_marks_dominated_candidates_and_the_choice(self):
        best = self.candidate("best", 0.9, 10.0, 5.0)
        worse = self.candidate("worse", 0.8, 20.0, 6.0, ["latency"])
        tied = self.candidate("tied", 0.9, 10.0, 5.0)
        quick = self.candidate("quick", 0.7, 1.0, 5.0)
        rows = selecting.Pick.frontier(
            [best, worse, tied, quick], best, 1
        ).front
        assert [r["dominated"] for r in rows] == [False, True, False, False]
        assert [r["chosen"] for r in rows] == [True, False, False, False]
        assert rows[1] == {
            "model": "worse",
            "strategy": "default",
            "score": 0.8,
            "p95_latency_ms": 20.0,
            "model_mb": 6.0,
            "violations": ["latency"],
            "dominated": True,
            "chosen": False,
        }

    def test_the_frontier_respects_a_lower_is_better_metric(self):
        low = self.candidate("low", 0.1, 10.0, 5.0)
        high = self.candidate("high", 0.2, 10.0, 5.0)
        assert [
            r["dominated"]
            for r in selecting.Pick.frontier([low, high], low, -1).front
        ] == [False, True]
        assert [
            r["dominated"]
            for r in selecting.Pick.frontier([low, high], low, 1).front
        ] == [True, False]
        smaller = self.candidate("small", 0.1, 10.0, 4.0)
        assert [
            r["dominated"]
            for r in selecting.Pick.frontier([low, smaller], low, -1).front
        ] == [True, False]

    def test_reporting_reads_a_declared_column_as_floats(self):
        frame = pandas.DataFrame({"w": [1, 2]})
        assert reporting.Reporting.column(frame, "w").tolist() == [1.0, 2.0]
        assert reporting.Reporting.column(frame, "w").dtype == float
        assert reporting.Reporting.column(frame, None) is None
        assert reporting.Reporting.column(frame, "") is None
        assert reporting.Reporting.column(frame, "missing") is None

    def test_graft_leaves_a_profile_without_a_graph_alone(self):
        profile = types.SimpleNamespace(plan=self.plan())
        spec = types.SimpleNamespace(derivation=types.SimpleNamespace(nodes=()))
        assert surveying.Surveying.graft(spec, profile) is profile
