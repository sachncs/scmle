"""Delayed labels into the closed loop, the retraining policy, gated replacement.

The loop here keeps ``alarm_gates_retrain`` False, as the certified loop
does: its alarm escalates for investigation and trains nothing. Retraining
proposals come from the operations policy and travel the same escalation
path; a person's signed reply is what lets a recommended retrain run.
"""

import dataclasses
import json
import types

import numpy
import pandas
import pytest

from scmle.governance import deployment_ledger
from scmle.operations import continuous
from scmle.operations import signals
from tests import support_ops
from tests import support_release
from tests import support_runtime
from tests.support_continuous import MODEL
from tests.support_continuous import SupportContinuous

SPECS = [
    continuous.Indicator(
        name="conversion",
        kind="business",
        better="higher",
        margin=0.0,
        primary=True,
    ),
    continuous.Indicator(
        name="latency_ms", kind="operational", better="lower", margin=5.0
    ),
]
CARD = continuous.Scorecard(specs=SPECS)


class ContinuousEvaluation:
    """Fixtures and helpers the continuous evaluation tests share."""

    # ---- after promotion ---------------------------------------------------

    @staticmethod
    def periods(seed=0, n=300, shift_conv=0.0, shift_latency=0.0):
        rng = numpy.random.default_rng(seed)
        before = {
            "conversion": rng.binomial(1, 0.10, n).astype(float),
            "latency_ms": rng.normal(120, 20, n),
        }
        after = {
            "conversion": rng.binomial(1, 0.10 + shift_conv, n).astype(float),
            "latency_ms": rng.normal(120 + shift_latency, 20, n),
        }
        return before, after


class TestContinuousEvaluation:
    """The continuous evaluation tests."""

    @staticmethod
    def named(name, category, breached, value=0.5, samples=500):
        return signals.Signal(
            name=name,
            category=category,
            status=signals.Status.BREACHED if breached else signals.Status.OK,
            value=value,
            threshold=0.2,
            direction="max",
            samples=samples,
        )

    def test_the_f13_alarm_escalates_for_investigation_and_trains_nothing(
        self, tmp_path
    ):
        loop, ignored, ignored, called = SupportContinuous.degraded(tmp_path)
        assert SupportContinuous.kinds(
            loop, deployment_ledger.ALARM
        ) and not SupportContinuous.kinds(loop, deployment_ledger.RETRAIN)
        assert not called and loop.policy.retrain is False
        actions = [e.question["action"] for e in loop.survey()]
        assert "l1_alarm_investigate" in actions

    def test_a_recommendation_reaches_a_person_and_trains_only_after_approval(
        self,
        tmp_path,
    ):
        loop, ev, ignored, called = SupportContinuous.degraded(tmp_path)
        decision = ev.review(SupportContinuous.loss_signals(0.4))
        assert decision.action == "recommend" and decision.escalation
        assert decision.retrain is False and not called
        pending = {e.id: e for e in loop.survey()}
        question = pending[decision.escalation].question
        assert question["action"] == continuous.RETRAIN_QUESTION
        assert pending[decision.escalation].fallback == "no_retrain"
        with pytest.raises(ValueError, match="no approving reply"):
            ev.execute(decision.escalation)
        loop.reply(
            decision.escalation,
            SupportContinuous.reply_to(pending[decision.escalation]),
        )
        assert ev.execute(decision.escalation) == "challenger-1"
        assert called == [1]
        registered = [
            r
            for r in SupportContinuous.kinds(
                loop, deployment_ledger.CHALLENGER_RESULT
            )
            if r["body"]["phase"] == deployment_ledger.REGISTERED
        ]
        assert registered[0]["body"]["name"] == "challenger-1"
        assert (
            SupportContinuous.kinds(loop, deployment_ledger.RETRAIN)[0]["body"][
                "mode"
            ]
            == "recommend"
        )

    def test_a_rejecting_reply_does_not_start_a_retrain(self, tmp_path):
        loop, ev, ignored, called = SupportContinuous.degraded(tmp_path)
        decision = ev.review(SupportContinuous.loss_signals(0.4))
        target = next(e for e in loop.survey() if e.id == decision.escalation)
        loop.reply(target.id, SupportContinuous.reply_to(target, "reject"))
        with pytest.raises(ValueError):
            ev.execute(decision.escalation)
        assert not called

    def test_trigger_mode_trains_a_challenger_at_once_and_still_escalates(
        self, tmp_path
    ):
        loop, ev, ignored, called = SupportContinuous.degraded(
            tmp_path, policy=continuous.Trigger()
        )
        decision = ev.review(SupportContinuous.loss_signals(0.4))
        assert (
            decision.action == "trigger"
            and decision.challenger == "challenger-1"
        )
        assert called == [1] and decision.escalation
        assert (
            SupportContinuous.kinds(loop, deployment_ledger.RETRAIN)[0]["body"][
                "mode"
            ]
            == "trigger"
        )
        assert loop.policy.retrain is False
        assert "challenger-1" in loop.ledger.registered

    def test_a_proposal_is_not_repeated_during_the_cooldown(self, tmp_path):
        loop, ev, ignored, ignored = SupportContinuous.degraded(tmp_path)
        first = ev.review(SupportContinuous.loss_signals(0.4))
        again = ev.review(SupportContinuous.loss_signals(0.4))
        assert first.action == "recommend" and again.action == "none"
        assert "cooldown" in again.withheld
        assert [e.question["action"] for e in loop.survey()].count(
            continuous.RETRAIN_QUESTION
        ) == 1

    # ---- the policy on its own ---------------------------------------------

    @staticmethod
    def judge(rows, **options):
        return continuous.Policy(**options.pop("policy", {})).decide(
            rows,
            options.pop("alarm", False),
            options.pop("age", None),
            options.pop("since", None),
        )

    def test_drift_alone_is_never_a_reason_to_retrain(self):
        # Enforces docs/OPERATIONS.md:78.
        # Enforces website/src/learn/observability.html:32.
        drift = self.named(
            "feature_psi_max", signals.Category.DATA_QUALITY, True
        )
        primary, support, held = self.judge([drift])
        assert primary == [] and support and held is None

    def test_performance_with_too_few_outcomes_is_not_enough(self):
        few = self.named(
            "windowed_loss",
            signals.Category.MODEL_PERFORMANCE,
            True,
            samples=40,
        )
        assert self.judge([few])[0] == []
        assert len(self.judge([few], policy={"outcomes": 30})[0]) == 1

    def test_age_and_alarm_are_primary_reasons_when_declared(self):
        assert self.judge([], age=400, policy={"staleness": 365})[0]
        assert not self.judge([], age=100, policy={"staleness": 365})[0]
        assert not self.judge([], age=400)[0]
        assert self.judge([], alarm=True)[0] == ["the loop's L1 alarm fired"]

    def test_open_infrastructure_or_data_faults_hold_a_proposal_back(self):
        loss = self.named(
            "windowed_loss", signals.Category.MODEL_PERFORMANCE, True
        )
        infra = self.named(
            "availability", signals.Category.INFRASTRUCTURE, True
        )
        data = self.named(
            "invalid_request_rate", signals.Category.DATA_QUALITY, True
        )
        assert "infrastructure" in self.judge([loss, infra])[2]
        assert "data-quality" in self.judge([loss, data])[2]
        assert self.judge([loss])[2] is None
        assert "cooldown" in self.judge([loss], since=3)[2]
        assert self.judge([loss], since=30)[2] is None

    def test_a_held_back_reason_is_recorded_and_nothing_is_escalated(
        self, tmp_path
    ):
        loop = SupportContinuous.make_loop(tmp_path)
        ev = SupportContinuous.evaluation(tmp_path, loop)
        rows = [
            *SupportContinuous.loss_signals(0.4),
            self.named("availability", signals.Category.INFRASTRUCTURE, True),
        ]
        decision = ev.review(rows)
        assert (
            decision.action == "none" and "infrastructure" in decision.withheld
        )
        assert not loop.survey()
        assert ev.history.select("retrain_review")

    def test_policy_and_spec_validation(self):
        with pytest.raises(ValueError):
            continuous.Policy(outcomes=0)
        with pytest.raises(ValueError):
            continuous.Policy(staleness=0)
        with pytest.raises(ValueError):
            continuous.Indicator(name="x", kind="finance", better="higher")
        with pytest.raises(ValueError):
            continuous.Indicator(name="x", kind="business", better="bigger")

    # ---- feeding -----------------------------------------------------------

    def test_business_outcomes_become_bounded_losses_and_are_kept(
        self, tmp_path
    ):
        loop = SupportContinuous.make_loop(tmp_path)
        ev = SupportContinuous.evaluation(tmp_path, loop)
        loop.observe(
            pandas.DataFrame({"case_id": ["a", "b", "c"]}),
            numpy.zeros(3),
            ["approve"] * 3,
        )
        assert ev.feed({"a": 0.0, "b": 50.0, "c": 400.0}, cap=100.0) == 3
        stored = loop.batches[0]["labels"]
        assert stored == {"a": 0.0, "b": 0.5, "c": 1.0}
        kept = [
            json.loads(line)
            for line in (tmp_path / "ops" / continuous.LABELS_FILE)
            .read_text()
            .splitlines()
        ]
        assert kept[0]["kind"] == "business_outcomes"
        assert kept[0]["values"]["c"] == 400.0
        with pytest.raises(ValueError):
            ev.feed({"a": -1.0}, cap=10.0)
        with pytest.raises(ValueError):
            ev.feed({"a": 1.0}, cap=0.0)

    # ---- history -----------------------------------------------------------

    def test_datasets_are_versioned_by_content_and_preserved(self, tmp_path):
        ev = SupportContinuous.evaluation(
            tmp_path, SupportContinuous.make_loop(tmp_path)
        )
        frame = support_ops.SupportOps.frame(50, seed=1)
        first = ev.record("m1", frame, {"auc": 0.9}, "initial")
        again = ev.record("m1b", frame.copy(), {"auc": 0.9}, "same data")
        other = ev.record(
            "m2", support_ops.SupportOps.frame(50, seed=2), {"auc": 0.8}, "new"
        )
        version = first["facts"]["dataset_version"]
        assert version == again["facts"]["dataset_version"]
        assert version != other["facts"]["dataset_version"]
        saved = tmp_path / "ops" / continuous.DATASET_DIRECTORY
        assert len(list(saved.iterdir())) == 2
        reloaded = continuous.Dataset.load(tmp_path / "ops", version)
        assert reloaded.stamp() == version
        path = saved / (version.replace(":", "-") + ".csv")
        path.write_text(path.read_text().replace("basic", "other", 1))
        with pytest.raises(ValueError, match="has changed"):
            continuous.Dataset.load(tmp_path / "ops", version)
        shuffled = frame.sample(frac=1.0, random_state=1)[
            list(frame.columns)[::-1]
        ]
        moved = continuous.Dataset(frame=shuffled.reset_index(drop=True))
        assert moved.stamp() != version
        assert len(ev.history.rows()) == 3

    def test_the_history_chain_detects_edits(self, tmp_path):
        ev = SupportContinuous.evaluation(
            tmp_path, SupportContinuous.make_loop(tmp_path)
        )
        ev.record(
            "m", support_ops.SupportOps.frame(20), {}, "r", preserve=False
        )
        ev.record(
            "n", support_ops.SupportOps.frame(21), {}, "r", preserve=False
        )
        path = ev.history.path
        text = path.read_text()
        path.write_text(text.replace('"rows": 20', '"rows": 99'))
        with pytest.raises(ValueError, match="broken"):
            ev.history.rows()
        path.write_text(text)
        assert len(ev.history.rows()) == 2
        lines = text.splitlines()
        path.write_text(lines[1] + "\n")
        with pytest.raises(ValueError):
            ev.history.rows()

    # ---- challenger against champion, then replacement ---------------------

    def test_a_challenger_that_wins_is_proposed_by_the_loop_in_order(
        self, tmp_path
    ):
        loop, ev = SupportContinuous.winning_challenger(tmp_path)
        assert ev.nominations() == ["challenger-1"]
        assert ev.history.select("promotion_proposal")
        decided = [
            r["body"]
            for r in SupportContinuous.kinds(
                loop, deployment_ledger.CHALLENGER_RESULT
            )
            if r["body"]["phase"] == deployment_ledger.DECIDED
        ]
        assert decided[0]["rejected"] is True
        loop.ledger.verify()

    def test_a_new_model_deploys_only_after_the_proposal_the_gate_and_the_approval(
        self,
        tmp_path,
    ):
        # Enforces docs/OPERATIONS.md:84.
        # Enforces website/src/learn/observability.html:33.
        ignored, ev = SupportContinuous.winning_challenger(tmp_path)
        release, plane, store = SupportContinuous.release_world(tmp_path)
        assert release.promote(
            MODEL,
            1,
            plane,
            "staging",
            support_runtime.OLD,
            signing_key=support_release.KEY,
        ).done
        good = SupportContinuous.candidate_for(store)
        unsigned = dataclasses.replace(
            good, model=dataclasses.replace(good.model, signed=False)
        )
        failed_scan = dataclasses.replace(
            good, scan=dataclasses.replace(good.scan, passed=False)
        )
        unapproved = dataclasses.replace(good, approval=None)
        self_approved = dataclasses.replace(good, approver=good.requester)
        for name, bad in {
            "unsigned": unsigned,
            "scan": failed_scan,
            "approval": unapproved,
            "same approver": self_approved,
        }.items():
            refused = ev.replace(
                "challenger-1", release, plane, bad, support_release.KEY
            )
            assert not refused.done and refused.reasons, name
            assert release.environment(MODEL, "staging")["version"] == 1, name
        no_proposal = ev.replace(
            "someone-else", release, plane, good, support_release.KEY
        )
        assert not no_proposal.done
        assert "no promotion proposal" in no_proposal.reasons[0]
        assert release.environment(MODEL, "staging")["version"] == 1
        done = ev.replace(
            "challenger-1", release, plane, good, support_release.KEY
        )
        assert done.done and done.outcome.version == 2
        assert release.environment(MODEL, "staging")["version"] == 2
        assert release.reconcile(MODEL, "staging", plane.observe()).consistent
        kinds_seen = [r["kind"] for r in ev.history.rows()]
        assert kinds_seen.count("replacement_refused") == 5
        assert kinds_seen.count("replacement") == 1

    def test_production_replacement_needs_the_signed_staging_record(
        self, tmp_path
    ):
        # Enforces docs/OPERATIONS.md:84.
        # Enforces website/src/learn/observability.html:33.
        ignored, ev = SupportContinuous.winning_challenger(tmp_path)
        release, plane, store = SupportContinuous.release_world(tmp_path)
        prod = support_release.SupportRelease.candidate(
            "production",
            model=store.resolve(MODEL, 2),
            approval=support_runtime.SupportRuntime.sanction(2),
        )
        refused = ev.replace(
            "challenger-1", release, plane, prod, support_release.KEY
        )
        assert not refused.done
        assert any("staging deployment record" in r for r in refused.reasons)

    def test_a_platform_that_does_not_confirm_leaves_the_registry_alone(
        self, tmp_path
    ):
        # Enforces docs/OPERATIONS.md:84.
        # Enforces website/src/learn/observability.html:33.
        ignored, ev = SupportContinuous.winning_challenger(tmp_path)
        release, ignored, store = SupportContinuous.release_world(tmp_path)
        plane = support_runtime.MemoryPlane(never_settles=True)
        result = ev.replace(
            "challenger-1",
            release,
            plane,
            SupportContinuous.candidate_for(store),
            support_release.KEY,
        )
        assert not result.done and result.outcome is not None
        assert release.environment(MODEL, "staging") is None

    def test_an_offline_comparison_that_keeps_the_champion_blocks_replacement(
        self,
        tmp_path,
    ):
        # Enforces docs/OPERATIONS.md:84.
        # Enforces website/src/learn/observability.html:33.
        ignored, ev = SupportContinuous.winning_challenger(tmp_path)
        release, plane, store = SupportContinuous.release_world(tmp_path)
        keep = types.SimpleNamespace(decision="keep")
        result = ev.replace(
            "challenger-1",
            release,
            plane,
            SupportContinuous.candidate_for(store),
            support_release.KEY,
            comparison=keep,
        )
        assert not result.done and "offline comparison" in result.reasons[0]

    def test_a_clear_gain_is_reported_with_its_interval_not_a_point(self):
        before, after = ContinuousEvaluation.periods(shift_conv=0.12)
        result = CARD.reassess(before, after)
        assert result["overall"] == "helped"
        conversion = result["metrics"][0]
        low, high = conversion["interval"]
        assert 0 < low < high and conversion["confidence"] == 0.975
        assert "cannot separate the model" in result["statement"]
        assert "helped" in result["statement"]

    def test_a_regression_in_any_selected_metric_is_harm(self):
        before, after = ContinuousEvaluation.periods(
            shift_conv=0.12, shift_latency=40.0
        )
        result = CARD.reassess(before, after)
        assert result["overall"] == "harmed"
        assert result["metrics"][1]["verdict"] == "worse"

    def test_no_change_and_small_samples_are_inconclusive_not_helped(self):
        before, after = ContinuousEvaluation.periods(seed=5)
        assert CARD.reassess(before, after)["overall"] == ("inconclusive")
        before, after = ContinuousEvaluation.periods(n=10, shift_conv=0.5)
        small = CARD.reassess(before, after)
        assert small["overall"] == "inconclusive"
        assert small["metrics"][0]["interval"] is None

    def test_the_check_is_deterministic_and_validates_inputs(self, tmp_path):
        before, after = ContinuousEvaluation.periods(shift_conv=0.1)
        seeded = continuous.Scorecard(specs=SPECS, seed=4)
        first = seeded.reassess(before, after)
        assert first == seeded.reassess(before, after)
        with pytest.raises(ValueError):
            continuous.Scorecard(specs=[]).reassess(before, after)
        with pytest.raises(ValueError):
            CARD.reassess({"conversion": [1.0]}, after)
        ev = SupportContinuous.evaluation(
            tmp_path, SupportContinuous.make_loop(tmp_path)
        )
        recorded = ev.followup(CARD, before, after)
        assert (
            recorded["overall"]
            == ev.history.select("post_promotion_check")[0]["facts"]["overall"]
        )

    # ---- holdback ----------------------------------------------------------

    def test_holdback_assignment_is_deterministic_and_hits_its_fraction(self):
        ids = [f"user-{k}" for k in range(20000)]
        seventh = continuous.Holdback(fraction=0.1, salt="release-7")
        first = seventh.reserve(ids)
        assert (first == seventh.reserve(ids)).all()
        assert abs(first.mean() - 0.1) < 0.01
        other = continuous.Holdback(fraction=0.1, salt="release-8").reserve(ids)
        assert (first != other).any()
        # a unit's side does not depend on the other units in the call
        assert first[17] == seventh.reserve(ids[17:18])[0]

    def test_holdback_assignment_rejects_a_fraction_outside_the_open_unit_interval(
        self,
    ):
        for bad in (0.0, 1.0, -0.2, 1.5):
            with pytest.raises(ValueError):
                continuous.Holdback(fraction=bad, salt="s")

    def test_a_concurrent_holdback_attributes_the_change_to_the_model(self):
        rng = numpy.random.default_rng(0)
        holdback = {
            "conversion": rng.binomial(1, 0.10, 400).astype(float),
            "latency_ms": rng.normal(120, 20, 400),
        }
        promoted = {
            "conversion": rng.binomial(1, 0.25, 3600).astype(float),
            "latency_ms": rng.normal(120, 20, 3600),
        }
        result = CARD.check(holdback, promoted, fraction=0.1)
        assert result["overall"] == "helped"
        assert result["design"] == "concurrent_holdback"
        assert "attributable" in result["statement"]
        assert "cannot separate the model" not in result["statement"]
        assert result["ratio_check"]["flag"] is False
        assert result["ratio_check"]["holdback_units"] == 400

    def test_a_holdback_of_the_wrong_size_is_flagged_and_blocks_a_helped_verdict(
        self,
    ):
        rng = numpy.random.default_rng(1)
        holdback = {
            "conversion": rng.binomial(1, 0.10, 100).astype(float),
            "latency_ms": rng.normal(120, 20, 100),
        }
        promoted = {
            "conversion": rng.binomial(1, 0.30, 3900).astype(float),
            "latency_ms": rng.normal(120, 20, 3900),
        }
        result = CARD.check(holdback, promoted, fraction=0.2)
        assert result["ratio_check"]["flag"] is True
        assert result["overall"] == "inconclusive"
        assert "assignment" in result["statement"]
