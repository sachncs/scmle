"""Closed-loop wiring: incidents on halt, the feedback test, guarded registry."""

import json

import numpy
import pandas
import pytest

from benchmarks.qualification import streams
from scmle.artifacts import bundle
from scmle.contracts import data
from scmle.contracts import tasks
from scmle.governance import deployment_ledger
from scmle.governance import never_list
import scmle.governance.loop.terms
import scmle.governance.registry
import scmle.models.registry
from scmle.operations import lifecycle
from scmle.preparation import preprocessing
from tests.unit import test_loop

APPROVAL_KEY = "promotion-review-key"
PLAN = data.Blueprint(numeric=("a", "b"), categorical=())
MODELS = scmle.models.registry.Catalog.stock()


class TestLoopWiring:
    """The loop wiring tests."""

    @staticmethod
    def halted_loop(tmp_path, hooks=None):
        loop = test_loop.Loop.open_loop(
            tmp_path,
            test_loop.Loop.make_policy(
                reference=0.5, tolerance=0.4, target=0.05
            ),
            hooks=hooks,
        )
        test_loop.Loop.feed(
            loop,
            streams.simulate(test_loop.Loop.spec(base=0.3, batches=60, seed=8)),
        )
        return loop

    def test_a_halt_writes_one_open_incident_row(self, tmp_path):
        loop = self.halted_loop(tmp_path)
        assert loop.ledger.halted
        incidents = test_loop.Loop.rows(loop, deployment_ledger.INCIDENT)
        assert len(incidents) == 1
        assert incidents[0]["body"]["status"] == "open"
        assert (
            incidents[0]["body"]["reason"]
            == scmle.governance.loop.terms.HALT_SELECTIVE
        )
        loop.ledger.verify()

    def test_the_open_incident_hook_runs_after_the_ledger_row(self, tmp_path):
        seen = []

        def hook(reason):
            text = (
                tmp_path / "deploy" / deployment_ledger.FILE_NAME
            ).read_text()
            seen.append((reason, text.count('"kind": "incident"')))

        self.halted_loop(
            tmp_path, scmle.governance.loop.terms.Hooks(incident=hook)
        )
        assert seen == [(scmle.governance.loop.terms.HALT_SELECTIVE, 1)]

    @staticmethod
    def feedback_groups(gamma):
        stream = streams.feedback_stream(
            100, 100, gamma=gamma, bypass=0.3, seed=1
        )
        frame = pandas.DataFrame({"z": stream.next_z.reshape(-1)})
        flags = stream.bypass.reshape(-1)
        return frame[flags].iloc[:300], frame[~flags].iloc[:300]

    @staticmethod
    def read_mechanism(loop):
        return json.loads(
            (
                loop.directory
                / scmle.governance.loop.terms.LABEL_MECHANISM_FILE
            ).read_text()
        )

    def test_feedback_cannot_be_tested_without_a_declared_bypass_slice(
        self, tmp_path
    ):
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:178.
        # Enforces website/src/learn/what-scmle-cannot-do.html:41-42.
        loop = test_loop.Loop.open_loop(tmp_path)
        bypass, model = self.feedback_groups(0.8)
        with pytest.raises(ValueError) as caught:
            loop.performativity(bypass, model)
        assert str(caught.value) == (
            "no bypass slice is declared (policy.bypass is 0): "
            "feedback cannot be tested"
        )

    def test_a_feedback_loop_is_recorded_escalated_and_survives_reopening(
        self,
        tmp_path,
    ):
        loop = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(bypass=0.3)
        )
        bypass, model = self.feedback_groups(0.8)
        check = loop.performativity(bypass, model)
        assert check.p_value is not None and check.p_value <= 0.05
        record = self.read_mechanism(loop)
        assert record["feedback"] == "loop_detected"
        assert record["feedback_test"]["n_bypass"] == 300
        assert any(
            e.question["action"] == "feedback_loop_detected"
            for e in loop.survey()
        )
        again = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(bypass=0.3)
        )
        assert not again.halted
        assert again.feedback == loop.feedback

    def test_no_feedback_loop_is_reported_without_an_escalation(self, tmp_path):
        loop = test_loop.Loop.open_loop(
            tmp_path, test_loop.Loop.make_policy(bypass=0.3)
        )
        bypass, model = self.feedback_groups(0.0)
        loop.performativity(bypass, model)
        assert self.read_mechanism(loop)["feedback"] == "no_loop_detected"
        assert not loop.survey()

    # ------------------------------------------------------------ guarded registry

    @staticmethod
    def traffic(rows=400, seed=0, flip=False):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        signal = frame.a + 0.3 * frame.b + rng.normal(0, 0.5, rows)
        frame["y"] = ((-signal if flip else signal) > 0).astype(int)
        return frame

    @staticmethod
    def bundle_of(frame):
        features = frame.drop(columns="y")
        fitted = (
            preprocessing.Candidate(plan=PLAN)
            .instantiate(
                MODELS.get("logistic_regression"), tasks.Task.BINARY, 0
            )
            .fit(features, frame.y)
        )
        return bundle.Bundle.create(
            fitted,
            PLAN,
            features,
            "y",
            "binary_classification",
            "roc_auc",
            "logistic_regression",
        )

    @staticmethod
    def sanction(record):
        return scmle.governance.registry.Sanction(
            model=record.model,
            version=record.version,
            content=record.content_id,
            reviewer="unit-reviewer",
            decision=scmle.governance.registry.Verdict.APPROVED,
            reason="verified unit fixture",
            evidence=("unit-evidence.json",),
            approved="2026-10-20T00:00:00+00:00",
        ).sign(APPROVAL_KEY)

    @pytest.fixture(scope="module")
    def exported(self, tmp_path_factory):
        root = tmp_path_factory.mktemp("bundles")
        return (
            self.bundle_of(self.traffic()).save(root / "one"),
            self.bundle_of(self.traffic(seed=0, flip=True)).save(root / "two"),
        )

    @staticmethod
    def guarded(tmp_path, exported):
        loop = test_loop.Loop.open_loop(tmp_path)
        store = scmle.governance.registry.Registry(tmp_path / "registry")
        loop.intercept(store)
        first = store.register("m", exported[0], trusted=True)
        second = store.register("m", exported[1], trusted=True)
        return loop, store, first, second

    @staticmethod
    def approve_pending(loop):
        pending = loop.survey()
        assert len(pending) == 1
        loop.reply(pending[0].id, test_loop.Loop.reply_to(pending[0]))

    def test_an_unattested_champion_move_is_refused_and_escalated(
        self, tmp_path, exported
    ):
        loop, store, *records = self.guarded(tmp_path, exported)
        first = records[0]
        with pytest.raises(never_list.UnattestedError):
            store.promote(
                "m", 1, approval=self.sanction(first), signing_key=APPROVAL_KEY
            )
        assert "champion" not in store.aliases("m")
        assert loop.survey()[0].question["detail"] == {
            "model": "m",
            "version": 1,
        }
        # The loop's saved state still matches the ledger the guard wrote to.
        assert not test_loop.Loop.open_loop(tmp_path).halted

    def test_staging_aliases_stay_free(self, tmp_path, exported):
        store = self.guarded(tmp_path, exported)[1]
        store.promote("m", 2, alias=scmle.governance.registry.CHALLENGER)
        assert store.aliases("m") == {scmle.governance.registry.CHALLENGER: 2}

    def test_promote_challenger_needs_the_attestation_and_the_approval(
        self, tmp_path, exported
    ):
        loop, store, *records = self.guarded(tmp_path, exported)
        second = records[1]
        store.promote("m", 2, alias=scmle.governance.registry.CHALLENGER)
        manager = lifecycle.Maintainer(store, "m", str(tmp_path / "work"))
        approval = self.sanction(second)
        with pytest.raises(never_list.UnattestedError):
            manager.elevate(approval, signing_key=APPROVAL_KEY)
        self.approve_pending(loop)
        record = manager.elevate(approval, signing_key=APPROVAL_KEY)
        assert record.version == 2 and store.resolve("m").version == 2

    def test_a_rollback_needs_an_attestation_naming_the_rollback(
        self, tmp_path, exported
    ):
        loop, store, first, second = self.guarded(tmp_path, exported)
        # Put both versions in place without the guard, as an older deployment did.
        store.attach(None, "stream")
        for record in (first, second):
            store.promote(
                "m",
                record.version,
                approval=self.sanction(record),
                signing_key=APPROVAL_KEY,
            )
        loop.intercept(store)
        manager = lifecycle.Maintainer(store, "m", str(tmp_path / "work"))
        with pytest.raises(never_list.UnattestedError):
            manager.revertible(
                self.traffic(1200, seed=20),
                "y",
                approval=self.sanction(first),
                signing_key=APPROVAL_KEY,
            )
        assert store.resolve("m").version == 2
        self.approve_pending(loop)
        outcome = manager.revertible(
            self.traffic(1200, seed=20),
            "y",
            approval=self.sanction(first),
            signing_key=APPROVAL_KEY,
        )
        assert outcome.reverted and store.resolve("m").version == 1

    def test_a_guarded_loop_move_spends_a_single_use_attestation_once(
        self, tmp_path, exported
    ):
        # Enforces website/src/pages/docs/operating-loop.astro:49.
        loop = test_loop.Loop.open_loop(tmp_path, single_use_attestations=True)
        store = scmle.governance.registry.Registry(tmp_path / "registry")
        loop.intercept(store)
        record = store.register("m", exported[0], trusted=True)
        approval = self.sanction(record)
        with pytest.raises(never_list.UnattestedError):
            loop.move(store, "m", 1, approval, APPROVAL_KEY)
        self.approve_pending(loop)
        loop.move(store, "m", 1, approval, APPROVAL_KEY)
        assert store.resolve("m").version == 1
        assert (
            len(test_loop.Loop.rows(loop, deployment_ledger.ATTESTATION_USED))
            == 1
        )

    def test_a_refused_approval_does_not_spend_a_single_use_attestation(
        self, tmp_path, exported
    ):
        loop = test_loop.Loop.open_loop(tmp_path, single_use_attestations=True)
        store = scmle.governance.registry.Registry(tmp_path / "registry")
        loop.intercept(store)
        record = store.register("m", exported[0], trusted=True)
        approval = self.sanction(record)
        with pytest.raises(never_list.UnattestedError):
            store.promote("m", 1, approval=approval, signing_key=APPROVAL_KEY)
        self.approve_pending(loop)
        with pytest.raises(scmle.governance.registry.errors.ArtifactError):
            store.promote("m", 1, approval=None, signing_key=APPROVAL_KEY)
        assert (
            test_loop.Loop.rows(loop, deployment_ledger.ATTESTATION_USED) == []
        )
        store.promote("m", 1, approval=approval, signing_key=APPROVAL_KEY)
        assert store.resolve("m").version == 1
