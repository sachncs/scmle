"""Registered claims: registered by hash, evaluated once on the one opening."""

import pytest

from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_ledger_governed import LedgerGoverned

SHA = "a" * 64


class TestLedgerClaimRunner:
    """The ledger claim runner tests."""

    @staticmethod
    def runner(calls, status="done", boom=False):
        def run(features, target):
            calls.append((len(features), len(target)))
            if boom:
                raise ValueError("estimator failed")
            return confirm.Output(
                statuses={"extra": status},
                documents={"extra_report.json": {"n": len(features)}},
            )

        return confirm.Docket(
            registered=(
                confirm.Commitment(
                    identifier="extra",
                    kind="baseline",
                    statement="a claim",
                    sha256=SHA,
                ),
            ),
            run=run,
        )

    @staticmethod
    def go(docket, effect=0.7, source=True, **kwargs):
        features, target = LedgerGoverned.build(rows=500, seed=0, effect=effect)
        cfeatures, ctarget = LedgerGoverned.build(
            rows=400, seed=9, effect=effect
        )
        return governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=LedgerGoverned.locate(cfeatures, ctarget)
            if source
            else None,
            run_dir=None,
            docket=docket,
            **kwargs,
        )

    def test_the_runner_gets_the_one_opened_frame_and_is_sealed_in_the_ledger(
        self,
    ):
        calls = []
        result = self.go(self.runner(calls))

        assert calls == [(400, 400)]
        confirmation = result.confirmation
        assert confirmation.outcome == confirm.CONFIRMED
        assert confirmation.registered["extra"]["status"] == "done"
        sealed = result.ledger.confirmation
        assert sealed["claims"] == confirmation.registered
        assert set(sealed["attachments"]) == {"extra_report.json"}
        assert result.ledger.claims["extra"]["sha256"] == SHA
        rows = [r["kind"] for r in result.ledger.rows]
        assert rows.index("claim") < rows.index("survivors")
        result.ledger.verify()

    def test_the_claim_is_bound_into_the_release_and_c_opens_once(self):
        features, target = LedgerGoverned.build(rows=500, seed=0, effect=0.7)
        cfeatures, ctarget = LedgerGoverned.build(rows=400, seed=9, effect=0.7)
        source = LedgerGoverned.locate(cfeatures, ctarget)
        calls = []
        governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=source,
            run_dir=None,
            docket=self.runner(calls),
        )
        events = [e["event"] for e in source.log.entries]
        assert events.count("open") == 1
        frozen = next(
            e for e in source.log.entries if e["event"] == "selection_frozen"
        )
        assert frozen["detail"]["registered_claims"] == ["extra"]

    def test_a_null_world_still_evaluates_the_registered_claim_on_c(self):
        calls = []
        result = self.go(self.runner(calls), effect=0.0)

        assert result.confirmation.outcome in {
            confirm.NO_SURVIVORS,
            confirm.FLOOR_NOT_EXCEEDED,
            confirm.CONFIRMED,
        }
        assert calls == [(400, 400)]
        assert result.confirmation.registered["extra"]["status"] == "done"

    def test_no_confirmation_set_means_not_evaluated(self):
        calls = []
        result = self.go(self.runner(calls), source=False)

        assert calls == []
        assert result.confirmation.registered["extra"]["status"] == (
            confirm.NOT_EVALUATED
        )
        assert result.confirmation.documents == {}

    def test_a_crashing_runner_is_failed_and_the_family_is_still_confirmed(
        self,
    ):
        calls = []
        result = self.go(self.runner(calls, boom=True))

        assert result.confirmation.outcome == confirm.CONFIRMED
        assert (
            result.confirmation.registered["extra"]["status"] == confirm.FAILED
        )

    @staticmethod
    def new_ledger():
        charter = CharterContracts.make_charter()
        return scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash=charter.digest,
            config=online_fdr.Settings(rule="e-lond", alpha=0.1),
            alpha=charter.budget.confirmation.alpha,
            seed=0,
        )

    def test_a_sealed_ledger_takes_no_new_claim(self):
        result = self.go(self.runner([]))
        with pytest.raises(scmle.assurance.ledger.ledger.LedgerError):
            result.ledger.enroll("late", "baseline", "x", SHA)

    def test_the_seal_must_state_every_registered_claim(self):
        ledger = self.new_ledger()
        ledger.enroll("c1", "baseline", "s", SHA)
        ledger.freeze()
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="registered claim"
        ):
            ledger.seal({"outcome": "x"})

    def test_registering_twice_with_the_same_hash_is_idempotent(self):
        ledger = self.new_ledger()
        first = ledger.enroll("c1", "baseline", "s", SHA)
        assert ledger.enroll("c1", "baseline", "s", SHA) is first
        with pytest.raises(scmle.assurance.ledger.ledger.LedgerError):
            ledger.enroll("c1", "baseline", "s", "b" * 64)

    def test_merged_runners_share_the_one_frame_and_fail_separately(self):
        calls = []

        def second(name, boom=False):
            def run(features, target):
                calls.append(name)
                if boom:
                    raise ValueError("no")
                return confirm.Output(
                    statuses={name: "ok"}, documents={f"{name}.json": {"k": 1}}
                )

            return confirm.Docket(
                registered=(
                    confirm.Commitment(
                        identifier=name,
                        kind="baseline",
                        statement=name,
                        sha256=SHA,
                    ),
                ),
                run=run,
            )

        merged = confirm.Docket.merge(
            None, second("a"), second("b", boom=True), second("c")
        )
        result = self.go(merged)

        assert calls == ["a", "b", "c"]
        states = {
            k: v["status"] for k, v in result.confirmation.registered.items()
        }
        assert states == {"a": "ok", "b": confirm.FAILED, "c": "ok"}
        assert set(result.confirmation.documents) == {"a.json", "c.json"}
        assert confirm.Docket.merge(None, None) is None
        with pytest.raises(ValueError, match="unique"):
            confirm.Docket.merge(second("a"), second("a"))
