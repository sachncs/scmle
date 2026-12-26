"""Ledger integrity: anchored head, freeze-and-hash, exposure, refusals, reuse.

STAT-3 (plan/production_hardening.md): the exploration budget survives a
truncated ledger and a new run directory. Related work 4.2, 4.3 and 4.7: each
candidate and its test are frozen before the evidence opens, the data each
candidate has seen is recorded and never gives its promotion evidence, a
second opening of the confirmation set is refused, logged and recorded. C1
``confirm.reuse_exhausted``: a charter field sets the reuse limits, so a
charter run reaches the gate.
"""

from fractions import Fraction
import json
import logging

import pytest

from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import governed
from scmle.assurance.ledger.confirm import thresholdout
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from tests.unit.test_charter_contracts import make_charter
from tests.unit.test_ledger_governed import build
from tests.unit.test_ledger_governed import locate


class Runs:
    """Builds governed runs that share a registry folder."""

    @classmethod
    def scout(cls, folder, registry, charter=None, seed=0):
        features, target = build(seed=seed)
        return governed.scout(
            charter=charter or make_charter(),
            features=features,
            target=target,
            classification=False,
            run_dir=folder,
            registry=registry,
        )

    @classmethod
    def reopen(cls, folder, registry, explored):
        charter = explored.charter
        return scmle.assurance.ledger.ledger.Ledger.open(
            folder,
            charter,
            anchor=scmle.assurance.ledger.ledger.Anchor.place(
                registry, folder, charter.digest, explored.data
            ),
        )

    @classmethod
    def rows(cls, path):
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    @classmethod
    def write(cls, path, rows):
        path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
            encoding="utf-8",
        )


class TestAnchor:
    """STAT-3: the exploration budget survives truncation and new folders."""

    def test_a_truncated_ledger_is_refused_and_logged(self, tmp_path, caplog):
        run = tmp_path / "one"
        explored = Runs.scout(run, tmp_path)
        path = run / scmle.assurance.ledger.ledger.FILE_NAME
        rows = Runs.rows(path)
        assert len(rows) == len(explored.ledger.rows) > 3
        Runs.write(path, rows[:3])
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(
                scmle.assurance.ledger.ledger.LedgerError,
                match="shorter than the head",
            ),
        ):
            Runs.scout(run, tmp_path)
        assert "shorter than the head anchored" in caplog.text

    def test_a_new_run_directory_does_not_restore_the_budget(
        self, tmp_path, caplog
    ):
        Runs.scout(tmp_path / "one", tmp_path)
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(
                scmle.assurance.ledger.ledger.LedgerError,
                match="new run directory",
            ),
        ):
            Runs.scout(tmp_path / "two", tmp_path)
        assert not (
            tmp_path / "two" / scmle.assurance.ledger.ledger.FILE_NAME
        ).exists()
        assert "refusing the ledger" in caplog.text

    def test_a_deleted_ledger_is_refused(self, tmp_path):
        run = tmp_path / "one"
        Runs.scout(run, tmp_path)
        (run / scmle.assurance.ledger.ledger.FILE_NAME).unlink()
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            match="shorter than the head",
        ):
            Runs.scout(run, tmp_path)

    def test_a_replaced_ledger_is_refused(self, tmp_path):
        run = tmp_path / "one"
        Runs.scout(run, tmp_path)
        other = tmp_path / "other"
        Runs.scout(other, None, seed=1)
        name = scmle.assurance.ledger.ledger.FILE_NAME
        (run / name).write_bytes((other / name).read_bytes())
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="anchored"
        ):
            Runs.scout(run, tmp_path)

    def test_the_same_run_resumes_with_its_spent_wealth(self, tmp_path):
        first = Runs.scout(tmp_path / "one", tmp_path)
        again = Runs.reopen(tmp_path / "one", tmp_path, first)
        assert again.rows == first.ledger.rows
        assert again.wealth == first.ledger.wealth
        assert again.anchor is not None

    def test_other_data_under_the_same_charter_has_its_own_anchor(
        self, tmp_path
    ):
        Runs.scout(tmp_path / "one", tmp_path)
        Runs.scout(tmp_path / "two", tmp_path, seed=1)

    def test_a_chain_ahead_of_its_anchor_is_re_anchored(self, tmp_path):
        run = tmp_path / "one"
        explored = Runs.scout(run, tmp_path)
        anchor = explored.ledger.anchor
        stored = json.loads(anchor.path.read_text(encoding="utf-8"))
        rows = Runs.rows(run / scmle.assurance.ledger.ledger.FILE_NAME)
        stored.update(head=rows[-2]["hash"], rows=len(rows) - 1)
        anchor.path.write_text(json.dumps(stored), encoding="utf-8")
        Runs.reopen(run, tmp_path, explored)
        assert anchor.read()["head"] == rows[-1]["hash"]

    def test_the_anchor_must_lie_outside_the_run_directory(self, tmp_path):
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            match="outside the run directory",
        ):
            scmle.assurance.ledger.ledger.Anchor.place(
                tmp_path / "one" / "inner", tmp_path / "one", "c", "d"
            )

    def test_an_unreadable_anchor_is_refused(self, tmp_path):
        explored = Runs.scout(tmp_path / "one", tmp_path)
        explored.ledger.anchor.path.write_text("{", encoding="utf-8")
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="unreadable"
        ):
            Runs.scout(tmp_path / "one", tmp_path)


class TestFreeze:
    """Each candidate and its test are hashed before the evidence opens."""

    def test_each_registration_stores_its_freeze_and_its_result_names_it(
        self, tmp_path
    ):
        explored = Runs.scout(tmp_path / "one", None)
        ledger = explored.ledger
        registers = [r for r in ledger.rows if r["kind"] == "register"]
        results = {
            r["body"]["hypothesis_id"]: r
            for r in ledger.rows
            if r["kind"] == "result"
        }
        assert registers
        for row in registers:
            spec = ledger.hypotheses[row["body"]["hypothesis_id"]].spec
            assert row["body"]["frozen"] == spec.freeze()
            result = results[row["body"]["hypothesis_id"]]
            assert result["body"]["frozen"] == row["body"]["frozen"]
            assert result["seq"] > row["seq"]

    @pytest.mark.parametrize(
        ("kinds", "message"),
        [
            (("register",), "freeze"),
            (("result",), "freeze"),
            (("register", "result"), "does not freeze its own candidate"),
        ],
    )
    def test_evidence_not_bound_to_its_freeze_is_refused(
        self, tmp_path, kinds, message
    ):
        run = tmp_path / "one"
        Runs.scout(run, None)
        path = run / scmle.assurance.ledger.ledger.FILE_NAME
        rows = Runs.rows(path)
        register = next(r for r in rows if r["kind"] == "register")
        named = register["body"]["hypothesis_id"]
        for row in rows:
            if row["kind"] in kinds and row["body"]["hypothesis_id"] == named:
                row["body"]["frozen"] = "0" * 64
        for index, current in enumerate(rows):
            current["prev"] = (
                scmle.assurance.ledger.ledger.GENESIS
                if index == 0
                else rows[index - 1]["hash"]
            )
            current["hash"] = scmle.assurance.ledger.ledger.digest(
                {k: current[k] for k in ("seq", "kind", "body", "prev")}
            )
        Runs.write(path, rows)
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match=message
        ):
            scmle.assurance.ledger.ledger.Ledger.load(path)

    def test_a_claim_confirmed_under_another_hash_is_refused(self):
        explored = Runs.scout(None, None)
        ledger = explored.ledger
        ledger.enroll("baseline", "baseline", "beats the mean", "a" * 64)
        ledger.freeze()
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            match="other than its freeze",
        ):
            ledger.seal(
                {
                    "outcome": "confirmed",
                    "claims": {"baseline": {"sha256": "b" * 64}},
                }
            )
        ledger.seal(
            {
                "outcome": "confirmed",
                "claims": {"baseline": {"sha256": "a" * 64}},
            }
        )


class TestExposure:
    """Promotion evidence comes only from data the candidates have not seen."""

    def test_every_candidate_is_recorded_as_having_seen_x(self, tmp_path):
        explored = Runs.scout(tmp_path / "one", None)
        assert explored.ledger.exposures == [
            {
                "split": "X",
                "fingerprints": [explored.data],
                "candidates": scmle.assurance.ledger.ledger.EVERY,
            }
        ]
        explored.ledger.expose("X", (explored.data,))
        kinds = [r["kind"] for r in explored.ledger.rows]
        assert kinds.count("exposure") == 1

    def test_c_holding_the_exploration_rows_is_refused_before_evidence(
        self, caplog
    ):
        features, target = build()
        explored = Runs.scout(None, None)
        source = locate(features, target)
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(errors.LeakageError, match="already seen"),
        ):
            governed.finalise(explored, source=source)
        ledger = explored.ledger
        assert ledger.confirmation is None
        assert ledger.refusals[-1]["split"] == "C"
        assert ledger.rows[-1]["kind"] == "refusal"
        assert source.log.entries[-1]["event"] == "denied"
        assert "refused opening C" in caplog.text
        ledger.verify()

    def test_rows_recorded_as_seen_keep_c_sealed(self):
        cfeatures, ctarget = build(rows=400, seed=9)
        source = locate(cfeatures, ctarget)
        explored = Runs.scout(None, None)
        ids = sorted(source.ids)
        explored.ledger.expose(
            "C", (scmle.assurance.ledger.ledger.digest({"ids": ids}),)
        )
        with pytest.raises(errors.LeakageError, match="already seen"):
            governed.finalise(explored, source=source)
        assert not source.opened

    def test_unseen_rows_give_the_evidence(self):
        cfeatures, ctarget = build(rows=400, seed=9)
        explored = Runs.scout(None, None)
        run = governed.finalise(explored, source=locate(cfeatures, ctarget))
        assert run.confirmation.outcome == confirm.CONFIRMED
        assert explored.ledger.refusals == []

    def test_an_exposure_of_an_unknown_candidate_is_refused(self):
        explored = Runs.scout(None, None)
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            match="unknown candidates",
        ):
            explored.ledger.expose("X", ("p",), ("h999999",))


class TestSecondOpening:
    """A second opening of `C` is refused, logged and recorded."""

    def test_the_refusal_follows_the_confirmation_in_the_chain(
        self, tmp_path, caplog
    ):
        cfeatures, ctarget = build(rows=400, seed=9)
        source = locate(cfeatures, ctarget)
        run = tmp_path / "one"
        explored = Runs.scout(run, tmp_path)
        first = governed.finalise(explored, source=source)
        ledger = explored.ledger
        sealed = ledger.sealed
        assert sealed == first.confirmation.ledger_head == ledger.head
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(errors.LeakageError, match="already used"),
        ):
            confirm.confirm(ledger, source, alpha_confirm=Fraction(1, 20))
        assert ledger.rows[-1]["kind"] == "refusal"
        assert ledger.refusals == [
            {
                "split": "C",
                "reason": "the confirmation set was already used for the "
                "confirmation",
            }
        ]
        assert ledger.sealed == sealed != ledger.head
        assert source.log.entries[-1]["event"] == "denied"
        assert "refused opening C" in caplog.text
        reloaded = scmle.assurance.ledger.ledger.Ledger.load(
            run / scmle.assurance.ledger.ledger.FILE_NAME,
            expected_head=ledger.head,
        )
        assert reloaded.refusals == ledger.refusals
        assert reloaded.anchor is None
        assert ledger.anchor.read()["head"] == ledger.head

    def test_only_a_refusal_may_follow_the_confirmation(self):
        explored = Runs.scout(None, None)
        ledger = explored.ledger
        ledger.freeze()
        ledger.seal({"outcome": "confirmed"})
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="no row may follow"
        ):
            ledger.expose("C", ("p",))
        ledger.refuse("C", "a second opening")
        ledger.verify()


class TestReuse:
    """C1 reuse_exhausted: a charter field sets the Thresholdout limits."""

    def test_the_limits_round_trip_and_stay_out_of_an_unset_budget(self):
        plain = budget.Alpha.create(0.05, 0.1)
        assert "reuse" not in plain.to_dict()
        assert budget.Alpha.from_dict(plain.to_dict()) == plain
        limited = budget.Alpha.create(0.05, 0.1, reuse=budget.Reuse(3, 2))
        assert limited.to_dict()["reuse"] == {"queries": 3, "budget": 2}
        assert budget.Alpha.from_dict(limited.to_dict()) == limited
        charter = make_charter(budget=limited)
        assert type(charter).from_dict(charter.to_dict()) == charter
        assert make_charter().digest != charter.digest

    @pytest.mark.parametrize(
        ("queries", "spent"), [(0, 1), (1, 0), (1, 2), (True, 1)]
    )
    def test_invalid_limits_are_refused(self, queries, spent):
        with pytest.raises(ValueError):
            budget.Reuse(queries, spent)

    def test_a_charter_run_past_its_answers_is_blocked_by_the_gate(
        self, tmp_path
    ):
        limits = budget.Reuse(queries=1, budget=1)
        charter = make_charter(
            budget=budget.Alpha.create(0.05, 0.1, reuse=limits)
        )
        features, target = build()
        explored = governed.scout(
            charter=charter,
            features=features,
            target=target,
            classification=False,
            run_dir=tmp_path / "one",
            policy=confirm.THRESHOLDOUT,
            registry=tmp_path,
        )
        session = governed.replication(explored, features, target)
        assert (session.queries, session.budget) == (1, 1)
        holdout = thresholdout.minimum(queries=1, budget=1)
        cfeatures, ctarget = build(rows=max(400, holdout + holdout % 2), seed=9)
        run = governed.finalise(
            explored,
            source=locate(cfeatures, ctarget),
            policy=confirm.THRESHOLDOUT,
            reuse=session,
            registry=tmp_path,
        )
        survivors = {h.spec.column for h in run.ledger.survivors()}
        assert len(survivors) >= 2
        status = run.confirmation.registered["thresholdout"]["status"]
        assert status == thresholdout.EXHAUSTED
        document = run.confirmation.documents[thresholdout.DOCUMENT]
        assert document["asked"] == 1
        assert "gave its 1 answers" in document["findings"]["stopped"]
