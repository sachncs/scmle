"""The single confirmation: order, gate, unlock-once and failure policy."""

from fractions import Fraction
import json

import numpy
import pandas
import pytest

from scmle.assurance.custody import sealed
from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.data.splitting.splitters import lockbox

ALPHA = Fraction(1, 20)
SIGNAL = ("s1", "s2", "s3")


class LedgerConfirm:
    """Fixtures and helpers the ledger confirm tests share."""

    @staticmethod
    def world(rows, seed, effect=0.6):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {f"n{i}": rng.normal(size=rows) for i in range(9)}
            | {name: rng.normal(size=rows) for name in SIGNAL}
        )
        target = sum(effect * features[name] for name in SIGNAL) + rng.normal(
            size=rows
        )
        return features, pandas.Series(target, name="y")

    @staticmethod
    def passing_control(observed=6):
        return controls.Control.summarize(
            "permuted_target", "strata", observed, (0,) * 20
        )

    @staticmethod
    def explored(
        tmp_path=None, effect=0.6, control=True, rule=online_fdr.ELOND
    ):
        x, y = LedgerConfirm.world(600, 1, effect)
        config = online_fdr.Settings(rule=rule, alpha=Fraction(1, 10))
        path = (
            None if tmp_path is None else tmp_path / "hypothesis_ledger.jsonl"
        )
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            config=config,
            alpha=ALPHA,
            seed=3,
        )
        plan = explore.Plan.hypothesize(x, explore.NUMERIC)
        plan.explore(ledger, x, y)
        if control:
            ledger.negatives(LedgerConfirm.passing_control().encode())
        return ledger

    @staticmethod
    def source_with(features, target, ids=None):
        log = sealed.Journal()
        locked = lockbox.Resident(
            features, target, tuple(ids or range(len(target)))
        )
        return sealed.Locker("C", locked, log)

    @staticmethod
    def c_rows(effect=0.6, seed=2):
        return LedgerConfirm.world(500, seed, effect)


class TestLedgerConfirm:
    """The ledger confirm tests."""

    def test_the_full_flow_confirms_true_effects_and_only_those(self):
        # Enforces website/src/pages/docs/qualification.astro:85.
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        assert result.outcome == confirm.CONFIRMED
        confirmed = {c.identifier for c in result.confirmed}
        names = {ledger.hypotheses[i].spec.column: i for i in ledger.hypotheses}
        assert {names[s] for s in SIGNAL} == confirmed
        assert source.opened
        for check in result.checks:
            assert check.subset is qualification.Subset.CONFIRMATION
        for claim in result.confirmed:
            assert claim.tier is qualification.Tier.CONFIRMED
            assert claim.adjusted_p_value is not None
            assert any(
                "independent of rows of X" in a for a in claim.assumptions
            )
            assert claim.checks == (
                f"{claim.identifier}:X",
                f"{claim.identifier}:C",
            )

    def test_by_is_the_default_and_the_statistics_are_those_on_c(self):
        ledger = LedgerConfirm.explored()
        features, target = LedgerConfirm.c_rows()
        result = confirm.Opening.confirm(
            ledger, LedgerConfirm.source_with(features, target), alpha=ALPHA
        )
        assert result.rule == "by"
        expected = {}
        for check in result.checks:
            hid = check.identifier.split(":")[0]
            column = ledger.hypotheses[hid].spec.column
            expected[hid] = (
                bivariate.Spearman()
                .calculate(features[column].to_numpy(), target.to_numpy())
                .p
            )
            assert check.p_value == expected[hid]
        survivors = [ledger.hypotheses[i] for i in ledger.remaining.hypotheses]
        assert len(survivors) == len(result.claims)

    def test_selection_is_frozen_and_logged_before_c_opens(self):
        # Enforces website/src/pages/docs/qualification.astro:85.
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        events = [e["event"] for e in source.log.entries]
        assert events == [
            "sealed",
            "selection_frozen",
            "bound",
            "token_issued",
            "open",
        ]
        frozen = source.log.entries[1]["detail"]
        bound = source.log.entries[2]["detail"]
        assert bound["claims_hash"] == ledger.remaining.sha256
        assert bound["ledger_hash"] == frozen["ledger_head"]
        assert frozen["survivors_sha256"] == ledger.remaining.sha256
        survivors_row = next(r for r in ledger.rows if r["kind"] == "survivors")
        assert frozen["ledger_head"] == survivors_row["hash"]
        assert result.head == source.log.entries[-1]["hash"]
        assert result.ledger_head == ledger.head
        source.log.verify()
        ledger.verify()

    def test_a_set_bound_to_another_ledger_state_is_refused(self):
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        source.commit(ledger.freeze().sha256, "0" * 64)
        with pytest.raises(errors.LeakageError):
            confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        assert not source.opened
        assert source.log.entries[-1]["event"] == "denied"

    def test_a_second_confirmation_raises_and_is_logged(self):
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        with pytest.raises(errors.LeakageError, match="already used"):
            confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        last = source.log.entries[-1]
        assert (last["event"], last["actor"]) == ("denied", confirm.ACTOR)
        source.log.verify()

    def test_c_itself_refuses_a_second_open_after_the_stage(self):
        # Enforces website/src/pages/docs/qualification.astro:85.
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        with pytest.raises(errors.LeakageError):
            source.open(source.mint(), actor="exploration")

    def test_unrejected_survivors_stay_unverified_with_their_adjusted_p(self):
        # Enforces website/src/pages/docs/qualification.astro:43.
        ledger = LedgerConfirm.explored(effect=0.6)
        # C has no effect for any feature: nothing should confirm.
        features, target = LedgerConfirm.c_rows(effect=0.0)
        result = confirm.Opening.confirm(
            ledger, LedgerConfirm.source_with(features, target), alpha=ALPHA
        )
        assert result.outcome == confirm.CONFIRMED
        assert result.confirmed == ()
        assert all(
            c.tier is qualification.Tier.UNVERIFIED for c in result.claims
        )
        assert all(c.adjusted_p_value is not None for c in result.claims)

    def test_no_survivors_means_c_is_never_opened(self):
        # Enforces website/src/pages/docs/qualification.astro:85.
        x, y = LedgerConfirm.world(300, 1, effect=0.0)
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="c" * 64,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=Fraction(1, 100)
            ),
            alpha=ALPHA,
            seed=0,
        )
        explore.Plan.hypothesize(x, explore.NUMERIC).explore(ledger, x, y)
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(
            ledger, source, alpha=ALPHA, controlled=False
        )
        assert result.outcome == confirm.NO_SURVIVORS
        assert not source.opened
        assert [e["event"] for e in source.log.entries] == ["sealed"]
        assert result.claims == ()

    def test_a_failed_gate_promotes_nothing_and_leaves_c_closed(self):
        ledger = LedgerConfirm.explored(control=False)
        ledger.negatives(LedgerConfirm.passing_control(observed=0).encode())
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        assert result.outcome == confirm.FLOOR_NOT_EXCEEDED
        assert "do not clearly exceed" in result.reason
        assert not source.opened
        assert result.claims and all(
            c.tier is qualification.Tier.UNVERIFIED for c in result.claims
        )

    def test_a_missing_control_blocks_promotion_unless_waived(self):
        blocked = LedgerConfirm.explored(control=False)
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(blocked, source, alpha=ALPHA)
        assert result.outcome == confirm.NO_CONTROL and not source.opened
        waived = LedgerConfirm.explored(control=False)
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(
            waived, source, alpha=ALPHA, controlled=False
        )
        assert result.outcome == confirm.CONFIRMED and source.opened

    def test_without_a_confirmation_set_claims_are_unverified(self):
        # Enforces website/src/pages/docs/qualification.astro:43.
        ledger = LedgerConfirm.explored()
        result = confirm.Opening.confirm(ledger, None, alpha=ALPHA)
        assert result.outcome == confirm.NO_CONFIRMATION_SET
        assert result.confirmed == ()
        assert all(
            "no confirmation set" in c.assumptions[0] for c in result.claims
        )

    def test_a_crash_after_the_open_follows_the_unconfirmed_policy(self):
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())

        def broken(target):
            raise RuntimeError("encoder exploded")

        result = confirm.Opening.confirm(
            ledger, source, alpha=ALPHA, encode=broken
        )
        assert result.outcome == confirm.PIPELINE_FAILURE
        assert (
            "RuntimeError" in result.reason and "unconfirmed" in result.reason
        )
        assert source.opened  # C is spent
        assert all(
            c.tier is qualification.Tier.UNVERIFIED for c in result.claims
        )
        assert ledger.confirmation["outcome"] == confirm.PIPELINE_FAILURE
        with pytest.raises(errors.LeakageError):
            confirm.Opening.confirm(ledger, source, alpha=ALPHA)

    def test_a_crash_while_opening_is_a_failure_not_an_exception(self):
        ledger = LedgerConfirm.explored()

        class Broken:
            log = sealed.Journal()
            committed = True
            ids = (1, 2, 3)

            def mint(self):
                return "t"

            def open(self, token, actor="x", claims=None, ledger=None):
                raise OSError("vault died")

        result = confirm.Opening.confirm(ledger, Broken(), alpha=ALPHA)
        assert result.outcome == confirm.PIPELINE_FAILURE
        assert "OSError" in result.reason

    def test_thresholdout_without_a_session_is_refused_before_anything_happens(
        self,
    ):
        ledger = LedgerConfirm.explored()
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        with pytest.raises(errors.ConfigError, match="needs a reuse session"):
            confirm.Opening.confirm(
                ledger, source, alpha=ALPHA, policy=confirm.THRESHOLDOUT
            )
        with pytest.raises(errors.ConfigError, match="policy"):
            confirm.Opening.confirm(ledger, source, alpha=ALPHA, policy="retry")
        assert not ledger.frozen and not source.opened

    def test_rules_change_the_family_adjustment(self):
        # Enforces website/src/pages/docs/qualification.astro:85.
        results = {}
        for rule in (
            budget.Correction.BH,
            budget.Correction.BY,
            budget.Correction.HOLM,
        ):
            ledger = LedgerConfirm.explored()
            results[rule] = confirm.Opening.confirm(
                ledger,
                LedgerConfirm.source_with(*LedgerConfirm.c_rows()),
                alpha=ALPHA,
                rule=rule,
            )
            assert results[rule].rule == rule.value
        by = {
            c.identifier: c.adjusted_p_value
            for c in results[budget.Correction.BY].claims
        }
        bh = {
            c.identifier: c.adjusted_p_value
            for c in results[budget.Correction.BH].claims
        }
        assert all(by[i] >= bh[i] for i in by)

    def test_claims_file_round_trips_and_carries_the_hashes(self, tmp_path):
        ledger = LedgerConfirm.explored(tmp_path)
        source = LedgerConfirm.source_with(*LedgerConfirm.c_rows())
        result = confirm.Opening.confirm(ledger, source, alpha=ALPHA)
        path = tmp_path / confirm.CLAIMS_FILE
        result.write(path)
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["outcome"] == confirm.CONFIRMED
        assert record["alpha"] == "1/20"
        assert record["digests"] == {"survivors": ledger.remaining.sha256}
        assert record["heads"]["ledger"] == ledger.head
        assert record["negative_control"]["exceeds"] is True
        assert record["guarantee"].startswith("FDR <=")
        assert [
            qualification.Claim.decode(c) for c in record["claims"]
        ] == list(result.claims)
        assert [
            qualification.Check.decode(c) for c in record["checks"]
        ] == list(result.checks)
        # Tail truncation is caught against the head recorded in the claims file.
        rows = (
            (tmp_path / scmle.assurance.ledger.ledger.FILE_NAME)
            .read_text()
            .splitlines()
        )
        (tmp_path / scmle.assurance.ledger.ledger.FILE_NAME).write_text(
            "\n".join(rows[:-1]) + "\n"
        )
        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="head"
        ):
            scmle.assurance.ledger.ledger.Ledger.load(
                tmp_path / scmle.assurance.ledger.ledger.FILE_NAME,
                expected_head=record["heads"]["ledger"],
            )

    def test_confirmation_with_class_labels_uses_the_exploration_coding(self):
        y = LedgerConfirm.world(400, 1)[1]
        labels = pandas.Series(numpy.where(y > y.median(), "yes", "no"))
        codes = explore.Target(values=labels, classification=True).vectorize()
        assert set(codes.unique()) == {0.0, 1.0}
        assert float(codes[labels == "yes"].iloc[0]) == 1.0  # sorted: no < yes
        flipped = explore.Target(values=labels, classification=True).vectorize(
            classes=("yes", "no")
        )
        assert float(flipped[labels == "yes"].iloc[0]) == 0.0
        with pytest.raises(ValueError, match="numeric"):
            explore.Target(
                values=pandas.Series(["a", "b"]), classification=False
            ).vectorize()
        assert confirm.Verification.encode(labels).tolist() == codes.tolist()
