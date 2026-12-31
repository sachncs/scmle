"""Reconciliation gate: every gap needs a named, quantified explanation."""

import pytest

from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.contracts.qualification import Decision
from scmle.contracts.qualification import Tier


class TestAdmissibilityReconciliation:
    """The admissibility reconciliation tests."""

    @staticmethod
    def item(extract, source=1000.0, explanations=(), name="rows"):
        return reconciliation.Item(
            name=name,
            extract=extract,
            source=source,
            origin="finance ledger",
            explanations=explanations,
        )

    def test_gap_is_the_relative_absolute_difference(self):
        assert self.item(950.0).gap == pytest.approx(0.05)
        assert self.item(1050.0).gap == pytest.approx(0.05)
        assert self.item(500.0, 2000.0).gap == pytest.approx(0.75)
        assert self.item(-90.0, -100.0).gap == pytest.approx(
            0.1
        )  # |source| in divisor

    def test_an_exact_match_passes_without_an_explanation(self):
        result = self.item(1000.0).settle()
        assert result.status is reconciliation.Status.MATCHED
        assert result.tier is Tier.ATTESTED
        assert result.check.decision is Decision.PASS

    def test_a_gap_exactly_at_the_tolerance_matches_and_above_it_does_not(self):
        assert (
            self.item(950.0).settle(0.05).status
            is reconciliation.Status.MATCHED
        )
        over = self.item(949.9).settle(0.05, certificates.Authority.GATING)
        assert over.status is reconciliation.Status.UNEXPLAINED
        assert over.check.decision is Decision.BLOCK

    def test_an_unexplained_gap_fails_the_gate_and_blocks_when_certified(self):
        result = self.item(900.0).settle(gate=certificates.Authority.GATING)
        assert result.status is reconciliation.Status.UNEXPLAINED
        assert result.check.decision is Decision.BLOCK
        assert result.tier is Tier.UNVERIFIED
        # not certified: described, never blocking
        soft = self.item(900.0).settle()
        assert soft.check.decision is Decision.WARN

    def test_an_explained_gap_passes_with_the_explanation_recorded(self):
        why = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="test accounts removed",
            amount=-100.0,
            attestor="j.doe",
        )
        result = self.item(900.0, explanations=(why,)).settle(
            gate=certificates.Authority.GATING
        )
        assert result.status is reconciliation.Status.EXPLAINED
        assert result.residual == pytest.approx(0.0)
        assert result.tier is Tier.ATTESTED
        assert result.check.decision is Decision.PASS
        assert result.encode()["explanations"][0]["mechanism"] == "filter"

    def test_an_explanation_must_cover_the_gap_within_the_tolerance(self):
        partial = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.DEDUPE,
            detail="duplicate orders",
            amount=-60.0,
        )
        result = self.item(900.0, explanations=(partial,)).settle(
            gate=certificates.Authority.GATING
        )
        assert result.status is reconciliation.Status.UNEXPLAINED
        assert result.residual == pytest.approx(0.04)
        lenient = self.item(900.0, explanations=(partial,)).settle(0.04)
        assert (
            lenient.status is reconciliation.Status.EXPLAINED
        )  # residual == tolerance

    def test_several_mechanisms_add_up_with_their_signs(self):
        late = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.LATE_ARRIVAL,
            detail="batch after cutoff",
            amount=-70.0,
        )
        dup = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.DEDUPE,
            detail="double posted",
            amount=20.0,
        )
        filt = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="voided",
            amount=-50.0,
        )
        result = self.item(900.0, explanations=(late, dup, filt)).settle()
        assert result.status is reconciliation.Status.EXPLAINED
        # sum of amounts is -100, the observed difference
        over = self.item(900.0, explanations=(late, filt)).settle()
        assert over.status is reconciliation.Status.UNEXPLAINED

    def test_an_explanation_that_overshoots_is_not_accepted(self):
        big = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="everything",
            amount=-400.0,
        )
        assert (
            self.item(900.0, explanations=(big,)).settle().status
            is reconciliation.Status.UNEXPLAINED
        )

    def test_unattested_explanations_leave_the_tier_unverified(self):
        why = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="voided",
            amount=-100.0,
        )
        result = self.item(900.0, explanations=(why,)).settle()
        assert result.status is reconciliation.Status.EXPLAINED
        assert result.tier is Tier.UNVERIFIED

    def test_inputs_are_validated(self):
        with pytest.raises(ValueError, match="non-zero"):
            reconciliation.Item(name="n", extract=1.0, source=0.0, origin="s")
        with pytest.raises(ValueError, match="source_name"):
            reconciliation.Item(name="n", extract=1.0, source=1.0, origin=" ")
        with pytest.raises(ValueError):
            reconciliation.Item(
                name="n", extract=float("nan"), source=1.0, origin="s"
            )
        with pytest.raises(ValueError, match="detail"):
            reconciliation.Explanation(
                mechanism=reconciliation.Mechanism.FILTER,
                detail=" ",
                amount=1.0,
            )
        with pytest.raises(ValueError, match="Mechanism"):
            reconciliation.Explanation(
                mechanism="filter", detail="x", amount=1.0
            )  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            self.item(1.0).settle(1.5)
        with pytest.raises(ValueError, match="at least one"):
            reconciliation.Reconciliation.reconcile([])
        with pytest.raises(ValueError, match="unique"):
            reconciliation.Reconciliation.reconcile(
                [self.item(1000.0), self.item(1000.0)]
            )

    def test_the_dataset_gate_fails_on_any_unexplained_item(self):
        why = reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail="voided",
            amount=-100.0,
            attestor="j.doe",
        )
        good = reconciliation.Reconciliation.reconcile(
            [
                self.item(1000.0, name="a"),
                self.item(900.0, explanations=(why,), name="b"),
            ]
        )
        assert good.passed
        bad = reconciliation.Reconciliation.reconcile(
            [self.item(1000.0, name="a"), self.item(800.0, name="b")]
        )
        assert not bad.passed
        assert bad.encode()["passed"] is False
        assert len(bad.checks) == 2
        assert {c.seeds[2] for c in bad.checks} == {0, 1}
