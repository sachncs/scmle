"""Pins for reconciliation behaviours the main suite left unchecked."""

import pytest

from scmle.assurance.admissibility import reconciliation
from scmle.assurance.detectors import certificates
from scmle.contracts import qualification


class TestAdmissibilityReconciliationMutants:
    """The admissibility reconciliation mutants tests."""

    @staticmethod
    def explanation(amount=-100.0, attestor="j.doe", detail="cut-off"):
        return reconciliation.Explanation(
            mechanism=reconciliation.Mechanism.FILTER,
            detail=detail,
            amount=amount,
            attestor=attestor,
        )

    @staticmethod
    def make_item(extract=900.0, source=1000.0, explanations=(), name="rows"):
        return reconciliation.Item(
            name=name,
            extract=extract,
            source=source,
            origin="finance ledger",
            explanations=explanations,
        )

    def test_constants_and_mechanism_values_are_the_filed_names(self):
        assert reconciliation.DETECTOR_ID == "f4-reconciliation"
        assert reconciliation.DEFECT_TYPE == "unexplained_gap"
        assert reconciliation.FORMAT_VERSION == 3
        assert [m.value for m in reconciliation.Mechanism] == [
            "filter",
            "late_arrival",
            "dedupe",
        ]
        assert [s.value for s in reconciliation.Status] == [
            "matched",
            "explained",
            "unexplained",
        ]

    def test_explanation_round_trips_and_names_each_rejected_field(self):
        original = self.explanation()
        record = original.encode()
        assert record == {
            "mechanism": "filter",
            "detail": "cut-off",
            "amount": -100.0,
            "attestor": "j.doe",
        }
        assert reconciliation.Explanation.decode(record) == original
        with pytest.raises(
            ValueError, match=r"^mechanism must be a Mechanism$"
        ):
            reconciliation.Explanation(
                mechanism="filter", detail="d", amount=1.0
            )
        with pytest.raises(ValueError, match=r"^detail must not be empty$"):
            self.explanation(detail="  ")
        with pytest.raises(ValueError, match=r"^attestor must not be empty$"):
            self.explanation(attestor=" ")
        with pytest.raises(
            ValueError, match=r"^amount must be a finite number$"
        ):
            self.explanation(amount=float("nan"))
        assert self.explanation(attestor=None).attestor is None

    def test_explanation_from_dict_rejects_unknown_and_missing_fields(self):
        record = self.explanation().encode()
        with pytest.raises(ValueError, match="unexpected field"):
            reconciliation.Explanation.decode({**record, "extra": 1})
        del record["detail"]
        with pytest.raises(ValueError, match="missing field"):
            reconciliation.Explanation.decode(record)
        with pytest.raises(ValueError):
            reconciliation.Explanation.decode(
                {**self.explanation().encode(), "mechanism": "magic"}
            )

    def test_item_names_the_field_it_rejects(self):
        with pytest.raises(ValueError, match=r"^name must not be empty$"):
            reconciliation.Item(name=" ", extract=1.0, source=1.0, origin="s")
        with pytest.raises(
            ValueError, match=r"^source_name must not be empty$"
        ):
            reconciliation.Item(name="n", extract=1.0, source=1.0, origin=" ")
        with pytest.raises(
            ValueError, match=r"^extract must be a finite number$"
        ):
            reconciliation.Item(
                name="n", extract=float("inf"), source=1.0, origin="s"
            )
        with pytest.raises(
            ValueError, match=r"^source must be a finite number$"
        ):
            reconciliation.Item(
                name="n", extract=1.0, source=float("nan"), origin="s"
            )
        with pytest.raises(
            ValueError, match=r"^source must be non-zero to form a gap ratio$"
        ):
            reconciliation.Item(name="n", extract=1.0, source=0.0, origin="s")
        with pytest.raises(ValueError, match="explanations must be a tuple"):
            reconciliation.Item(
                name="n",
                extract=1.0,
                source=1.0,
                origin="s",
                explanations=[self.explanation()],
            )
        assert (
            reconciliation.Item(
                name="n", extract=0.0, source=-2.0, origin="s"
            ).gap
            == 1.0
        )

    def test_an_explained_verdict_serialises_every_field(self):
        item = self.make_item(explanations=(self.explanation(),))
        verdict = item.settle(0.0)
        assert verdict.encode() == {
            "name": "rows",
            "extract": 900.0,
            "source": 1000.0,
            "source_name": "finance ledger",
            "gap": pytest.approx(0.1),
            "residual": 0.0,
            "status": "explained",
            "tier": "attested",
            "explanations": [self.explanation().encode()],
        }

    def test_the_check_records_the_statistic_interval_and_seed(self):
        item = self.make_item(explanations=(self.explanation(-40.0),))
        verdict = item.settle(
            0.02,
            certificates.Authority.GATING,
            qualification.Subset.ALL,
            (3, "x", 4),
        )
        check = verdict.check
        assert check.identifier == "reconciliation.rows"
        assert check.null == (
            "the extract equals finance ledger within 0.02, or a named "
            "mechanism explains the gap"
        )
        assert check.statistic == pytest.approx(0.1)
        assert check.effect == pytest.approx(0.1)
        assert check.p_value is None
        assert check.n == 1
        assert check.interval == (pytest.approx(0.06), pytest.approx(0.1))
        assert check.seeds == (3, "x", 4)
        assert check.decision is qualification.Decision.BLOCK
        assert verdict.residual == pytest.approx(0.06)

    def test_the_interval_is_ordered_when_the_residual_exceeds_the_gap(self):
        item = self.make_item(explanations=(self.explanation(+100.0),))
        verdict = item.settle(0.0)
        low, high = verdict.check.interval
        assert low == pytest.approx(0.1)
        assert high == pytest.approx(0.2)

    def test_default_arguments_describe_and_record_a_zero_seed(self):
        verdict = self.make_item().settle()
        assert verdict.check.seeds == (0, "f4-reconciliation", 0)
        assert verdict.check.subset is qualification.Subset.ALL
        assert verdict.check.decision is qualification.Decision.WARN

    def test_an_explanation_must_close_the_gap_within_the_tolerance(self):
        partial = self.make_item(explanations=(self.explanation(-60.0),))
        assert partial.settle(0.039).status is reconciliation.Status.UNEXPLAINED
        assert partial.settle(0.0405).status is reconciliation.Status.EXPLAINED
        boundary = self.make_item(explanations=(self.explanation(-50.0),))
        assert boundary.settle(0.05).status is reconciliation.Status.EXPLAINED

    def test_amounts_are_summed_and_every_attester_is_required(self):
        two = self.make_item(
            explanations=(
                self.explanation(-60.0),
                self.explanation(-40.0, None),
            )
        )
        verdict = two.settle()
        assert verdict.status is reconciliation.Status.EXPLAINED
        assert verdict.residual == 0.0
        assert verdict.tier is qualification.Tier.UNVERIFIED
        attested = self.make_item(
            explanations=(self.explanation(-60.0), self.explanation(-40.0, "a"))
        )
        assert attested.settle().tier is qualification.Tier.ATTESTED

    def test_an_unexplained_gap_is_unverified_and_blocks_only_when_gating(self):
        verdict = self.make_item().settle(0.0, certificates.Authority.GATING)
        assert verdict.tier is qualification.Tier.UNVERIFIED
        assert verdict.check.decision is qualification.Decision.BLOCK
        matched = self.make_item(1000.0).settle(
            0.0, certificates.Authority.GATING
        )
        assert matched.check.decision is qualification.Decision.PASS
        assert matched.tier is qualification.Tier.ATTESTED

    def test_tolerance_must_be_a_probability(self):
        with pytest.raises(
            ValueError, match=r"^tolerance must be within \[0, 1\]$"
        ):
            self.make_item().settle(1.5)
        with pytest.raises(
            ValueError, match=r"^tolerance must be within \[0, 1\]$"
        ):
            self.make_item().settle(-0.1)
        assert self.make_item().settle(1.0).status is (
            reconciliation.Status.MATCHED
        )

    def test_reconcile_numbers_the_seed_paths_and_reports_the_document(self):
        items = [self.make_item(name="a"), self.make_item(1000.0, name="b")]
        result = reconciliation.Reconciliation.reconcile(
            items, 0.05, certificates.Authority.GATING, qualification.Subset.ALL
        )
        assert [c.seeds for c in result.checks] == [
            (0, "f4-reconciliation", 0),
            (0, "f4-reconciliation", 1),
        ]
        assert result.passed is False
        document = result.encode()
        assert document["format_version"] == 3
        assert document["tolerance"] == 0.05
        assert document["passed"] is False
        assert [r["name"] for r in document["results"]] == ["a", "b"]
        assert [c.decision for c in result.checks] == [
            qualification.Decision.BLOCK,
            qualification.Decision.PASS,
        ]
        ok = reconciliation.Reconciliation.reconcile([self.make_item(1000.0)])
        assert ok.passed is True
        assert ok.encode()["passed"] is True

    def test_reconcile_rejects_empty_and_duplicate_input_with_its_reason(self):
        with pytest.raises(
            ValueError, match=r"^at least one item is required$"
        ):
            reconciliation.Reconciliation.reconcile([])
        with pytest.raises(ValueError, match=r"^item names must be unique$"):
            reconciliation.Reconciliation.reconcile(
                [self.make_item(), self.make_item()]
            )
