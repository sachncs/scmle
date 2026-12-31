"""Field provenance, as-of rules, attestations and tiers."""

import datetime
import json

import pytest

from scmle.assurance.admissibility import provenance
from scmle.contracts.qualification import Tier

DAY = datetime.date(2026, 6, 15)


class AdmissibilityProvenance:
    """Fixtures and helpers the admissibility provenance tests share."""

    @staticmethod
    def attestation(date="2026-01-01", expires="2026-12-31", **kw):
        fields = {
            "attestor": "j.doe",
            "role": "data owner",
            "statement": "written at event time, never overwritten",
            "evidence": "DDL table orders_v3, ticket DATA-42",
            "date": date,
            "scope": "a" * 64,
            "expires": expires,
        }
        fields.update(kw)
        return provenance.Attestation(**fields)

    @staticmethod
    def make_field(
        name="f",
        lead=3600.0,
        source=provenance.Provenance.ATTESTED,
        serving=provenance.Availability.YES,
        att="default",
        log=None,
        kind=provenance.Cutoff.LAG,
    ):
        if source is provenance.Provenance.NONE:
            as_of = provenance.Lead.unknown()
        else:
            as_of = provenance.Lead(kind=kind, seconds=lead)
        if att == "default":
            att = (
                AdmissibilityProvenance.attestation()
                if source is provenance.Provenance.ATTESTED
                else None
            )
        if source is provenance.Provenance.LOG and log is None:
            log = provenance.Reconstruction(
                rows=100, mismatched=0, tolerance=0.0
            )
        return provenance.Pedigree(
            name=name,
            origin=provenance.Origin.INSTRUMENT,
            writer="sensor",
            stamp=provenance.Stamp.EVENT_TIME,
            overwritten=provenance.Overwritten.NEVER,
            definitions=("2025-01-01 created",),
            lead=as_of,
            provenance=source,
            availability=serving,
            attestation=att,
            reconstruction=log,
        )


class TestAdmissibilityProvenance:
    """The admissibility provenance tests."""

    def test_undeclared_field_is_unverified_with_everything_unknown(self):
        # Enforces website/src/pages/docs/qualification.astro:43.
        record = provenance.Pedigree.undeclared("x")
        assert record.tier() is Tier.UNVERIFIED
        assert record.lead == provenance.Lead.unknown()
        assert record.availability is provenance.Availability.UNKNOWN

    def test_attested_field_is_attested_not_confirmed(self):
        # Enforces website/src/pages/docs/qualification.astro:91.
        assert AdmissibilityProvenance.make_field().tier(DAY) is Tier.ATTESTED

    def test_log_field_with_a_passing_check_is_confirmed(self):
        record = AdmissibilityProvenance.make_field(
            source=provenance.Provenance.LOG, kind=provenance.Cutoff.TIMESTAMP
        )
        assert record.tier() is Tier.CONFIRMED

    def test_log_field_with_a_failing_check_and_no_attestation_is_unverified(
        self,
    ):
        log = provenance.Reconstruction(rows=100, mismatched=5, tolerance=0.0)
        record = AdmissibilityProvenance.make_field(
            source=provenance.Provenance.LOG, log=log, att=None
        )
        assert record.tier() is Tier.UNVERIFIED

    def test_failing_log_with_an_attestation_falls_back_to_attested(self):
        log = provenance.Reconstruction(rows=100, mismatched=5, tolerance=0.0)
        record = AdmissibilityProvenance.make_field(
            source=provenance.Provenance.LOG,
            log=log,
            att=AdmissibilityProvenance.attestation(),
        )
        assert record.tier(DAY) is Tier.ATTESTED

    def test_expired_attestation_is_unverified(self):
        record = AdmissibilityProvenance.make_field(
            att=AdmissibilityProvenance.attestation(expires="2026-06-14")
        )
        assert record.tier(DAY) is Tier.UNVERIFIED
        assert record.tier(None) is Tier.ATTESTED  # expiry test is skipped

    def test_attestation_validity_is_inclusive_at_both_ends(self):
        a = AdmissibilityProvenance.attestation(
            date="2026-06-15", expires="2026-06-20"
        )
        assert a.effective(datetime.date(2026, 6, 15))
        assert a.effective(datetime.date(2026, 6, 20))
        assert not a.effective(datetime.date(2026, 6, 14))
        assert not a.effective(datetime.date(2026, 6, 21))

    def test_attestation_needs_named_evidence_and_ordered_dates(self):
        with pytest.raises(ValueError, match="evidence"):
            AdmissibilityProvenance.attestation(evidence=" ")
        with pytest.raises(ValueError, match="attestor"):
            AdmissibilityProvenance.attestation(attestor="")
        with pytest.raises(ValueError, match="expires"):
            AdmissibilityProvenance.attestation(
                date="2026-02-01", expires="2026-01-31"
            )
        with pytest.raises(ValueError, match="ISO date"):
            AdmissibilityProvenance.attestation(date="June 1")
        AdmissibilityProvenance.attestation(
            date="2026-02-01", expires="2026-02-01"
        )  # equal is fine

    def test_as_of_rule_consistency(self):
        with pytest.raises(ValueError, match="no lead"):
            provenance.Lead(kind=provenance.Cutoff.UNKNOWN, seconds=1.0)
        with pytest.raises(ValueError, match="needs seconds"):
            provenance.Lead(kind=provenance.Cutoff.LAG, seconds=None)
        with pytest.raises(ValueError):
            provenance.Lead(kind=provenance.Cutoff.LAG, seconds=float("nan"))
        assert provenance.Lead(kind=provenance.Cutoff.LAG, seconds=-5.0).given
        assert not provenance.Lead.unknown().given

    def test_source_and_rule_must_agree(self):
        with pytest.raises(ValueError, match="needs a source"):
            provenance.Pedigree(
                name="f",
                origin=provenance.Origin.MANUAL,
                writer="w",
                stamp=provenance.Stamp.UNKNOWN,
                overwritten=provenance.Overwritten.UNKNOWN,
                definitions=(),
                lead=provenance.Lead(kind=provenance.Cutoff.LAG, seconds=1.0),
                provenance=provenance.Provenance.NONE,
                availability=provenance.Availability.YES,
            )
        with pytest.raises(ValueError, match="cannot have a source"):
            provenance.Pedigree(
                name="f",
                origin=provenance.Origin.MANUAL,
                writer="w",
                stamp=provenance.Stamp.UNKNOWN,
                overwritten=provenance.Overwritten.UNKNOWN,
                definitions=(),
                lead=provenance.Lead.unknown(),
                provenance=provenance.Provenance.LOG,
                availability=provenance.Availability.YES,
            )
        with pytest.raises(ValueError, match="needs an attestation"):
            AdmissibilityProvenance.make_field(att=None)
        with pytest.raises(ValueError, match="needs a reconstruction"):
            provenance.Pedigree(
                name="f",
                origin=provenance.Origin.MANUAL,
                writer="w",
                stamp=provenance.Stamp.UNKNOWN,
                overwritten=provenance.Overwritten.UNKNOWN,
                definitions=(),
                lead=provenance.Lead(
                    kind=provenance.Cutoff.TIMESTAMP, seconds=1.0
                ),
                provenance=provenance.Provenance.LOG,
                availability=provenance.Availability.YES,
            )

    def test_log_check_passes_at_the_tolerance_and_fails_above_it(self):
        assert provenance.Reconstruction(
            rows=100, mismatched=5, tolerance=0.05
        ).passed
        assert not provenance.Reconstruction(
            rows=100, mismatched=6, tolerance=0.05
        ).passed
        assert provenance.Reconstruction(
            rows=100, mismatched=0, tolerance=0.0
        ).passed
        assert not provenance.Reconstruction(
            rows=100, mismatched=1, tolerance=0.0
        ).passed
        assert provenance.Reconstruction(
            rows=200, mismatched=3, tolerance=0.0
        ).rate == pytest.approx(0.015)
        with pytest.raises(ValueError):
            provenance.Reconstruction(rows=10, mismatched=11, tolerance=0.0)
        with pytest.raises(ValueError):
            provenance.Reconstruction(rows=0, mismatched=0, tolerance=0.0)
        with pytest.raises(ValueError):
            provenance.Reconstruction(rows=10, mismatched=1, tolerance=1.5)

    def test_records_round_trip_through_json(self):
        records = [
            AdmissibilityProvenance.make_field("a"),
            AdmissibilityProvenance.make_field(
                "b",
                source=provenance.Provenance.LOG,
                kind=provenance.Cutoff.TIMESTAMP,
            ),
            provenance.Pedigree.undeclared("c"),
        ]
        table = provenance.Dictionary(fields=tuple(records))
        again = provenance.Dictionary.decode(
            json.loads(json.dumps(table.encode()))
        )
        assert again == table
        assert again.digest() == table.digest()

    def test_digest_changes_with_any_edit(self):
        base = provenance.Dictionary(
            fields=(AdmissibilityProvenance.make_field("a", lead=3600.0),)
        )
        other = provenance.Dictionary(
            fields=(AdmissibilityProvenance.make_field("a", lead=3601.0),)
        )
        assert base.digest() != other.digest()

    def test_from_dict_rejects_unknown_versions_and_fields(self):
        table = provenance.Dictionary(
            fields=(AdmissibilityProvenance.make_field("a"),)
        ).encode()
        with pytest.raises(
            ValueError, match="schema version 9; this build reads only"
        ):
            provenance.Dictionary.decode({**table, "schema_version": 9})
        with pytest.raises(ValueError, match="no schema_version"):
            provenance.Dictionary.decode({"fields": table["fields"]})
        with pytest.raises(ValueError, match="unexpected"):
            provenance.Dictionary.decode({**table, "extra": 1})
        record = dict(table["fields"][0])
        record["surprise"] = 1
        with pytest.raises(ValueError, match="unexpected"):
            provenance.Pedigree.decode(record)

    def test_covering_adds_unverified_records_for_undeclared_columns(self):
        declared = [AdmissibilityProvenance.make_field("b")]
        table = provenance.Dictionary.covering(["a", "b", "c"], declared)
        assert [f.name for f in table.fields] == ["a", "b", "c"]
        tiers = table.tiers(DAY)
        assert tiers == {
            "a": Tier.UNVERIFIED,
            "b": Tier.ATTESTED,
            "c": Tier.UNVERIFIED,
        }
        with pytest.raises(ValueError, match="not in the data"):
            provenance.Dictionary.covering(
                ["a"], [AdmissibilityProvenance.make_field("zzz")]
            )
        with pytest.raises(ValueError, match="unique"):
            provenance.Dictionary.covering(
                ["b"],
                [
                    AdmissibilityProvenance.make_field("b"),
                    AdmissibilityProvenance.make_field("b"),
                ],
            )
        with pytest.raises(KeyError):
            table.get("nope")
        assert table.get("b").name == "b"

    def test_table_rejects_duplicate_names(self):
        with pytest.raises(ValueError, match="unique"):
            provenance.Dictionary(
                fields=(
                    AdmissibilityProvenance.make_field("a"),
                    AdmissibilityProvenance.make_field("a"),
                )
            )

    def test_no_field_is_confirmed_without_a_log(self):
        # Enforces website/src/pages/docs/qualification.astro:91.
        for source in (
            provenance.Provenance.ATTESTED,
            provenance.Provenance.NONE,
        ):
            assert (
                AdmissibilityProvenance.make_field(source=source).tier(DAY)
                is not Tier.CONFIRMED
            )

    def test_a_table_without_fields_is_a_value_error(self):
        with pytest.raises(ValueError, match="fields"):
            provenance.Dictionary.decode({"schema_version": 2})

    @pytest.mark.parametrize("value", [None, 5, ["x"]])
    def test_an_attestation_text_field_that_is_not_text_is_a_value_error(
        self, value
    ):
        with pytest.raises(ValueError, match="role"):
            AdmissibilityProvenance.attestation(role=value)
