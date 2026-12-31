"""Per-column attestations that override a certified leakage block."""

import datetime
import json

import numpy
import pandas
import pytest

from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import provenance
from scmle.assurance.admissibility import qualify
from scmle.assurance.admissibility import rules
from scmle.assurance.admissibility.screen import report
from scmle.assurance.detectors import certificates
from scmle.contracts import qualification

SCOPE = "charter-hash-1"
TODAY = datetime.date(2026, 6, 1)


class AdmissibilityAttestations:
    """Fixtures and helpers the admissibility attestations tests share."""

    @staticmethod
    def attest(
        column="copy", scope=SCOPE, date="2026-01-01", expires="2026-12-31"
    ):
        return attestations.Affidavit(
            column=column,
            attestation=provenance.Attestation(
                attestor="A. Owner",
                role="data owner",
                statement="recorded before the moment",
                evidence="ticket DATA-1",
                date=date,
                scope=scope,
                expires=expires,
            ),
            seconds=3600.0,
        )


class TestAdmissibilityAttestations:
    """The admissibility attestations tests."""

    @staticmethod
    def table(rows=500, seed=0):
        rng = numpy.random.default_rng(seed)
        a = rng.normal(size=rows)
        y = pandas.Series((a + rng.normal(size=rows) > 0).astype(int), name="y")
        return pandas.DataFrame({"a": a, "copy": y.to_numpy() * 1.0}), y

    @staticmethod
    def run_with(items):
        features, target = TestAdmissibilityAttestations.table()
        return qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            attestations=items,
            scope=SCOPE,
            today=TODAY,
        )

    def test_without_an_attestation_the_certified_suspect_is_blocked(self):
        assert set(self.run_with(()).quarantined) == {"copy"}

    def test_a_valid_attestation_keeps_the_column_flagged_and_attested(self):
        # Enforces docs/LEAKAGE.md:254.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:319.
        # Enforces website/src/learn/leakage.html:70-71.
        # Enforces website/src/learn/when-things-go-wrong.html:150.
        found = self.run_with([AdmissibilityAttestations.attest()])

        assert found.quarantined == {}
        assert found.table is not None
        decision = next(d for d in found.table.decisions if d.name == "copy")
        assert decision.admission is rules.Admission.ADMIT_FLAGGED
        assert decision.tier is qualification.Tier.ATTESTED
        assert decision.suspected
        assert "copy" in found.suspects

    def test_the_override_is_a_ledger_row_with_the_attester_and_the_p_value(
        self,
    ):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:319.
        # Enforces website/src/learn/when-things-go-wrong.html:150.
        found = self.run_with([AdmissibilityAttestations.attest()])

        rows = [c for s, c in found.checks if s == qualify.ATTESTATION_SOURCE]
        assert [c.identifier for c in rows] == ["leakage.attestation:copy"]
        row = rows[0]
        assert row.tier is qualification.Tier.ATTESTED
        assert "A. Owner" in row.null
        assert "ticket DATA-1" in row.null
        assert row.p_value is not None and row.p_value < 0.05

    def test_an_expired_attestation_does_not_count(self):
        found = self.run_with(
            [AdmissibilityAttestations.attest(expires="2026-05-31")]
        )

        assert set(found.quarantined) == {"copy"}
        assert any("ignored" in n and "valid" in n for n in found.notes)
        assert not [
            c for s, c in found.checks if s == qualify.ATTESTATION_SOURCE
        ]

    def test_an_attestation_for_another_charter_does_not_count(self):
        # Enforces docs/LEAKAGE.md:334.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:315.
        # Enforces website/src/learn/leakage.html:111.
        # Enforces website/src/learn/when-things-go-wrong.html:150.
        found = self.run_with(
            [AdmissibilityAttestations.attest(scope="other-charter")]
        )

        assert set(found.quarantined) == {"copy"}
        assert any("not this charter" in n for n in found.notes)

    def test_an_attestation_for_an_unflagged_column_is_unused_and_says_so(self):
        found = self.run_with([AdmissibilityAttestations.attest("a")])

        assert any("unused" in n for n in found.notes)
        assert not [
            c for s, c in found.checks if s == qualify.ATTESTATION_SOURCE
        ]
        assert set(found.quarantined) == {"copy"}

    def test_a_file_round_trips(self, tmp_path):
        item = AdmissibilityAttestations.attest()
        path = tmp_path / "attestations.json"
        path.write_text(
            json.dumps({"schema_version": 2, "attestations": [item.encode()]})
        )

        assert attestations.Affidavit.load(path) == (item,)

    @pytest.mark.parametrize(
        "document",
        [
            {"schema_version": 3, "attestations": []},
            {"attestations": []},
            {"format_version": 1},
            [],
        ],
    )
    def test_a_malformed_file_is_refused(self, tmp_path, document):
        path = tmp_path / "a.json"
        path.write_text(json.dumps(document))

        with pytest.raises(ValueError):
            attestations.Affidavit.load(path)

    def test_two_attestations_for_one_column_are_refused(self, tmp_path):
        record = AdmissibilityAttestations.attest().encode()
        path = tmp_path / "a.json"
        path.write_text(
            json.dumps({"schema_version": 2, "attestations": [record, record]})
        )

        with pytest.raises(ValueError, match="one attestation per column"):
            attestations.Affidavit.load(path)

    def test_a_record_with_an_unknown_field_is_refused(self):
        record = {**AdmissibilityAttestations.attest().encode(), "extra": 1}

        with pytest.raises(ValueError):
            attestations.Affidavit.decode(record)

    def test_a_missing_file_is_a_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="cannot read"):
            attestations.Affidavit.load(tmp_path / "none.json")

    @pytest.mark.parametrize("lead", [True, "5", None])
    def test_a_lead_that_is_not_a_number_is_a_value_error(self, lead):
        record = {
            **AdmissibilityAttestations.attest().encode(),
            "seconds": lead,
        }

        with pytest.raises(ValueError, match="seconds"):
            attestations.Affidavit.decode(record)

    def test_an_attestation_check_ignores_a_non_finite_statistic(self):
        def finding(statistic):
            return report.Finding(
                feature="copy",
                mechanism="skill",
                statistic=statistic,
                p_value=0.01,
                adjusted_p=0.02,
                significant=True,
                lower=0.5,
                suspect=True,
                complete=True,
                gate=certificates.Authority.GATING,
            )

        diagnosis = qualify.Diagnosis(rows=100, seed=0)
        check = diagnosis.waiver(
            AdmissibilityAttestations.attest(),
            [finding(float("nan")), finding(0.7)],
            0,
        )
        assert check.statistic == 0.7 and check.effect == 0.7
        only_bad = diagnosis.waiver(
            AdmissibilityAttestations.attest(), [finding(float("inf"))], 0
        )
        assert only_bad.statistic == 0.0
