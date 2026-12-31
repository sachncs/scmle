"""An attested leakage suspect is recorded at tier attested (C12 link)."""

import datetime

import numpy
import pandas

from scmle.assurance.admissibility import attestations
from scmle.assurance.admissibility import provenance
from scmle.assurance.admissibility import qualify
from scmle.contracts import qualification

SCOPE = "charter-link-1"
TODAY = datetime.date(2026, 6, 1)


class TestLinkLeakage:
    """The link leakage tests."""

    def test_an_attested_suspect_is_recorded_attested_never_confirmed(self):
        # Enforces website/src/learn/leakage.html:70.
        rng = numpy.random.default_rng(0)
        a = rng.normal(size=500)
        target = pandas.Series((a + rng.normal(size=500) > 0).astype(int))
        features = pandas.DataFrame({"a": a, "copy": target.to_numpy() * 1.0})
        item = attestations.Affidavit(
            column="copy",
            attestation=provenance.Attestation(
                attestor="A. Owner",
                role="data owner",
                statement="recorded before the moment",
                evidence="ticket DATA-1",
                date="2026-01-01",
                scope=SCOPE,
                expires="2026-12-31",
            ),
            seconds=3600.0,
        )
        found = qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            attestations=[item],
            scope=SCOPE,
            today=TODAY,
        )
        # Kept, not withheld.
        assert found.quarantined == {}
        decision = next(d for d in found.table.decisions if d.name == "copy")
        assert decision.tier is qualification.Tier.ATTESTED
        # Every record of the attestation in the run is at tier attested.
        rows = [c for s, c in found.checks if s == qualify.ATTESTATION_SOURCE]
        assert rows
        assert {row.tier for row in rows} == {qualification.Tier.ATTESTED}
