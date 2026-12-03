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


def test_an_attested_suspect_is_recorded_attested_never_confirmed():
    # Enforces website/src/learn/leakage.html:70.
    rng = numpy.random.default_rng(0)
    a = rng.normal(size=500)
    target = pandas.Series((a + rng.normal(size=500) > 0).astype(int))
    features = pandas.DataFrame({"a": a, "copy": target.to_numpy() * 1.0})
    item = attestations.Affidavit(
        "copy",
        provenance.Attestation(
            "A. Owner",
            "data owner",
            "recorded before the moment",
            "ticket DATA-1",
            "2026-01-01",
            SCOPE,
            "2026-12-31",
        ),
        3600.0,
    )
    found = qualify.run(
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
