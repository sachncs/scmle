"""Which causal-identification gates have a current, passing certificate.

A gate may only count toward `confirmed` if its simulation certificate in
`scmle/certificates/f10_certificates.json` passed its pre-registered
floor and was measured on the current method code. A certificate stores a
`method_hash` over the package functions it measured; this module recomputes
it, so a changed estimator makes its gates descriptive until re-measured.
The certificate file ships with the package; without it no gate
is certified and every causal claim stays at most `attested`.
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.detectors import hashing
from scmle.assurance.ledger import multiplicity
from scmle.causal.identification import aipw
from scmle.causal.identification import battery
from scmle.causal.identification import did
from scmle.causal.identification import iv
from scmle.causal.identification import rd
from scmle.causal.identification import select
from scmle.causal.identification import sensitivity
from scmle.causal.identification import synth
from scmle.causal.identification import tier
import scmle.certificates
from scmle.contracts import records

logger = logging.getLogger(__name__)

STORE_PATH = scmle.certificates.DIRECTORY / "f10_certificates.json"
METHOD_SOURCES: dict[str, list[Any]] = {
    "selector": [
        select.Plan.select,
        select.Method,
        select.Backdoor,
    ],
    "coverage_aipw": [
        aipw.Estimand,
        aipw.Ate,
        aipw.Att,
        aipw.Nuisances,
        aipw.Learner,
        aipw.Linear,
        aipw.Boosted,
        aipw.Design,
    ],
    "coverage_randomized": [aipw.Difference.contrast],
    "coverage_did": [did.Estimate.fit, did.Panel, did.Study],
    "coverage_iv": [iv.Estimate.fit, iv.Region, iv.Estimate.residualise],
    "coverage_rd": [
        rd.Estimate.fit,
        rd.Cutoff,
        rd.Fit.polyfit,
    ],
    "size_synth": [
        synth.Estimate.fit,
        synth.Simplex,
        synth.Panel,
    ],
    "overlap": [aipw.Overlap],
    "iv_strength": [iv.Estimate.fit, iv.Region],
    "density_rd": [rd.Estimate.fit, rd.Cutoff, rd.Fit.polyfit],
    "battery_nco": [
        battery.Battery.correct,
        battery.Test.wald,
        aipw.Nuisances.estimate,
    ],
    "battery_pretrend": [battery.Battery.correct, did.Estimate.fit],
    "battery_rd": [
        battery.Battery.correct,
        rd.Estimate.fit,
        rd.Cutoff,
        rd.Fit.polyfit,
    ],
    "sensitivity_bound": [
        sensitivity.Sensitivity.assess,
        sensitivity.Regression.fit,
        sensitivity.Regression.calibrate,
        sensitivity.Regression.robustify,
        sensitivity.Regression.ceiling,
        sensitivity.Fixed,
        sensitivity.Strongest,
    ],
    "sensitivity_did": [did.Estimate.fit, did.Estimate.sensitivity],
    "false_confirm": [tier.Assignment.decide, battery.Battery.correct],
}
NOT_MEASURED = ("battery_iv", "battery_synth")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Certificates:
    """The stored gate certificates and the code they were measured on.

    Attributes:
        path: Certificate file; `None` reads the shipped one, resolved when
            read so the checkout path stays out of the signature.
    """

    path: Path | None = None

    @staticmethod
    def checksum() -> dict[str, str]:
        """Hashes the package methods behind each gate.

        Returns:
            Gate name to the code hash of the functions listed for it in
            `METHOD_SOURCES`.
        """
        return {
            k: hashing.Code(objects=tuple(v)).digest()
            for k, v in METHOD_SOURCES.items()
        }

    def passed(self) -> set[str]:
        """Lists the gates whose stored certificate passed and is current.

        Returns:
            The names of the gates whose stored entry passed and whose method
            hash equals the hash of the current code. The set is empty when
            the file does not exist.
        """
        path = STORE_PATH if self.path is None else self.path
        if not path.exists():
            logger.info("no gate certificate file: no gate is certified")
            return set()
        document = json.loads(path.read_text(encoding="utf-8"))
        current = self.checksum()
        return {
            name
            for name, entry in document.get("gates", {}).items()
            if entry.get("passed")
            and entry.get("method_hash") == current.get(name)
        }


SUBGROUP_STORE_PATH = STORE_PATH.with_name("subgroup_certificates.json")
SUBGROUP_GATE = "subgroup_holm"
GATING = "gating"
DESCRIPTIVE = "descriptive"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gate:
    """Whether the Holm family of subgroup estimates is certified.

    Attributes:
        status: `gating` when the stored certificate passed its
            pre-registered floors on the current code, else `descriptive`.
        reason: One sentence saying why.
        rows: The smallest subgroup size (rows of `C` in the subgroup)
            at which the power floor was met, or None.
    """

    status: str
    reason: str
    rows: int | None = None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={
            "min_rows": "rows",
        }
    )
    """Field names to the stored keys; `read` gives the field names back."""

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record.

        Returns:
            A mapping of the status, reason and minimum rows.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @staticmethod
    def fingerprint(report: Any) -> str:
        """Hashes the code a subgroup certificate measured.

        Args:
            report: `scmle.causal.identification.run.strata.Strata.stratify`,
                passed in because that module imports this one's loader.

        Returns:
            The code hash of the report function, the Wald test and the
            multiplicity adjustment.
        """
        return hashing.Code(
            objects=(
                report,
                battery.Test.wald,
                multiplicity.Adjustment.compute,
                multiplicity.Holm,
            )
        ).digest()

    @classmethod
    def decide(cls, report: Any, path: Path | None = None) -> Self:
        """Decides whether subgroup results gate or only describe.

        The subgroup family never changes the tier (the tier rule has no
        subgroup input); this decides only which word the report carries.

        Args:
            report: `scmle.causal.identification.run.strata.Strata.stratify`.
            path: Certificate file; the shipped one when omitted.

        Returns:
            `gating` with the smallest certified subgroup size when the stored
            certificate exists, matches the current code and passed; otherwise
            `descriptive` with the reason.
        """
        target = SUBGROUP_STORE_PATH if path is None else path
        if not target.exists():
            return cls(
                status=DESCRIPTIVE, reason="no subgroup certificate file"
            )
        document = json.loads(target.read_text(encoding="utf-8"))
        entry = document.get("gates", {}).get(SUBGROUP_GATE)
        if entry is None:
            return cls(status=DESCRIPTIVE, reason="no subgroup certificate")
        if entry.get("method_hash") != cls.fingerprint(report):
            return cls(
                status=DESCRIPTIVE,
                reason="stale: the code changed since it was measured",
            )
        if not entry.get("passed"):
            return cls(
                status=DESCRIPTIVE,
                reason="the certificate missed its pre-registered floor",
            )
        return cls(
            status=GATING,
            reason=(
                "family-wise error and power met their pre-registered floors"
            ),
            rows=entry.get("min_certified_rows"),
        )
