"""Reading and verifying the claims of a charter run (`scmle claims`).

A charter run leaves `hypothesis_ledger.jsonl` (hash-chained, replayable),
`confirmed_claims.json`, `negative_control.json`, `analysis_charter.json` and
`custody_log.jsonl`. This module lists and shows the claims and checks that
the files agree with each other, from the files alone:

* the ledger chain verifies and every recorded decision replays;
* the claims file names the ledger head, the frozen survivor hash, the outcome
  and the confirmed set that the sealed ledger holds;
* the multiplicity rule, replayed on the p-values of `C`, gives the recorded
  adjusted p-values and tiers;
* the withdrawal accounting (family and its hash) is consistent, no
  withdrawn survivor was tested on `C`, and the custody log recorded the
  family hash before `C` opened, and `C` opened at most once;
* the claims registered by hash (the baseline comparison and the primary
  causal hypothesis) are stated by the confirmation row, and the report
  files they produced hash to the values the sealed ledger holds;
* the four decision files (threshold, net benefit, policy value,
  rollout design) hash to what the custody log registered when they were
  written; an edited, removed or added file fails with its name;
* the coverage claim (levels, methods, rule) hashes to what the custody log
  registered before the final rows were released, and the coverage report
  names that hash;
* the coverage claim on `C` (charter format 11) was registered before `C`
  opened (its registration hash is the ledger's), its test recomputes from the
  stored counts and its status is the ledger's;
* a causal claim above `unverified` rests on attestors the charter names:
  every accepted attestation is by a listed attestor for that assumption,
  carries this charter's hash, was valid on the run date and (given the
  signing key) has a signature that verifies;
* the charter file verifies, matches the ledger's charter hash and, when it
  fixes rules, the ledger and the claims used them.

It proves consistency of the artifacts, not that they were produced by the
run they describe: someone who can rewrite every file consistently can pass
it, and the custody log is tamper-evident, not adversary-proof.
Statistics are not recomputed from data, which the run directory does not hold.

`Audit` lists, shows and verifies the claims of one run directory; it
gathers the checks of `seal` (the claims file and the charter against the
sealed ledger), `custody` (the custody log and the coverage claim),
`registration` (the claims registered by hash and the negative control) and
`attestation` (the attestors of a causal claim), and `files` and `verdict`
hold what they share.
"""

import logging
from typing import Any

from scmle.artifacts.claims_audit import attestation
from scmle.artifacts.claims_audit import custody
from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import registration
from scmle.artifacts.claims_audit import seal
from scmle.artifacts.claims_audit.files import BASELINE_FILE
from scmle.artifacts.claims_audit.files import CAUSAL_FILE
from scmle.artifacts.claims_audit.files import CHARTER_FILE
from scmle.artifacts.claims_audit.files import CONTROL_FILE
from scmle.artifacts.claims_audit.files import CUSTODY_FILE
from scmle.artifacts.claims_audit.verdict import FAIL
from scmle.artifacts.claims_audit.verdict import Finding
from scmle.artifacts.claims_audit.verdict import PASS
from scmle.artifacts.claims_audit.verdict import SKIPPED
from scmle.artifacts.claims_audit.verdict import TOLERANCE
from scmle.artifacts.claims_audit.verdict import Verification
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

__all__ = [
    "BASELINE_FILE",
    "CAUSAL_FILE",
    "CHARTER_FILE",
    "CONTROL_FILE",
    "CUSTODY_FILE",
    "FAIL",
    "PASS",
    "SKIPPED",
    "TOLERANCE",
    "Audit",
    "Finding",
    "Verification",
]


class Audit(
    seal.Charter,
    seal.Seal,
    custody.Coverage,
    registration.Registration,
    attestation.Attestation,
):
    """The claims of one charter run: listed, shown and verified."""

    def locate(self, claim: str) -> str | None:
        """Finds the feature a claim's hypothesis tests.

        Args:
            claim: The claim identifier.

        Returns:
            The column name, or None if the ledger has no such hypothesis.
        """
        hypothesis = self.ledger.hypotheses.get(claim)
        return None if hypothesis is None else hypothesis.spec.column

    def inventory(self) -> list[dict[str, Any]]:
        """Lists the claims of the run.

        Returns:
            One row per claim: id, feature, tier, adjusted p-value, effect
            and whether it was withdrawn, followed by the claims registered
            by hash.

        Raises:
            ArtifactError: If the claims file or the ledger cannot be read.
        """
        document = self.document
        withdrawn = (document.get("second") or {}).get("withdrawn", {})
        listed = [
            {
                "claim_id": claim["identifier"],
                "feature": self.locate(claim["identifier"]),
                "tier": claim["tier"],
                "adjusted_p_value": claim["adjusted_p_value"],
                "effect": claim["effect"],
                "withdrawn": claim["identifier"] in withdrawn,
            }
            for claim in (
                self.admit(qualification.Claim, c) for c in document["claims"]
            )
        ]
        return listed + self.enrolled()

    def enrolled(self) -> list[dict[str, Any]]:
        """Lists one row per claim registered by hash.

        The claims registered by hash are the baseline comparison and the
        primary causal hypothesis.

        The tier and identification detail come from the baseline or causal
        report file in the run directory, and the status from the sealed
        confirmation row. A missing or unreadable report file leaves the tier
        `unverified` and the identification None.

        Returns:
            One row per registered claim, with its kind, tier (`unverified`
            if no report states one), status and identification detail.
        """
        stated = (self.ledger.confirmation or {}).get("claims", {})
        rows = []
        for claim, item in self.ledger.claims.items():
            tier, detail = files.Enrolment.describe(item["kind"], self)
            rows.append(
                {
                    "claim_id": claim,
                    "feature": None,
                    "kind": item["kind"],
                    "tier": tier or "unverified",
                    "status": stated.get(claim, {}).get("status", "not_stated"),
                    "identification": detail,
                    "adjusted_p_value": None,
                    "effect": None,
                    "withdrawn": False,
                }
            )
        return rows

    def inspect(self, claim: str) -> dict[str, Any]:
        """Shows everything the run recorded about one claim.

        Args:
            claim: The claim identifier.

        Returns:
            For a claim registered by hash, its registration, status and the
            run outcome. For another claim, the claim record, its hypothesis,
            the exploration result, the check on `C`, any withdrawal reason
            and the run outcome.

        Raises:
            ArtifactError: If the claim is unknown or is not in the ledger.
        """
        document = self.document
        ledger = self.ledger
        if claim in ledger.claims:
            return {
                "registered": ledger.claims[claim],
                "status": (document.get("registered_claims") or {}).get(claim),
                "outcome": document["outcome"],
            }
        claims = {
            c["identifier"]: c
            for c in (
                self.admit(qualification.Claim, row)
                for row in document["claims"]
            )
        }
        record = claims.get(claim)
        if record is None:
            known = ", ".join(claims)
            logger.debug("the run has no such claim")
            raise errors.ArtifactError(
                f"no claim {claim!r}; the run has: {known or 'none'}"
            )
        if claim not in ledger.hypotheses or claim not in ledger.results:
            logger.debug("the claim is not in the sealed ledger")
            raise errors.ArtifactError(
                f"claim {claim!r} is not in the sealed ledger"
            )
        result = ledger.results[claim]
        return {
            "claim": record,
            "hypothesis": ledger.hypotheses[claim].spec.encode(),
            "exploration": {
                "decision": result.decision,
                "level": str(result.level),
                "check": None
                if result.check is None
                else result.check.encode(),
            },
            "confirmation_check": next(
                (
                    check
                    for check in (
                        self.admit(qualification.Check, c)
                        for c in document["checks"]
                    )
                    if check["identifier"] == f"{claim}:C"
                ),
                None,
            ),
            "withdrawn": (document.get("second") or {})
            .get("withdrawn", {})
            .get(claim),
            "outcome": document["outcome"],
        }

    def verify(self) -> Verification:
        """Checks that the artifacts of the run agree with each other.

        Returns:
            Every step with its status; `ok` is false if any step failed. The
            result holds a single failing step if the ledger cannot be
            loaded, and stops after the claims file if that cannot be read.

        Raises:
            InputError: If the signing key is unusable.
        """
        directory = str(self.folder)
        chain = "ledger chain verifies and decisions replay"
        try:
            ledger = self.ledger
        except errors.ArtifactError as error:
            # handled: returned as a failed finding naming the error
            logger.debug("claims audit: the ledger does not load")
            return Verification(
                directory=directory,
                findings=(Finding(name=chain, status=FAIL, detail=str(error)),),
            )
        findings = [
            Finding(
                name=chain,
                status=PASS,
                detail=f"{len(ledger.rows)} rows, head {ledger.head[:12]}",
            )
        ]
        try:
            document = self.document
        except errors.ArtifactError as error:
            # handled: returned as a failed finding naming the error
            logger.debug("claims audit: the claims file does not read")
            findings.append(
                Finding(
                    name="claims file reads", status=FAIL, detail=str(error)
                )
            )
            return Verification(directory=directory, findings=tuple(findings))
        logger.debug(
            "claims audit: %d claims, outcome %s",
            len(document.get("claims", [])),
            document.get("outcome"),
        )
        findings.append(self.anchor())
        findings.extend(self.authenticate())
        findings.extend(
            [self.crosscheck(), self.rederive(), self.tally(), self.custodial()]
        )
        if ledger.claims:
            findings.append(self.check())
        findings.extend([self.witness(), self.vouch()])
        optional = (self.audit(), self.corroborate(), self.reconfirm())
        findings.extend(f for f in optional if f is not None)
        result = Verification(directory=directory, findings=tuple(findings))
        logger.debug(
            "claims audit: %d steps, %d passed, ok=%s",
            len(findings),
            result.verified,
            result.ok,
        )
        return result
