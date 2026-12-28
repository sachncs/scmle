"""Checks of the claims registered by hash and the negative control."""

import json
import logging
from typing import Any
from typing import cast

from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import verdict
from scmle.assurance import coverage_confirm
from scmle.assurance import coverage_run
from scmle.assurance.framing import baseline
from scmle.assurance.ledger import confirm
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)


class Registration(files.Claims):
    """Checks of the claims registered by hash and the negative control."""

    @staticmethod
    def orphaned(
        name: str, document: dict[str, Any], registered: dict[str, Any] | None
    ) -> verdict.Finding | None:
        """Judges a coverage confirmation whose registration decides the check.

        Args:
            name: The name of the finding.
            document: The coverage confirmation document.
            registered: The ledger's registration of the claim, or None.

        Returns:
            A failing finding if the claim is registered but not evaluated,
            or evaluated but not registered; a skipped one if the claim was
            neither; otherwise None.
        """
        if document.get("status") == confirm.NOT_EVALUATED:
            if registered is not None:
                return verdict.Finding(
                    name=name,
                    status=verdict.FAIL,
                    detail="a registered claim has no evaluation document",
                )
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail="the claim could not be tested on C",
            )
        if registered is None:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the claim is not registered in the ledger",
            )
        return None

    def reconcile(
        self, document: dict[str, Any], redone: dict[str, Any]
    ) -> list[str]:
        """Checks the stated coverage status against the test and the ledger.

        Args:
            document: The coverage confirmation document.
            redone: The recomputed decision for the claim.

        Returns:
            A message for each status that does not follow from the test or
            differs from the sealed ledger row; empty if both agree.
        """
        problems = []
        gate = document.get("task_gate")
        expected = redone["status"]
        if isinstance(gate, dict) and "task" in gate:
            expected = coverage_confirm.Confirmation.cap(
                str(gate["task"]), expected
            )
        if expected != document.get("status"):
            problems.append("the status does not follow from the test")
        row = (self.ledger.confirmation or {}).get("claims", {})
        stated = (row.get(coverage_confirm.CLAIM_ID) or {}).get("status")
        if stated != document.get("status"):
            problems.append("the status differs from the sealed ledger row")
        return problems

    def reconfirm(self) -> verdict.Finding | None:
        """Checks the coverage claim on `C`: registered, recomputed, consistent.

        Returns:
            A finding, or None when the run holds no
            `coverage_confirmation.json`. It is skipped when the document
            says the claim was not evaluated and the ledger has no
            registration for it. It fails if the claim is registered but not
            evaluated, is evaluated but not registered, the document is
            malformed, the registration or claim hash differs, the p-value
            or status does not recompute, or the status differs from the
            sealed ledger row.
        """
        name = "coverage claim on C: registered, recomputed, status matches"
        document = self.read(coverage_confirm.DOCUMENT)
        if document is None:
            return None
        registered = self.ledger.claims.get(coverage_confirm.CLAIM_ID)
        early = self.orphaned(name, document, registered)
        if early is not None:
            return early
        problems = []
        claim = self.read(coverage_run.CLAIM_FILE)
        try:
            digest = signing.Signer.digest(claim or {})
            choice = coverage_confirm.Choice.decode(document["primary"])
            body = choice.prefreeze(digest)
            if document.get("coverage_claim_sha256") != digest:
                problems.append("the document names another coverage claim")
            # `orphaned` returned None: it is registered.
            registration = cast("dict[str, Any]", registered)
            if signing.Signer.digest(body) != registration["sha256"]:
                problems.append(
                    "the registration hash differs from the ledger's"
                )
            redone = choice.decide(
                int(document["covered"]), int(document["rows"])
            )
        except (KeyError, TypeError, ValueError):
            # handled: returned as a failed finding naming the error
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the document is malformed",
            )
        drift = abs(redone["p_value"] - float(document["p_value"]))
        if drift > verdict.TOLERANCE:
            problems.append("the p-value does not recompute from the counts")
        problems.extend(self.reconcile(document, redone))
        if problems:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail="; ".join(problems)
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=f"{document['covered']} of {document['rows']} covered; "
            f"status {document['status']}",
        )

    def misnamed(self) -> list[str]:
        """Checks that the baseline report names the registered baseline claim.

        Returns:
            A message for each baseline claim whose registration the report
            does not name; empty if there is no report or all match.
        """
        stored = self.read(files.BASELINE_FILE)
        if stored is None:
            return []
        report = records.Version(baseline.Outcome.current, "Outcome").load(
            stored
        )
        named = report.get("digests", {}).get("registration")
        return [
            f"{claim}: report names another registration"
            for claim, item in self.ledger.claims.items()
            if item["kind"] == files.Baseline.kind and named != item["sha256"]
        ]

    def check(self) -> verdict.Finding:
        """Checks that registered claims are stated at the seal and match.

        Returns:
            A passing finding if the registrations, attachment hashes and
            baseline report agree with the sealed ledger; otherwise a failing
            one listing the problems.
        """
        name = "registered claims: files hash to the sealed ledger"
        document = self.document
        row = self.ledger.confirmation or {}
        attachments = row.get("attachments", {})
        problems = []
        if document.get("registered_claims") != row.get("claims"):
            problems.append("claims file and confirmation row differ")
        for claim, item in self.ledger.claims.items():
            stated = (row.get("claims") or {}).get(claim)
            if stated is None or stated.get("sha256") != item["sha256"]:
                problems.append(f"{claim}: registration hash differs")
        for file, expected in sorted(attachments.items()):
            found = self.read(file)
            if found is None:
                problems.append(f"{file}: missing")
            elif signing.Signer.digest(found) != expected:
                problems.append(f"{file}: differs from the sealed hash")
        if document.get("attachments") != attachments:
            problems.append("attachment hashes differ from the claims file")
        problems.extend(self.misnamed())
        if problems:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail="; ".join(problems)
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=(
                f"{len(self.ledger.claims)} claim(s), "
                f"{len(attachments)} file(s) bound"
            ),
        )

    def witness(self) -> verdict.Finding:
        """Checks that the negative-control file is the one the ledger recorded.

        Returns:
            A finding: skipped without a control file or control row,
            passing if the file's hash equals the ledger's, otherwise
            failing.
        """
        name = "negative control matches the ledger"
        path = self.folder / files.CONTROL_FILE
        if not path.exists() or self.ledger.control is None:
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail="no control file or no control row",
            )
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            # handled: returned as a failed finding naming the error
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail=f"{files.CONTROL_FILE} is not JSON",
            )
        if signing.Signer.digest(body) == self.ledger.control.get("sha256"):
            return verdict.Finding(
                name=name, status=verdict.PASS, detail="hash equal"
            )
        return verdict.Finding(
            name=name,
            status=verdict.FAIL,
            detail="the file differs from the ledger's control row",
        )
