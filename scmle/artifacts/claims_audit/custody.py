"""Checks against the custody log: `C` opened, decision files, coverage."""

import json
import logging
from typing import Any

from scmle.artifacts.claims_audit import files
from scmle.artifacts.claims_audit import verdict
from scmle.assurance import coverage_run
from scmle.assurance.custody import sealed
from scmle.assurance.ledger import confirm
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.decision import reports

logger = logging.getLogger(__name__)


class Custody(files.Claims):
    """Checks against the custody log: `C` opened once, decision files."""

    def journal(self) -> sealed.Journal:
        """Opens the run's custody log.

        Returns:
            The verified custody log.

        Raises:
            InputError: If the signing key is unusable (the caller's input
                error, not a finding about the run).
            ScmleError: If the log is invalid.
        """
        return sealed.Journal(self.folder / files.CUSTODY_FILE, self.key)

    def openings(self, name: str, opened: int) -> verdict.Finding | None:
        """Judges how often `C` was opened, when that alone decides the check.

        Args:
            name: The name of the finding.
            opened: The number of open events for `C` in the custody log.

        Returns:
            A failing finding if `C` was opened more than once or a confirmed
            outcome has no single open event, a passing one if `C` was never
            opened in a non-confirmed run, otherwise None.
        """
        document = self.document
        if opened > 1:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail=f"C was opened {opened} times",
            )
        if document.get("outcome") == confirm.CONFIRMED and opened != 1:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="outcome is confirmed but C has no open event",
            )
        if opened == 0 and document.get("outcome") != confirm.CONFIRMED:
            return verdict.Finding(
                name=name,
                status=verdict.PASS,
                detail=f"C not opened (outcome {document['outcome']})",
            )
        return None

    def collate(
        self, entries: list[dict[str, Any]], names: list[str]
    ) -> str | None:
        """Checks the `selection_frozen` event against the claims document.

        Args:
            entries: The custody log entries for `C`.
            names: The event names of those entries, in order.

        Returns:
            What is wrong with the frozen selection, or None if nothing is.
        """
        document = self.document
        frozen = [e for e in entries if e["event"] == "selection_frozen"]
        if len(frozen) != 1 or names.index("selection_frozen") > names.index(
            "open"
        ):
            return "no single selection_frozen before the open"
        detail = frozen[0].get("detail", {})
        if detail.get("survivors_sha256") != document.get("digests", {}).get(
            "survivors"
        ):
            return "frozen survivor hash differs from the claims"
        record = document.get("second")
        if (
            record is not None
            and detail.get("family_sha256") != record["family_sha256"]
        ):
            return "frozen family hash differs from the claims"
        return None

    def custodial(self) -> verdict.Finding:
        """Checks the custody log: selection frozen first, `C` opened once.

        Returns:
            A finding: skipped if there is no custody log, failing if the log
            is invalid, `C` was opened more than once, a confirmed outcome
            has no open event, the selection was not frozen exactly once
            before the open, or the frozen hashes differ from the claims;
            otherwise passing (including a non-confirmed run in which `C` was
            never opened).

        Raises:
            InputError: If the signing key is unusable.
        """
        name = "custody log: selection frozen before C opened, C opened once"
        if not (self.folder / files.CUSTODY_FILE).exists():
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail=f"{files.CUSTODY_FILE} is not in the run",
            )
        try:
            log = self.journal()
        except errors.InputError:
            # ERR-20: an unusable signing key (empty) is the caller's input
            # error and propagates; it is not a finding about the run.
            raise
        except errors.ScmleError as error:
            # handled: returned as a failed finding naming the error
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail=str(error)
            )
        entries = [e for e in log.entries if e.get("set") == "C"]
        names = [e["event"] for e in entries]
        early = self.openings(name, names.count("open"))
        if early is not None:
            return early
        problem = self.collate(entries, names)
        if problem is not None:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail=problem
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=f"{len(log.entries)} entries, chain verified",
        )

    def tampered(self, registered: dict[str, Any]) -> list[str]:
        """Compares each decision file with the hash the custody log registered.

        Args:
            registered: Registered file digests by file name.

        Returns:
            One message per file that is unreadable, unregistered, missing or
            changed; empty if all match.
        """
        problems = []
        for name in reports.DECISION_FILES:
            expected = registered.get(name)
            try:
                found = reports.Folder(path=self.folder).digest(name)
            except ValueError as error:
                # handled: returned as a failed finding naming the error
                problems.append(f"{name}: unreadable ({error})")
                continue
            if expected is None and found is not None:
                problems.append(f"{name}: not registered")
            elif expected is not None and found is None:
                problems.append(f"{name}: missing")
            elif found != expected:
                problems.append(f"{name}: differs from the registered hash")
        return problems

    def audit(self) -> verdict.Finding | None:
        """Checks that decision files hash to what the custody log registered.

        Returns:
            A finding, or None when the run registered no decision files and
            holds none. It is skipped for a run that holds files without a
            registration (a run without a custody vault), and failing for an
            invalid log, a double registration, or a file that is
            unregistered, missing, unreadable or changed.

        Raises:
            InputError: If the signing key is unusable.
        """
        name = "decision files: hashes match the custody log"
        entries: list[dict[str, Any]] = []
        if (self.folder / files.CUSTODY_FILE).exists():
            try:
                log = self.journal()
            except errors.InputError:
                # ERR-20: an unusable signing key (empty) is the caller's
                # input error and propagates; it is not a finding about the
                # run.
                raise
            except errors.ScmleError as error:
                # handled: returned as a failed finding naming the error
                return verdict.Finding(
                    name=name, status=verdict.FAIL, detail=str(error)
                )
            entries = [
                e
                for e in log.entries
                if e.get("event") == reports.REGISTRATION_EVENT
            ]
        present = [
            n for n in reports.DECISION_FILES if (self.folder / n).exists()
        ]
        if not entries:
            if not present:
                return None
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail="the run registered no decision file hashes (older run)",
            )
        if len(entries) > 1:
            return verdict.Finding(
                name=name,
                status=verdict.FAIL,
                detail="the decision files were registered twice",
            )
        registered = entries[0].get("detail", {}).get("files", {})
        problems = self.tampered(registered)
        if problems:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail="; ".join(problems)
            )
        count = sum(1 for v in registered.values() if v is not None)
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail=f"{count} file(s) hash to the registration",
        )


class Coverage(Custody):
    """Checks of the coverage claim against its custody-log registration."""

    def examine(self, digest: str | None) -> list[str]:
        """Checks that the run's coverage report names the registered claim.

        Args:
            digest: The hash of the claim, or None if the claim is
                unreadable.

        Returns:
            A message if the report exists and is unreadable or names
            another claim; else empty.
        """
        path = self.folder / coverage_run.REPORT_FILE
        if not path.exists():
            return []
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (
            OSError,
            ValueError,
        ) as error:  # handled: returned as a problem naming the error
            return [f"{coverage_run.REPORT_FILE}: unreadable ({error})"]
        if digest is not None and report.get("claim_sha256") != digest:
            return [f"{coverage_run.REPORT_FILE}: names another claim"]
        return []

    def corroborate(self) -> verdict.Finding | None:
        """Checks that the coverage claim hashes to its registration.

        Returns:
            A finding, or None when the run holds neither the claim nor a
            coverage report. It is skipped without a custody log, and failing
            if the log is invalid, the claim is unreadable, not registered
            exactly once, differs from the registered hash, or the report
            does not name the claim's hash.

        Raises:
            InputError: If the signing key is unusable.
        """
        name = "coverage claim: registered before the rows were read"
        path = self.folder / coverage_run.CLAIM_FILE
        if (
            not path.exists()
            and not (self.folder / coverage_run.REPORT_FILE).exists()
        ):
            return None
        problems = []
        try:
            claim = json.loads(path.read_text(encoding="utf-8"))
            found = signing.Signer.digest(claim)
        except (OSError, ValueError, TypeError):
            # handled: returned as a failed finding naming the error
            claim, found = None, None
            problems.append(f"{coverage_run.CLAIM_FILE}: missing or unreadable")
        if not (self.folder / files.CUSTODY_FILE).exists():
            return verdict.Finding(
                name=name,
                status=verdict.SKIPPED,
                detail=f"{files.CUSTODY_FILE} is not in the run",
            )
        try:
            log = self.journal()
        except errors.InputError:
            # ERR-20: an unusable signing key (empty) is the caller's input
            # error and propagates; it is not a finding about the run.
            raise
        except errors.ScmleError as error:
            # handled: returned as failed finding/problem/refusal with error
            # text
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail=str(error)
            )
        entries = [
            e
            for e in log.entries
            if e.get("event") == coverage_run.REGISTRATION_EVENT
        ]
        if len(entries) != 1:
            problems.append(
                f"{len(entries)} registrations in the custody log"
                + (" (no registration)" if not entries else "")
            )
        elif claim is not None and entries[0]["detail"].get("sha256") != found:
            problems.append(
                f"{coverage_run.CLAIM_FILE}: differs from the registered hash"
            )
        problems.extend(self.examine(found))
        if problems:
            return verdict.Finding(
                name=name, status=verdict.FAIL, detail="; ".join(problems)
            )
        return verdict.Finding(
            name=name,
            status=verdict.PASS,
            detail="claim hash registered; the report names it",
        )
