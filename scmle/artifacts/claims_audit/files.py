"""The files of a charter run and how they are read."""

import abc
import json
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar

from scmle.assurance.ledger import confirm
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import records

logger = logging.getLogger(__name__)

CHARTER_FILE = "analysis_charter.json"
CUSTODY_FILE = "custody_log.jsonl"
CONTROL_FILE = "negative_control.json"
BASELINE_FILE = "baseline_report.json"
CAUSAL_FILE = "causal_claims.json"


class Claims:
    """A charter run directory and what the audit reads from it.

    The claims document and the ledger are read from the directory the
    first time they are needed, unless they are given; giving them lets one
    check run against a document or ledger that is not on disk.

    Attributes:
        folder: The run directory.
        key: Key for the charter signature, the custody log MACs and the
            attestation signatures, or None.
        loaded: The claims document, once read or given.
        chain: The run's ledger, once loaded or given.
    """

    def __init__(
        self,
        folder: str | Path,
        *,
        key: str | bytes | None = None,
        document: dict[str, Any] | None = None,
        ledger: scmle.assurance.ledger.ledger.Ledger | None = None,
    ) -> None:
        """Initializes the audit of one run directory.

        Args:
            folder: The run directory.
            key: Key for the charter signature, the custody log MACs and
                the attestation signatures, or None.
            document: The claims document, or None to read it from the
                directory.
            ledger: The run's ledger, or None to load it from the directory.
        """
        self.folder = Path(folder)
        self.key = key
        self.loaded = document
        self.chain = ledger

    @property
    def document(self) -> dict[str, Any]:
        """The claims document, read from the directory if not given.

        Raises:
            ArtifactError: If the claims file cannot be read.
        """
        if self.loaded is None:
            self.loaded = self.recall()
        return self.loaded

    @property
    def ledger(self) -> scmle.assurance.ledger.ledger.Ledger:
        """The run's ledger, loaded from the directory if not given.

        Raises:
            ArtifactError: If the ledger is missing or fails verification.
        """
        if self.chain is None:
            self.chain = self.rehydrate()
        return self.chain

    @staticmethod
    def admit(kind: Any, row: Any) -> records.Layout:
        """Checks the version of a stored claim or check row.

        The row is not validated, so a malformed row is reported by the
        check that reads it rather than here.

        Args:
            kind: `qualification.Claim` or `qualification.Check`.
            row: The stored row.

        Returns:
            The row, stamped with its kind's current version.
        """
        return records.Version(kind.current, kind.__name__).load(row)

    @staticmethod
    def upheld(claim: dict[str, Any]) -> bool:
        """Reports whether a claim record has tier `confirmed`.

        Args:
            claim: A claim record.

        Returns:
            True if its tier is `confirmed`.
        """
        return claim.get("tier") == "confirmed"

    def recall(self) -> dict[str, Any]:
        """Reads ``confirmed_claims.json`` of the run.

        Returns:
            The parsed claims document (`alpha`, `digests.survivors`,
            `heads.ledger`, `second`).

        Raises:
            ArtifactError: If the file is missing or unreadable, is not a
                JSON object with a `claims` key, or has an unsupported
                version.
        """
        path = self.folder / confirm.CLAIMS_FILE
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.debug("the claims file cannot be read")
            raise errors.ArtifactError(
                f"cannot read {path}: {error}"
            ) from error
        if not isinstance(document, dict) or "claims" not in document:
            logger.debug("the claims file is not a claims document")
            raise errors.ArtifactError(f"{path} is not a claims document")
        try:
            return records.Version(
                confirm.Confirmation.current, "Confirmation"
            ).load(document)
        except errors.InputError as error:
            logger.debug("the claims file has an unsupported version")
            raise errors.ArtifactError(f"{path}: {error}") from error

    def rehydrate(self) -> scmle.assurance.ledger.ledger.Ledger:
        """Loads the run's ledger (verifying its chain and replaying it).

        Returns:
            The loaded ledger.

        Raises:
            ArtifactError: If the ledger is missing or fails verification.
        """
        try:
            return scmle.assurance.ledger.ledger.Ledger.load(
                self.folder / scmle.assurance.ledger.ledger.FILE_NAME
            )
        except scmle.assurance.ledger.ledger.LedgerError as error:
            logger.debug("the ledger does not load")
            raise errors.ArtifactError(str(error)) from error

    def read(self, name: str) -> dict[str, Any] | None:
        """Reads a JSON object file of the run.

        Args:
            name: The file name, relative to the run directory.

        Returns:
            The object, or None when the file is missing, unreadable or not
            a JSON object.
        """
        try:
            loaded = json.loads(
                (self.folder / name).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            # handled: documented None for missing/unreadable file
            return None
        return loaded if isinstance(loaded, dict) else None


class Enrolment(abc.ABC):
    """A kind of claim registered by hash, and the report that states it.

    Each subclass names its registered kind and report file; defining one
    registers it.

    Attributes:
        kinds: The subclass for each registered kind.
        kind: The registered kind, as the ledger names it.
        file: The report file the claim produced.
    """

    kinds: ClassVar[dict[str, type["Enrolment"]]] = {}
    kind: ClassVar[str]
    file: ClassVar[str]

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers a subclass under its kind.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        Enrolment.kinds[cls.kind] = cls

    @classmethod
    def describe(
        cls, kind: str, claims: Claims
    ) -> tuple[str | None, str | None]:
        """Reads the tier and status a registered claim's report states.

        Args:
            kind: The registered kind.
            claims: The run whose report is read.

        Returns:
            The tier and the status, each None when the kind is unknown or
            the report is missing, unreadable or does not state it.
        """
        chosen = cls.kinds.get(kind)
        if chosen is None:
            return None, None
        report = claims.read(chosen.file) or {}
        return chosen().tier(report), report.get("status")

    @abc.abstractmethod
    def tier(self, report: dict[str, Any]) -> str | None:
        """Reads the tier a report states.

        Args:
            report: The report.

        Returns:
            The tier, or None if the report states none.
        """


class Baseline(Enrolment):
    """The baseline comparison, stated by the baseline report."""

    kind = "baseline"
    file = BASELINE_FILE

    def tier(self, report: dict[str, Any]) -> str | None:
        """Reads the tier of the report's claim.

        Args:
            report: The baseline report.

        Returns:
            The claim's tier, or None if the report states none.
        """
        return (report.get("claim") or {}).get("tier")


class Causal(Enrolment):
    """The primary causal hypothesis, stated by the causal claims file."""

    kind = "causal_primary"
    file = CAUSAL_FILE

    def tier(self, report: dict[str, Any]) -> str | None:
        """Reads the tier of the causal claim.

        Args:
            report: The causal claims file.

        Returns:
            The tier, or None if the file states none.
        """
        return report.get("tier")
