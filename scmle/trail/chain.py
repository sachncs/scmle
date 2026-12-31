"""Chains the derived steps into ``trail.json`` and verifies a trail.

Each step carries the hash of the one before it and its own hash, and the
file is signed with the analyst key over the head and the digest of every
retained record. A step edited after the fact, a step removed, a record
replaced or a signature that does not verify is a finding. The chain shows
that nothing was changed after sealing; it does not show the first write was
honest, and a party holding every key can reseal a changed set.
"""

from collections.abc import Mapping
import dataclasses
import hmac
import logging
from pathlib import Path
from typing import Any

from scmle.contracts import signing
from scmle.trail import records
from scmle.trail import trace

logger = logging.getLogger(__name__)

GENESIS = "0" * 64
NOTE = (
    "A trail is evidence that the records agree and were approved by the "
    "named keys. It does not show that the data are correct, that the model "
    "is right, or that a key holder is who they say."
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verification:
    """The result of verifying a trail.

    Attributes:
        directory: The trail folder.
        head: Hash of the last step as recorded in ``trail.json``, or the
            empty string if that file could not be read.
        steps: Number of steps in ``trail.json``.
        findings: Every problem, without duplicates.
    """

    directory: str
    head: str
    steps: int
    findings: tuple[trace.Finding, ...]

    @property
    def ok(self) -> bool:
        """True when nothing was found."""
        return not self.findings

    def kinds(self) -> set[str]:
        """Collects the distinct kinds of finding present.

        Returns:
            The set of finding kinds.
        """
        return {f.kind for f in self.findings}

    def encode(self) -> dict[str, Any]:
        """Builds a JSON-ready record.

        Returns:
            A dict with the directory, `ok`, the head, the step count, the
            findings and a note on what a trail does not show.
        """
        return {
            "directory": self.directory,
            "ok": self.ok,
            "head": self.head,
            "steps": self.steps,
            "findings": [f.encode() for f in self.findings],
            "note": NOTE,
        }


class Chain:
    """Seals and verifies one trail folder with the keys of its roles.

    Attributes:
        folder: The trail folder.
        keys: Keys by role. ``analyst`` signs and checks ``trail.json``; each
            role's key also checks that role's signature in ``inputs.json``.
    """

    __slots__ = ("folder", "keys")

    def __init__(
        self, folder: str | Path, keys: Mapping[str, str | bytes | None]
    ) -> None:
        """Binds the folder and the keys.

        Args:
            folder: The trail folder.
            keys: Keys by role.
        """
        self.folder = Path(folder)
        self.keys = keys

    @staticmethod
    def link(steps: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
        """Chains the steps by adding ``prev`` and ``hash`` to each.

        Args:
            steps: The derived steps, in order.

        Returns:
            Copies of the steps in which each carries the hash of the previous
            one (`GENESIS` for the first) and its own hash.
        """
        chained: list[dict[str, Any]] = []
        previous = GENESIS
        for step in steps:
            body = {**step, "prev": previous}
            body["hash"] = signing.Signer.digest(body)
            chained.append(body)
            previous = body["hash"]
        return chained

    def inventory(self) -> dict[str, str]:
        """Digests every file under ``retained/`` and ``inputs.json``.

        Returns:
            A mapping from each file's path relative to the folder (with
            forward slashes, so ``retained/...`` or ``inputs.json``) to its
            hex SHA-256, with the retained paths sorted and `inputs.json`
            last when present.
        """
        held = {}
        base = self.folder / records.RETAINED
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            relative = path.relative_to(self.folder).as_posix()
            held[relative] = records.File(path).checksum()
        inputs = self.folder / records.INPUTS
        if inputs.is_file():
            held[records.INPUTS] = records.File(inputs).checksum()
        return held

    def sign(self, key: str | bytes, head: str, held: Mapping[str, str]) -> str:
        """Signs the head and the record digests with the analyst key.

        Args:
            key: The analyst key.
            head: Hash of the last step.
            held: Digest of each retained record, by path.

        Returns:
            The signature over the head and the digest of the record digests.
        """
        return signing.Signer(key=key).mac(
            {"head": head, "retained": signing.Signer.digest(dict(held))}
        )

    def seal(self) -> Verification:
        """Derives the steps from the retained records and writes the trail.

        The derived reports are written first and the steps are derived
        again, so the steps see the reports' digests. Without an ``analyst``
        key ``builder_signature`` is null.

        Returns:
            The verification of what was just written.
        """
        derived = trace.Derived.read(self.folder, self.keys)
        for name, report in derived.reports.items():
            if report is not None:
                records.File(self.folder / records.REPORTS / name).write(report)
        derived = trace.Derived.read(self.folder, self.keys)
        steps = self.link(derived.steps)
        held = self.inventory()
        head = steps[-1]["hash"]
        inputs = {}
        if (self.folder / records.INPUTS).is_file():
            inputs = records.File(self.folder / records.INPUTS).read()
        key = self.keys.get("analyst")
        document = {
            "format": records.FORMAT,
            "model": inputs.get("model"),
            "version": inputs.get("version"),
            "charter_hash": steps[0]["facts"].get("charter_hash"),
            "steps": steps,
            "head": head,
            "retained": held,
            "builder_signature": (self.sign(key, head, held) if key else None),
        }
        records.File(self.folder / records.TRAIL_FILE).write(document)
        logger.info("sealed a trail of %d steps", len(steps))
        return self.verify()

    def linkage(self, document: Mapping[str, Any]) -> list[trace.Finding]:
        """Checks the format, hash chain, head and signature of ``trail.json``.

        Args:
            document: The parsed ``trail.json``.

        Returns:
            A finding if the file is not of the one format this build reads
            (`records.FORMAT`; another format is refused, not read), one for
            each step that does not continue the chain, one if the head is not
            the last step's hash, and one if the signature is absent, cannot
            be checked for lack of an analyst key, or is invalid.
        """
        found: list[trace.Finding] = []
        if document.get("format") != records.FORMAT:
            found.append(
                trace.Finding(
                    kind=trace.MISMATCH,
                    step="trail",
                    detail=f"trail.json has format {document.get('format')!r}; "
                    f"this build reads format {records.FORMAT}",
                )
            )
        previous = GENESIS
        for index, step in enumerate(document.get("steps", [])):
            body = {k: v for k, v in step.items() if k != "hash"}
            if step.get("prev") != previous or step.get(
                "hash"
            ) != signing.Signer.digest(body):
                found.append(
                    trace.Finding(
                        kind=trace.BROKEN_CHAIN,
                        step=str(step.get("kind", index)),
                        detail=f"step {index} does not continue the hash chain",
                    )
                )
            previous = str(step.get("hash"))
        if document.get("head") != previous:
            found.append(
                trace.Finding(
                    kind=trace.BROKEN_CHAIN,
                    step="trail",
                    detail="the head is not the last step",
                )
            )
        found.extend(self.signature(document))
        return found

    def signature(self, document: Mapping[str, Any]) -> list[trace.Finding]:
        """Checks the analyst's signature of ``trail.json``.

        Args:
            document: The parsed ``trail.json``.

        Returns:
            One finding if the signature is absent, cannot be checked for lack
            of an analyst key, or is invalid; none when it verifies.
        """
        signature = document.get("builder_signature")
        key = self.keys.get("analyst")
        if not signature:
            detail = "trail.json is unsigned"
        elif key is None:
            detail = "no analyst key to check trail.json"
        else:
            expected = self.sign(
                key, str(document.get("head")), document.get("retained", {})
            )
            if hmac.compare_digest(str(signature), expected):
                return []
            detail = "the trail signature is invalid"
        return [trace.Finding(kind=trace.UNSIGNED, step="trail", detail=detail)]

    def audit(self, document: Mapping[str, Any]) -> list[trace.Finding]:
        """Checks that every listed record exists and has the recorded digest.

        Args:
            document: The parsed ``trail.json``.

        Returns:
            A finding for each record that is absent or differs from the
            sealed copy.
        """
        found: list[trace.Finding] = []
        for relative, expected in sorted(document.get("retained", {}).items()):
            path = self.folder / relative
            if not path.is_file():
                kind, detail = trace.MISSING_LINK, f"{relative} is absent"
            elif records.File(path).checksum() != expected:
                kind = trace.TAMPERED
                detail = f"{relative} differs from the sealed copy"
            else:
                continue
            found.append(trace.Finding(kind=kind, step="trail", detail=detail))
        return found

    @staticmethod
    def rederive(
        document: Mapping[str, Any], derived: trace.Derived
    ) -> list[trace.Finding]:
        """Checks that the stored steps are what the retained records give now.

        Args:
            document: The parsed ``trail.json``.
            derived: The steps and findings derived from the retained records.

        Returns:
            A finding for each derived step that is absent from the trail, and
            a finding for each of the facts, records, requirements and title
            of a stored step that differs from the derived one. Stored steps
            with no derived counterpart are ignored.
        """
        found: list[trace.Finding] = []
        stored = {s.get("kind"): s for s in document.get("steps", [])}
        for step in derived.steps:
            kind = step["kind"]
            if kind not in stored:
                found.append(
                    trace.Finding(
                        kind=trace.MISSING_LINK,
                        step=kind,
                        detail="the step is absent from the trail",
                    )
                )
                continue
            found.extend(
                trace.Finding(
                    kind=trace.MISMATCH,
                    step=kind,
                    detail=f"the stored {field} differ from the retained "
                    "records",
                )
                for field in ("facts", "records", "requires", "title")
                if stored[kind].get(field) != step[field]
            )
        return found

    def verify(self) -> Verification:
        """Verifies the trail folder against its own retained records.

        Returns:
            The report, with the findings of `linkage`, `audit`, `rederive`
            and the derivation itself, without duplicates. An absent
            ``trail.json`` gives a single missing-link finding and a file that
            is not JSON a single broken-chain finding, each with an empty head
            and zero steps.
        """
        path = self.folder / records.TRAIL_FILE
        if not path.is_file():
            return self.refuse(trace.MISSING_LINK, "trail.json is absent")
        try:
            document = records.File(path).read()
        except ValueError:
            # handled: returned as a single broken-chain finding
            return self.refuse(trace.BROKEN_CHAIN, "trail.json is bad")
        problems = self.linkage(document) + self.audit(document)
        derived = trace.Derived.read(self.folder, self.keys)
        problems += list(derived.findings) + self.rederive(document, derived)
        unique: list[trace.Finding] = []
        for item in problems:
            if item not in unique:
                unique.append(item)
        logger.debug("verified a trail with %d findings", len(unique))
        return Verification(
            directory=str(self.folder),
            head=str(document.get("head", "")),
            steps=len(document.get("steps", [])),
            findings=tuple(unique),
        )

    def refuse(self, kind: str, detail: str) -> Verification:
        """A verification of a ``trail.json`` that could not be read.

        Args:
            kind: The finding kind.
            detail: What is wrong with the file.

        Returns:
            The verification with that single finding, an empty head and zero
            steps.
        """
        found = trace.Finding(kind=kind, step="trail", detail=detail)
        return Verification(
            directory=str(self.folder), head="", steps=0, findings=(found,)
        )
