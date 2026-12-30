"""Reads a release manifest and its evidence files into a gate `Candidate`.

The release workflow writes one JSON manifest next to the evidence it
collected and calls ``scmle deploy gate``. The manifest names the release
(environment, provider, commit, image digest, model, approver) and points,
relative to its own folder, at the files the gate needs: the registry, the
model approval, the image scan report, the live-check results, the platform
observation and, for production, the staging record. A file that is named and
missing is an error; a file that is not named is evidence not supplied, which
the gate refuses on.
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.deploy import gate
from scmle.deploy import livetests
from scmle.deploy import observation
from scmle.deploy import provenance
from scmle.deploy import vuln_gate
import scmle.deploy.record
from scmle.governance import registry

logger = logging.getLogger(__name__)

REQUIRED = (
    "environment",
    "provider",
    "source_commit",
    "registry",
    "model",
    "version",
    "container_digest",
    "config_digest",
    "requested_by",
    "approver",
    "approved_at",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Evidence:
    """One evidence file a release manifest names.

    Attributes:
        path: The file.
    """

    path: pathlib.Path

    def load(self) -> Any:
        """Reads the file as JSON.

        Returns:
            The parsed JSON value.

        Raises:
            ArtifactError: If the file cannot be read or parsed.
        """
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            logger.debug("refusing an unreadable release input")
            raise errors.ArtifactError(f"cannot read {self.path}") from error

    @staticmethod
    def revive(record: Mapping[str, Any]) -> registry.Sanction:
        """Rebuilds a promotion approval from its JSON record.

        Args:
            record: The approval's fields as `Sanction.encode` stored them;
                `evidence` defaults to empty.

        Returns:
            The approval.

        Raises:
            ArtifactError: If the fields do not make a valid approval.
        """
        try:
            return registry.Sanction.decode(record)
        except (TypeError, ValueError) as error:
            logger.debug("refusing a malformed approval record")
            raise errors.ArtifactError(
                f"bad approval record: {error}"
            ) from error

    @staticmethod
    def rebuild(record: Mapping[str, Any]) -> observation.Observation:
        """Rebuilds a platform observation from `Observation.encode`.

        Args:
            record: A record produced by `Observation.encode`.

        Returns:
            The observation.
        """
        record = observation.Observation.spelling.read(dict(record))
        return observation.Observation(
            provider=record["provider"],
            service=record["service"],
            revision=record["revision"],
            image_digest=record["image_digest"],
            ready=bool(record["ready"]),
            traffic=tuple(observation.Traffic(**t) for t in record["traffic"]),
            observed=record["observed_at"],
            revisions=tuple((a, b) for a, b in record.get("revisions", [])),
        )

    def checks(self) -> tuple[livetests.Check, ...]:
        """Reads the live-check results.

        Returns:
            The checks, in file order.

        Raises:
            ArtifactError: If the file cannot be read.
        """
        return tuple(livetests.Check.decode(item) for item in self.load())

    def scan(
        self, container: str, policy: pathlib.Path | None = None
    ) -> gate.Scan:
        """Applies the vulnerability policy to this scanner report.

        A report that cannot be parsed, an empty scan or any blocking finding
        is a failed scan, never a pass. A report file that cannot be opened
        for hashing raises `OSError` instead.

        Args:
            container: Digest of the scanned image.
            policy: Policy file; the default policy if None.

        Returns:
            The scan result, carrying the digest of the report file.
        """
        digest = provenance.Digest.file(self.path)
        try:
            report = vuln_gate.Policy.load(self.path)
            document = (
                vuln_gate.Policy.load(policy)
                if policy
                else vuln_gate.DEFAULT_POLICY
            )
            verdict = vuln_gate.Policy(document=document).evaluate(report)
        except vuln_gate.GateError:
            # handled: unparseable report becomes failed Scan, documented
            logger.info("image scan failed: the report cannot be trusted")
            return gate.Scan(digest=container, passed=False, report=digest)
        return gate.Scan(
            digest=container, passed=bool(verdict["passed"]), report=digest
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """A release manifest and the folder its evidence files are named from.

    Attributes:
        document: The parsed manifest.
        base: The manifest's folder.
    """

    document: Mapping[str, Any]
    base: pathlib.Path

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Reads a release manifest.

        Args:
            path: Release manifest; evidence files are named relative to its
                folder.

        Returns:
            The manifest.

        Raises:
            ArtifactError: If the file cannot be read, is not an object or
                lacks a `REQUIRED` key.
        """
        source = pathlib.Path(path)
        document = Evidence(path=source).load()
        if not isinstance(document, dict):
            logger.debug("refusing a release manifest that is not an object")
            raise errors.ArtifactError(f"{source} is not a release manifest")
        missing = [name for name in REQUIRED if name not in document]
        if missing:
            logger.debug(
                "refusing a release manifest lacking %d keys", len(missing)
            )
            raise errors.ArtifactError("manifest lacks " + ", ".join(missing))
        return cls(document=document, base=source.parent)

    def locate(self, name: str) -> pathlib.Path | None:
        """Resolves an optional evidence file named in the manifest.

        Args:
            name: Manifest key.

        Returns:
            The path relative to the manifest's folder, or None if the
            manifest does not name the key.
        """
        value = self.document.get(name)
        return None if value is None else self.base / str(value)

    def evidence(self, name: str) -> Evidence | None:
        """The evidence file the manifest names under a key.

        Args:
            name: Manifest key.

        Returns:
            The evidence, or None if the manifest does not name the key.
        """
        path = self.locate(name)
        return None if path is None else Evidence(path=path)

    def candidate(self) -> gate.Candidate:
        """Reads the evidence the manifest names into a gate candidate.

        Returns:
            The candidate. Evidence that the manifest does not name is left
            out (None or empty) for the gate to refuse.

        Raises:
            ArtifactError: If a named file cannot be read, or the registry has
                no such version.
        """
        manifest = self.document
        store = registry.Registry(self.base / manifest["registry"])
        version = store.resolve(manifest["model"], int(manifest["version"]))
        approval = self.evidence("approval")
        scan = self.evidence("scan_report")
        checks = self.evidence("checks")
        seen = self.evidence("observation")
        staging = self.locate("staging_record")
        container = manifest["container_digest"]
        return gate.Candidate(
            environment=manifest["environment"],
            provider=manifest["provider"],
            commit=manifest["source_commit"],
            model=version,
            reported=gate.Candidate.fingerprint(store, version),
            approval=(
                None if approval is None else Evidence.revive(approval.load())
            ),
            container=container,
            digest=manifest["config_digest"],
            requester=manifest["requested_by"],
            approver=manifest["approver"],
            approved=manifest["approved_at"],
            scan=(
                None
                if scan is None
                else scan.scan(container, self.locate("scan_policy"))
            ),
            checks=() if checks is None else checks.checks(),
            observation=(
                None if seen is None else Evidence.rebuild(seen.load())
            ),
            record=(
                None
                if staging is None
                else scmle.deploy.record.Record.read(staging)
            ),
        )
