r"""Fail a build when a vulnerability scan finds something it may not ship.

The gate reads a scanner report (pip-audit JSON or Trivy JSON), applies the
policy file and exits 0 only when nothing blocking remains. It fails closed:
an unreadable report, a report from a scan that looked at nothing, a finding
without a severity (pip-audit gives none) and an expired exception all fail.

    pip-audit --format json --requirement requirements.lock -o scan.json
    python -m scmle.deploy.vuln_gate scan.json \
        --policy deploy/vuln-policy.json --sbom sbom.cdx.json

The gate does not scan. Which scanner ran, and when, is whatever the report
says; the gate prints it. A passing gate says the report is clean under the
policy, not that the software has no vulnerabilities.
"""

import abc
import argparse
from collections.abc import Mapping
import dataclasses
import datetime
import json
import logging
from pathlib import Path
import sys
from typing import IO
from typing import Any
from typing import ClassVar
from typing import TypedDict

logger = logging.getLogger(__name__)

SEVERITIES = ("UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL")
DEFAULT_POLICY: dict[str, Any] = {
    "fail_at_or_above": "HIGH",
    "exceptions": [],
    "unscanned_exceptions": [
        {
            "name": "scmle",
            "reason": "the framework is installed from the project's own "
            "build, not from an index a scanner can query; its dependencies "
            "are scanned",
            "expires": "2027-06-30",
        }
    ],
}


class Finding(TypedDict):
    """One vulnerability a scanner reported, as the verdict lists it.

    Attributes:
        id: The advisory identifier.
        aliases: Other identifiers of the same advisory.
        package: The affected `name==version`.
        severity: The upper-cased severity, or None when the scanner gives
            none (pip-audit).
        fixed: Versions that fix it.
    """

    id: str
    aliases: list[str]
    package: str
    severity: str | None
    fixed: list[str]


class GateError(Exception):
    """The report or the policy cannot be trusted."""


class Report(abc.ABC):
    """A parsed scanner report of one known format.

    Each subclass registers itself under the top-level key that marks its
    format; `detect` picks the subclass a document carries.

    Attributes:
        kinds: The marker key of each format to its class, in definition
            order (pip-audit is tried first).
        marker: The top-level key that marks the format.
        label: The scanner name the verdict reports.
        document: The parsed report.
    """

    kinds: ClassVar[dict[str, type["Report"]]] = {}
    marker: ClassVar[str]
    label: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a report format under its marker key.

        Args:
            **kwargs: Passed to the parent hook.
        """
        super().__init_subclass__(**kwargs)
        Report.kinds[cls.marker] = cls

    def __init__(self, document: dict[str, Any]) -> None:
        """Holds a parsed report.

        Args:
            document: The parsed report JSON.
        """
        self.document = document

    @classmethod
    def detect(cls, document: Any) -> "Report":
        """Picks the format a parsed report carries.

        Args:
            document: The parsed scanner JSON.

        Returns:
            The report, as the subclass of its format.

        Raises:
            GateError: If the report is neither pip-audit nor Trivy format.
        """
        if isinstance(document, dict):
            for marker, kind in cls.kinds.items():
                if marker in document:
                    return kind(document)
        logger.debug("refusing a report of no known scanner format")
        raise GateError(
            "unrecognised scanner report (expected pip-audit or Trivy)"
        )

    @abc.abstractmethod
    def parse(self) -> tuple[list[Finding], set[str]]:
        """Reads the findings and the scanned packages.

        Returns:
            The findings and the scanned `name==version` pairs.

        Raises:
            GateError: If the report lacks the list its format requires.
        """

    def interpret(self) -> tuple[list[Finding], set[str], str]:
        """Parses the report and names its scanner.

        Returns:
            The findings, the scanned `name==version` pairs and the scanner
            label.

        Raises:
            GateError: If the report lacks the list its format requires.
        """
        findings, scanned = self.parse()
        return findings, scanned, self.label


class Audit(Report):
    """A pip-audit report: findings carry no severity."""

    marker = "dependencies"
    label = "pip-audit"

    def parse(self) -> tuple[list[Finding], set[str]]:
        """Reads the pip-audit dependencies.

        Returns:
            The findings (with no severity) and the scanned `name==version`
            pairs (dependencies that were not skipped).

        Raises:
            GateError: If the report has no `dependencies` list.
        """
        dependencies = self.document.get("dependencies")
        if not isinstance(dependencies, list):
            raise GateError("pip-audit report has no 'dependencies' list")
        findings: list[Finding] = []
        scanned = set()
        for dependency in dependencies:
            name = str(dependency.get("name", "")).lower().replace("_", "-")
            version = str(dependency.get("version", ""))
            if "skip_reason" not in dependency:
                scanned.add(f"{name}=={version}")
            findings.extend(
                {
                    "id": vulnerability.get("id", "unknown"),
                    "aliases": vulnerability.get("aliases", []),
                    "package": f"{name}=={version}",
                    "severity": None,
                    "fixed": vulnerability.get("fix_versions", []),
                }
                for vulnerability in dependency.get("vulns", [])
            )
        return findings, scanned


class Trivy(Report):
    """A Trivy report: findings carry an upper-cased severity."""

    marker = "Results"
    label = "trivy"

    def parse(self) -> tuple[list[Finding], set[str]]:
        """Reads the Trivy results.

        Returns:
            The findings (with upper-cased severity) and the scanned
            `name==version` pairs.

        Raises:
            GateError: If the report has no `Results` list.
        """
        results = self.document.get("Results")
        if not isinstance(results, list):
            raise GateError("Trivy report has no 'Results' list")
        findings: list[Finding] = []
        scanned = set()
        for result in results:
            for package in result.get("Packages", []) or []:
                scanned.add(
                    f"{str(package.get('Name', '')).lower()}=="
                    f"{package.get('Version', '')}"
                )
            findings.extend(
                {
                    "id": item.get("VulnerabilityID", "unknown"),
                    "aliases": [],
                    "package": f"{item.get('PkgName', '')}=="
                    f"{item.get('InstalledVersion', '')}",
                    "severity": str(item.get("Severity", "UNKNOWN")).upper(),
                    "fixed": [item["FixedVersion"]]
                    if item.get("FixedVersion")
                    else [],
                }
                for item in result.get("Vulnerabilities", []) or []
            )
        return findings, scanned


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Policy:
    """The vulnerability policy, as of one day.

    Attributes:
        document: The policy, with `fail_at_or_above` and optional
            `exceptions` and `unscanned_exceptions`.
        today: The date exceptions are compared with (default: today, UTC).
    """

    document: Mapping[str, Any]
    today: datetime.date = dataclasses.field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).date()
    )

    @staticmethod
    def load(path: Path) -> Any:
        """Reads a gate input (a report, a policy or an SBOM) as JSON.

        Args:
            path: JSON file.

        Returns:
            The parsed JSON value.

        Raises:
            GateError: If the file cannot be read or parsed.
        """
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.debug("refusing an unreadable gate input")
            raise GateError(f"cannot read {path}: {error}") from error

    def prune(self, items: list[dict[str, Any]], key: str) -> dict[str, str]:
        """Returns the unexpired entries of an exception list by `key`.

        Args:
            items: Exception entries, each with `key`, `reason` and `expires`
                (an ISO date); an entry expiring today is still active.
            key: The field that identifies an entry.

        Returns:
            A mapping from each active entry's `key` value to its reason.

        Raises:
            GateError: If an entry lacks `key`, `reason` or `expires`, or its
                expiry is not an ISO date.
        """
        active = {}
        for item in items:
            for field in (key, "reason", "expires"):
                if not str(item.get(field, "")).strip():
                    raise GateError(f"exception lacks {field!r}: {item}")
            try:
                expires = datetime.date.fromisoformat(item["expires"])
            except ValueError as error:
                raise GateError(f"bad expiry in {item[key]}") from error
            if expires >= self.today:
                active[item[key]] = item["reason"]
        return active

    def enforce(self) -> dict[str, str]:
        """Validates the policy.

        Returns:
            The active exceptions, keyed by finding id.

        Raises:
            GateError: If the threshold is not one of `SEVERITIES`. A
                malformed exception entry is refused with the same error.
        """
        threshold = self.document.get("fail_at_or_above")
        if threshold not in SEVERITIES:
            raise GateError(f"fail_at_or_above must be one of {SEVERITIES}")
        self.prune(self.document.get("unscanned_exceptions", []), "name")
        return self.prune(self.document.get("exceptions", []), "id")

    def uncovered(
        self, scanned: set[str], sbom: Mapping[str, Any]
    ) -> list[str]:
        """Lists the SBOM libraries the scan did not cover and no waiver names.

        Args:
            scanned: The scanned `name==version` pairs.
            sbom: A CycloneDX document.

        Returns:
            The uncovered `name==version` pairs, sorted.

        Raises:
            GateError: If the report lists no packages. A malformed waiver is
                refused with the same error.
        """
        if not scanned:
            raise GateError(
                "cannot check SBOM coverage: the report lists no packages"
            )
        waived = set(
            self.prune(self.document.get("unscanned_exceptions", []), "name")
        )
        libraries = {
            f"{item['name']}=={item['version']}"
            for item in sbom.get("components", [])
            if item.get("type") == "library"
        }
        return sorted(
            item
            for item in libraries - scanned
            if item.split("==")[0] not in waived
        )

    def evaluate(
        self, report: Any, sbom: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Evaluates one report against the policy.

        A finding blocks if its id or an alias has no active exception and its
        severity is unknown (pip-audit gives none) or at or above the
        threshold. With an SBOM, a library that the scan did not cover blocks
        unless waived.

        Args:
            report: The parsed scanner report.
            sbom: A CycloneDX document whose libraries must be covered by the
                scan; coverage is not checked if None.

        Returns:
            The verdict: `passed`, `scanner`, `packages_scanned`, the
            `blocking` and `excepted` findings, `sbom_components_not_scanned`
            and the `threshold`.

        Raises:
            GateError: If the scan looked at no packages, or an SBOM was given
                but the report lists no packages. An unreadable policy or
                report is refused with the same error.
        """
        active = self.enforce()
        findings, scanned, scanner = Report.detect(report).interpret()
        if not scanned and not findings:
            raise GateError(
                "the scan looked at no packages: an empty scan is not a pass"
            )
        threshold = SEVERITIES.index(self.document["fail_at_or_above"])
        blocking, excepted = [], []
        for finding in findings:
            identifiers = {finding["id"], *finding["aliases"]}
            if identifiers & set(active):
                excepted.append(finding)
                continue
            severity = finding["severity"]
            rank = SEVERITIES.index(severity) if severity in SEVERITIES else 0
            # A finding with no severity cannot be judged below the bar.
            if severity is None or rank >= threshold:
                blocking.append(finding)
        uncovered = [] if sbom is None else self.uncovered(scanned, sbom)
        passed = not blocking and not uncovered
        logger.info(
            "vulnerability gate %s: %d blocking, %d excepted, %d uncovered",
            "passed" if passed else "blocked",
            len(blocking),
            len(excepted),
            len(uncovered),
        )
        return {
            "passed": passed,
            "scanner": scanner,
            "packages_scanned": len(scanned),
            "blocking": blocking,
            "excepted": excepted,
            "sbom_components_not_scanned": uncovered,
            "threshold": self.document["fail_at_or_above"],
        }


class Command:
    """The `python -m scmle.deploy.vuln_gate` command line.

    Attributes:
        parser: The argument parser.
    """

    def __init__(self) -> None:
        """Builds the argument parser."""
        self.parser = argparse.ArgumentParser(
            description=__doc__.split("\n\n")[0]  # pyright: ignore[reportOptionalMemberAccess]  # the module docstring is always present
        )
        self.parser.add_argument("report", type=Path)
        self.parser.add_argument("--policy", type=Path)
        self.parser.add_argument("--sbom", type=Path)

    def main(self, stream: IO[str], arguments: list[str] | None = None) -> int:
        """Runs the gate and writes the verdict as JSON to `stream`.

        Args:
            stream: The command's output; the entry point passes standard
                output.
            arguments: Command-line arguments; None reads `sys.argv`.

        Returns:
            0 if the gate passes, 1 if it finds something blocking, 2 if the
            report or policy cannot be trusted.
        """
        options = self.parser.parse_args(arguments)
        try:
            document = (
                Policy.load(options.policy)
                if options.policy
                else DEFAULT_POLICY
            )
            sbom = Policy.load(options.sbom) if options.sbom else None
            verdict = Policy(document=document).evaluate(
                Policy.load(options.report), sbom
            )
        except GateError as error:
            # handled: written as a failed verdict, exit code 2
            stream.write(
                json.dumps({"passed": False, "error": str(error)}, indent=2)
                + "\n"
            )
            return 2
        logger.info("vulnerability gate passed: %s", verdict["passed"])
        stream.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
        return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(Command().main(sys.stdout))
