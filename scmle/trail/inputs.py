"""The statements people make about a model: KPIs, acceptance, thresholds.

``inputs.json`` has two signed sections. The stakeholder's holds the business
KPIs mapped to metrics, the acceptance criteria and the approved expectation
of the observed outcome. The reviewer's holds the domain quality thresholds
and the evidence of the review, which names the records read and their
digests. Each section is signed with that person's own HMAC key
(``scmle.contracts.signing``); the signature proves possession of the key,
not identity.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hmac
import logging
from typing import Any

from scmle.contracts import signing
from scmle.trail import records

logger = logging.getLogger(__name__)

SECTIONS = ("stakeholder", "reviewer")
EXPECTATION = ("kpi", "metric", "low", "high", "level", "basis")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Inputs:
    """The parsed ``inputs.json`` and the checks its sections pass.

    Attributes:
        record: The inputs.
    """

    record: Mapping[str, Any]

    def cover(self, role: str) -> dict[str, Any]:
        """Builds the content that a section's signature covers.

        Args:
            role: `stakeholder` or `reviewer`.

        Returns:
            A mapping with the role, model, version, charter hash and the
            section body without its signature.
        """
        body = {
            key: value
            for key, value in dict(self.record[role]).items()
            if key != "signature"
        }
        return {
            "role": role,
            "model": self.record["model"],
            "version": self.record["version"],
            "charter_hash": self.record["charter_hash"],
            "body": body,
        }

    def sign(self, keys: Mapping[str, str | bytes]) -> dict[str, Any]:
        """Returns a copy of the record with both sections signed.

        Args:
            keys: Signing key by role (``stakeholder``, ``reviewer``).

        Returns:
            The record with a `signature` in each section.
        """
        signed = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in self.record.items()
        }
        copy = Inputs(record=signed)
        for role in SECTIONS:
            signed[role]["signature"] = signing.Signer(key=keys[role]).mac(
                copy.cover(role)
            )
        return signed

    def diagnose(self, role: str, key: str | bytes | None) -> str | None:
        """Explains why a section's signature is not valid.

        Args:
            role: `stakeholder` or `reviewer`.
            key: The role's key, or None if none was supplied.

        Returns:
            The reason (section absent, unsigned, no key supplied, or the
            signature does not verify), or None when the signature is valid.
        """
        section = self.record.get(role)
        if not isinstance(section, Mapping):
            return f"the {role} section is absent"
        signature = section.get("signature")
        if not signature:
            return f"the {role} section is unsigned"
        if key is None:
            return f"no {role} key was supplied to check the signature"
        expected = signing.Signer(key=key).mac(self.cover(role))
        if not hmac.compare_digest(str(signature), expected):
            return f"the {role} signature does not verify"
        return None

    @staticmethod
    def lack(
        section: Mapping[str, Any], names: Sequence[str], message: str
    ) -> list[str]:
        """Lists a message for every required field a section lacks.

        Args:
            section: The mapping to check.
            names: The required field names, in the order to report them.
            message: A template with a `{name}` placeholder for the field.

        Returns:
            One formatted message per missing field.
        """
        return [
            message.format(name=name) for name in names if name not in section
        ]

    def lint(self) -> list[str]:
        """Lists missing or malformed fields in the inputs.

        Returns:
            One message per missing top-level field (`model`, `version`,
            `charter_hash`, `builder`), section field, KPI field, criterion
            field (for both acceptance criteria and reviewer thresholds),
            criterion operator not in `records.Operator.known`, or expectation
            field.
        """
        found = self.lack(
            self.record,
            ("model", "version", "charter_hash", "builder"),
            "missing {name}",
        )
        stakeholder = self.record.get("stakeholder", {})
        reviewer = self.record.get("reviewer", {})
        found.extend(
            self.lack(
                stakeholder,
                ("name", "kpis", "acceptance", "expectation"),
                "stakeholder section lacks {name}",
            )
        )
        found.extend(
            self.lack(
                reviewer,
                ("name", "thresholds", "evidence"),
                "reviewer section lacks {name}",
            )
        )
        for kpi in stakeholder.get("kpis", []):
            found.extend(
                self.lack(
                    kpi,
                    ("kpi", "owner", "metric", "direction"),
                    "a KPI lacks {name}",
                )
            )
        for criterion in [
            *stakeholder.get("acceptance", []),
            *reviewer.get("thresholds", []),
        ]:
            found.extend(
                self.lack(
                    criterion,
                    ("id", "path", "op", "value"),
                    "a criterion lacks {name}",
                )
            )
            if criterion.get("op") not in records.Operator.known:
                found.append(
                    f"criterion {criterion.get('id')} has a bad operator"
                )
        found.extend(
            self.lack(
                stakeholder.get("expectation", {}),
                EXPECTATION,
                "the expectation lacks {name}",
            )
        )
        return found
