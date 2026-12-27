"""Storing, signing and verifying a charter.

A charter file wraps the charter with its SHA-256 hash and, when a key is
available, an HMAC-SHA256 signature over the canonical payload. The signature
proves possession of the key, not the signer's identity. An unsigned charter
is allowed: it is hash-only and reported as unsigned.

The hash and the signature cover the charter's stored layout
(`Charter.encode`).
"""

import dataclasses
import hmac
import json
import logging
from pathlib import Path
from typing import Any

from scmle.assurance.charter import contracts
from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

SIGNATURE_FIELD = "signature"
RULES_FORMAT = 3
CAUSAL_FORMAT = 4
DECISION_FORMAT = 5
UNIT_FORMAT = 6
INGEST_FORMAT = 7
INGEST_ENTITY_FORMAT = 8
SUBGROUP_FORMAT = 9
UNCERTAINTY_FORMAT = 10
CONFIRMATION_COVERAGE_FORMAT = 11
REUSE_FORMAT = 12
BLOCK_FORMATS = (
    ("decision", "a 'decision' block", DECISION_FORMAT),
    ("purpose", "'purpose' (the unit of prediction)", UNIT_FORMAT),
    ("ingest", "'ingest'", INGEST_FORMAT),
    ("uncertainty", "'uncertainty'", UNCERTAINTY_FORMAT),
)
# Sub-fields a later format added to an older block: (block, field, what it
# is, format that introduced it).
NESTED_FORMATS = (
    (
        "uncertainty",
        "confirmatory",
        "the coverage claim on the confirmation rows",
        CONFIRMATION_COVERAGE_FORMAT,
    ),
    ("budget", "reuse", "the limits of the reuse session on C", REUSE_FORMAT),
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verified:
    """A charter read back from disk after its checks.

    Attributes:
        charter: The charter.
        digest: Its recomputed SHA-256.
        signed: Whether a signature was present and verified.
    """

    charter: contracts.Charter
    digest: str
    signed: bool


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class File:
    """A charter file: written with its hash and signature, read and verified.

    Attributes:
        path: The file, wrapped (charter, hash, signature) or bare.
    """

    path: str | Path

    @staticmethod
    def envelope(
        charter: contracts.Charter, signing_key: str | bytes | None
    ) -> dict[str, Any]:
        """Builds the JSON wrapper that is stored on disk.

        Args:
            charter: The validated charter.
            signing_key: Key to sign with; when None the key is taken from
                the environment. An empty or missing key gives an unsigned
                wrapper.

        Returns:
            A dict with the charter format, the charter record, its hash,
            the signature algorithm and the signature (None when no key is
            available).
        """
        key = signing.Signer.keying(signing_key)
        return {
            "format": charter.edition,
            "charter": charter.encode(),
            "charter_hash": charter.digest,
            "algorithm": signing.SIGNATURE_ALGORITHM,
            SIGNATURE_FIELD: (
                None
                if key is None
                else signing.Signer(key=key).mac(charter.encode())
            ),
        }

    def inscribe(
        self,
        charter: contracts.Charter,
        signing_key: str | bytes | None = None,
    ) -> Path:
        """Writes the charter with its hash and an optional signature.

        Args:
            charter: The validated charter.
            signing_key: Key to sign with; defaults to `SCMLE_SIGNING_KEY`.

        Returns:
            The path written, as a `Path`. Missing parent directories are
            created and the file is written as UTF-8 JSON with sorted keys.
        """
        target = Path(self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                self.envelope(charter, signing_key), indent=2, sort_keys=True
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.debug("charter written (format %d)", charter.edition)
        return target

    def deserialize(self) -> dict[str, Any]:
        """Reads the file as a JSON object.

        Returns:
            The decoded top-level object.

        Raises:
            ConfigError: If the file cannot be read or decoded as JSON, or
                its top-level value is not an object.
        """
        try:
            record = json.loads(Path(self.path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.debug("charter file unreadable: %s", type(error).__name__)
            raise errors.ConfigError(
                f"cannot read charter {self.path}: {error}"
            ) from error
        if not isinstance(record, dict):
            logger.debug("charter file is not a JSON object")
            raise errors.ConfigError(
                f"charter {self.path} is not a JSON object"
            )
        return record

    def peek(self) -> contracts.Charter:
        """Reads the charter without verifying its hash or signature.

        A file with a `charter` key is read as the signed wrapper and that
        entry is used; any other object is read as a bare charter. Problems
        raise `ConfigError` (from `deserialize` and `Charter.parse`).

        Returns:
            The validated charter.
        """
        record = self.deserialize()
        return contracts.Charter.parse(record.get("charter", record))

    def lift(self, record: Any) -> records.Layout:
        """Reads a stored charter record, checking its schema version.

        Args:
            record: The stored charter record.

        Returns:
            The record, stamped with the current version.

        Raises:
            ConfigError: If the record's schema version is not supported.
        """
        try:
            return records.Version(
                contracts.Charter.current, contracts.Charter.__name__
            ).load(record)
        except errors.InputError as error:
            logger.debug("charter schema version refused")
            raise errors.ConfigError(f"charter {self.path}: {error}") from error

    def check(self, record: dict[str, Any]) -> None:
        """Refuses a wrapper from a newer format, or a field its format lacks.

        Format 3 added `rules`, 4 the causal block, 5 the decision layer, 6
        the unit of prediction, 7 the ingest block and 8 its entity and
        reconcile sub-blocks, 9 causal subgroups and attestors, 10 the
        uncertainty block, 11 its coverage claim on the confirmation rows
        and 12 the reuse limits of the budget; an older wrapper that carries
        one of them was edited or mislabelled. The checks name the current
        keys whichever schema version the file stores.

        Args:
            record: The decoded wrapper.

        Raises:
            ConfigError: If the declared format is missing, not an integer
                or newer than `contracts.FORMAT_VERSION`, an older format
                carries a field that a later format introduced, or the
                charter's schema version is not supported.
        """
        path = self.path
        declared = record.get("format")
        if not isinstance(declared, int) or declared > contracts.FORMAT_VERSION:
            raise errors.ConfigError(
                f"charter {path} has format {declared!r}; this version reads "
                f"formats up to {contracts.FORMAT_VERSION}"
            )
        charter = self.lift(record.get("charter", {}))
        if declared < RULES_FORMAT and "rules" in charter:
            raise errors.ConfigError(
                f"charter {path} declares format {declared} but carries "
                f"'rules', which need format {RULES_FORMAT}"
            )
        estimand = charter.get("estimand", {})
        if declared < CAUSAL_FORMAT and "causal" in estimand:
            raise errors.ConfigError(
                f"charter {path} declares format {declared} but carries a "
                f"'causal' block, which needs format {CAUSAL_FORMAT}"
            )
        for name, described, introduced in BLOCK_FORMATS:
            if declared < introduced and name in charter:
                raise errors.ConfigError(
                    f"charter {path} declares format {declared} but carries "
                    f"{described}, which needs format {introduced}"
                )
        for name, field, described, introduced in NESTED_FORMATS:
            if declared < introduced and (charter.get(name) or {}).get(field):
                raise errors.ConfigError(
                    f"charter {path} declares format {declared} but its "
                    f"{name} block carries {field!r} ({described}), which "
                    f"needs format {introduced}"
                )
        block = charter.get("ingest") or {}
        causal = estimand.get("causal") or {}
        later = [
            name
            for name in ("subgroups", "attestors", "attestations")
            if name in causal
        ]
        if declared < SUBGROUP_FORMAT and later:
            raise errors.ConfigError(
                f"charter {path} declares format {declared} but its causal "
                f"block carries {later}, which need format {SUBGROUP_FORMAT}"
            )
        subs = [name for name in ("entity", "reconcile") if name in block]
        if declared < INGEST_ENTITY_FORMAT and subs:
            raise errors.ConfigError(
                f"charter {path} declares format {declared} but its ingest "
                f"block carries {subs[0]!r}, which needs format "
                f"{INGEST_ENTITY_FORMAT}"
            )

    def read(
        self,
        signing_key: str | bytes | None = None,
        require_signature: bool = False,
    ) -> Verified:
        """Reads the charter and verifies its hash and signature.

        A file that cannot be read, is not a JSON object, is not a valid
        charter, or fails `check` raises `ConfigError` (from `deserialize`,
        `Charter.parse` and `check`). A bare charter has no wrapper and so
        no hash or signature to check.

        Args:
            signing_key: Key to verify with; defaults to `SCMLE_SIGNING_KEY`.
            require_signature: Fail unless a verified signature is present.

        Returns:
            The charter, its recomputed hash, and whether a signature was
            present, a key was available and the signature verified. A
            signed file read without a key is returned with `signed` false
            unless `require_signature` is set.

        Raises:
            ArtifactError: If the algorithm is unknown, the stored hash
                differs from the recomputed one, the signature does not
                verify, or `require_signature` is set and the charter is
                bare, unsigned, or signed with no key available.
        """
        path = self.path
        record = self.deserialize()
        if "charter" not in record:
            charter = contracts.Charter.parse(record)
            if require_signature:
                raise errors.ArtifactError(f"charter {path} is unsigned")
            return Verified(
                charter=charter, digest=charter.digest, signed=False
            )
        if record.get("algorithm") != signing.SIGNATURE_ALGORITHM:
            raise errors.ArtifactError(f"charter {path}: unknown algorithm")
        self.check(record)
        charter = contracts.Charter.parse(record["charter"])
        if record.get("charter_hash") != charter.digest:
            raise errors.ArtifactError(
                f"charter hash mismatch in {path}: the file was edited"
            )
        signature = record.get(SIGNATURE_FIELD)
        key = signing.Signer.keying(signing_key)
        unverified = Verified(
            charter=charter, digest=charter.digest, signed=False
        )
        if signature is None:
            if require_signature:
                raise errors.ArtifactError(f"charter {path} is unsigned")
            return unverified
        if key is None:
            if require_signature:
                raise errors.ArtifactError(
                    f"charter {path} is signed but no signing key is configured"
                )
            return unverified
        expected = signing.Signer(key=key).mac(charter.encode())
        if not hmac.compare_digest(str(signature), expected):
            raise errors.ArtifactError(
                f"charter signature does not verify for {path}"
            )
        return Verified(charter=charter, digest=charter.digest, signed=True)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Amendment:
    """A proposed change to a signed charter.

    Attributes:
        signed: The charter as signed.
        amended: The amended charter.
    """

    signed: contracts.Charter
    amended: contracts.Charter

    @staticmethod
    def tighter(old: Any, new: Any) -> bool:
        """Compares two limits where a smaller value is tighter.

        Args:
            old: The current limit.
            new: The proposed limit.

        Returns:
            True when `new <= old`.
        """
        return bool(new <= old)

    def permit(self) -> None:
        """Allows the amendment only if it tightens the budget.

        Only a smaller or equal `alpha_confirm`, `quota` (`K_max`) or initial
        exploration wealth may change; every other field must be identical.

        Raises:
            ConfigError: If any of those three values is larger in the
                amended charter, or any other field differs.
        """
        old, new = self.signed, self.amended
        before, after = old.encode(), new.encode()
        ok = (
            self.tighter(
                old.budget.confirmation.alpha, new.budget.confirmation.alpha
            )
            and self.tighter(old.quota, new.quota)
            and self.tighter(
                old.budget.exploration.initial, new.budget.exploration.initial
            )
        )
        for record in (before, after):
            record.pop("quota")
            record["budget"] = {
                key: value
                for key, value in record["budget"].items()
                if key not in ("confirmation", "exploration")
            }
        if not ok or before != after:
            logger.debug("charter amendment refused")
            raise errors.ConfigError(
                "an amendment may only tighten the budget (smaller "
                "alpha_confirm, K_max or exploration wealth); everything "
                "else must be unchanged"
            )
