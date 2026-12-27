"""Storing, signing and verifying a charter.

A charter file wraps the charter with its SHA-256 hash and, when a key is
available, an HMAC-SHA256 signature over the canonical payload. The signature
proves possession of the key, not the signer's identity. An unsigned charter
is allowed: it is hash-only and reported as unsigned.

The hash and the signature cover the charter's schema version 1 layout
(`Charter.anchor`), so a charter signed before its keys were renamed
still verifies, and a charter written now verifies under its old identity.
"""

import dataclasses
import hmac
import json
from pathlib import Path
from typing import Any

from scmle.assurance.charter import contracts
from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import signing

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


@dataclasses.dataclass(frozen=True, slots=True)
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


def envelope(
    charter: contracts.Charter, signing_key: str | bytes | None
) -> dict[str, Any]:
    """Builds the JSON wrapper that is stored on disk.

    Args:
        charter: The validated charter.
        signing_key: Key to sign with; when None the key is taken from the
            environment. An empty or missing key gives an unsigned wrapper.

    Returns:
        A dict with the charter format, the charter record, its hash, the
        signature algorithm and the signature (None when no key is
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
            else signing.Signer(key=key).mac(charter.anchor())
        ),
    }


def inscribe(
    path: str | Path,
    charter: contracts.Charter,
    signing_key: str | bytes | None = None,
) -> Path:
    """Writes the charter with its hash and an optional signature.

    Args:
        path: Destination file.
        charter: The validated charter.
        signing_key: Key to sign with; defaults to `SCMLE_SIGNING_KEY`.

    Returns:
        The path written, as a `Path`. Missing parent directories are
        created and the file is written as UTF-8 JSON with sorted keys.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(envelope(charter, signing_key), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def lift(path: str | Path, record: Any) -> records.Layout:
    """Reads a stored charter at its current schema version.

    Args:
        path: Charter file, used in the error message.
        record: The stored charter record, of any schema version.

    Returns:
        The record moved to the current version.

    Raises:
        ConfigError: If the record's schema version is not supported.
    """
    try:
        return records.History(
            contracts.Charter.migrations, contracts.Charter.__name__
        ).load(record)
    except errors.InputError as error:
        raise errors.ConfigError(f"charter {path}: {error}") from error


def check(path: str | Path, record: dict[str, Any]) -> None:
    """Refuses a wrapper from a newer format, or a field its format lacks.

    A wrapper without a `format` is read as format 1. Format 3 added `rules`,
    format 4 the causal block, format 5 the decision layer, format 6 the unit
    of prediction, format 7 the ingest block and format 8 its entity and
    reconcile sub-blocks, format 9 causal subgroups and attestors, format 10
    the uncertainty block, format 11 its coverage claim on the confirmation
    rows and format 12 the reuse limits of the budget; an older wrapper that
    carries one of them was edited or mislabelled.

    The charter is read at its current schema version, so the checks name
    the current keys whichever version the file stores.

    Args:
        path: Charter file, used in the error messages.
        record: The decoded wrapper.

    Raises:
        ConfigError: If the declared format is missing, not an integer or newer
            than `contracts.FORMAT_VERSION`, an older format carries a field
            that a later format introduced, or the charter's schema version
            is not supported.
    """
    declared = record.get("format")
    if not isinstance(declared, int) or declared > contracts.FORMAT_VERSION:
        raise errors.ConfigError(
            f"charter {path} has format {declared!r}; this version reads "
            f"formats up to {contracts.FORMAT_VERSION}"
        )
    charter = lift(path, record.get("charter", {}))
    if declared < RULES_FORMAT and "rules" in charter:
        raise errors.ConfigError(
            f"charter {path} declares format {declared} but carries 'rules', "
            f"which need format {RULES_FORMAT}"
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
                f"charter {path} declares format {declared} but its {name} "
                f"block carries {field!r} ({described}), which needs format "
                f"{introduced}"
            )
    block = charter.get("ingest") or {}
    causal_block = estimand.get("causal") or {}
    later = [
        name
        for name in ("subgroups", "attestors", "attestations")
        if name in causal_block
    ]
    if declared < SUBGROUP_FORMAT and later:
        raise errors.ConfigError(
            f"charter {path} declares format {declared} but its causal block "
            f"carries {later}, which need format {SUBGROUP_FORMAT}"
        )
    subs = [name for name in ("entity", "reconcile") if name in block]
    if declared < INGEST_ENTITY_FORMAT and subs:
        raise errors.ConfigError(
            f"charter {path} declares format {declared} but its ingest "
            f"block carries {subs[0]!r}, which needs format "
            f"{INGEST_ENTITY_FORMAT}"
        )


def read(
    path: str | Path,
    signing_key: str | bytes | None = None,
    require_signature: bool = False,
) -> Verified:
    """Reads a charter and verifies its hash and signature.

    Args:
        path: Charter file, wrapped or bare.
        signing_key: Key to verify with; defaults to `SCMLE_SIGNING_KEY`.
        require_signature: Fail unless a verified signature is present.

    A file that cannot be read, is not a JSON object, is not a valid
    charter, or fails `check` raises `ConfigError` (from
    `contracts.deserialize`, `contracts.parse` and
    `check`). A bare charter has no wrapper and so no hash or
    signature to check.

    Returns:
        The charter, its recomputed hash, and whether a signature was
        present, a key was available and the signature verified. A signed
        file read without a key is returned with `signed` false unless
        `require_signature` is set.

    Raises:
        ArtifactError: If the algorithm is unknown, the stored hash differs
            from the recomputed one, the signature does not verify, or
            `require_signature` is set and the charter is bare, unsigned, or
            signed with no key available.
    """
    record = contracts.deserialize(path)
    if "charter" not in record:
        charter = contracts.parse(record)
        if require_signature:
            raise errors.ArtifactError(f"charter {path} is unsigned")
        return Verified(charter, charter.digest, signed=False)
    if record.get("algorithm") != signing.SIGNATURE_ALGORITHM:
        raise errors.ArtifactError(f"charter {path}: unknown algorithm")
    check(path, record)
    charter = contracts.parse(record["charter"])
    if record.get("charter_hash") != charter.digest:
        raise errors.ArtifactError(
            f"charter hash mismatch in {path}: the file was edited"
        )
    signature = record.get(SIGNATURE_FIELD)
    key = signing.Signer.keying(signing_key)
    if signature is None:
        if require_signature:
            raise errors.ArtifactError(f"charter {path} is unsigned")
        return Verified(charter, charter.digest, signed=False)
    if key is None:
        if require_signature:
            raise errors.ArtifactError(
                f"charter {path} is signed but no signing key is configured"
            )
        return Verified(charter, charter.digest, signed=False)
    expected = signing.Signer(key=key).mac(charter.anchor())
    if not hmac.compare_digest(str(signature), expected):
        raise errors.ArtifactError(
            f"charter signature does not verify for {path}"
        )
    return Verified(charter, charter.digest, signed=True)


def tighter(old: Any, new: Any) -> bool:
    """Compares two limits where a smaller value is tighter.

    Args:
        old: The current limit.
        new: The proposed limit.

    Returns:
        True when `new <= old`.
    """
    return bool(new <= old)


def permit(old: contracts.Charter, new: contracts.Charter) -> None:
    """Allows an amendment only if it tightens the budget.

    Only a smaller or equal `alpha_confirm`, `quota` (`K_max`) or initial
    exploration wealth may change; every other field must be identical.

    Args:
        old: The charter as signed.
        new: The amended charter.

    Raises:
        ConfigError: If any of those three values is larger in `new`, or any
            other field differs.
    """
    before, after = old.encode(), new.encode()
    budget_old, budget_new = old.budget, new.budget
    ok = (
        tighter(
            budget_old.confirmation.alpha,
            budget_new.confirmation.alpha,
        )
        and tighter(old.quota, new.quota)
        and tighter(
            budget_old.exploration.initial, budget_new.exploration.initial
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
        raise errors.ConfigError(
            "an amendment may only tighten the budget (smaller alpha_confirm,"
            " K_max or exploration wealth); everything else must be unchanged"
        )
