"""Sealed sets, the hash-chained open log and the exploration view.

Protection model. A sealed set lives in a separate operating-system process
(`scmle.assurance.custody.vault`): after sealing, the orchestrator keeps only
row ids and a release token, and the rows travel to the token holder once, over
a channel keyed by a secret that only the parent and the vault hold. Code that
is given only an `View` has no reference to a sealed set, a vault or a token, so
it cannot open one by accident or by attribute access. This is tamper-evident
custody on one machine, not adversary-proof: a process with the same
operating-system privileges could still attach to the vault or read the original
file. Every sealing, token issue, open and refused attempt is written to a
hash-chained log that holds ids and counts but never row values.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
from pathlib import Path
from typing import Any

import pandas

from scmle.assurance.custody import vault
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.data.splitting import splitters

logger = logging.getLogger(__name__)

GENESIS = "0" * 64
ORCHESTRATOR = "orchestrator"
VAULT_LEVEL = "vault process"
PROTOCOL_LEVEL = "in-process protocol"


class Journal:
    """Append-only, hash-chained record of custody events.

    Each entry stores the hash of the previous one, so editing, removing or
    reordering any entry breaks the chain from that point on. With a key,
    each entry also carries an HMAC of its hash: someone who edits an entry
    and recomputes the chain still cannot produce the MAC without the key.
    The chain alone is a checksum, not an authentication. Neither detects
    the removal of the newest entries; compare `head` with a copy kept
    elsewhere (the confirmation record stores one) to detect that.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        key: str | bytes | None = None,
    ) -> None:
        """Opens the log, loading and verifying an existing file.

        An existing file is verified with `verify`, whose ArtifactError
        propagates when the chain or a MAC fails.

        Args:
            path: File to persist to (one JSON object per line), or None for
                an in-memory log.
            key: HMAC key; the environment key is used when None.
                Without any key the log is hash-chained but not MAC-ed, and
                a WARNING says so (ERR-3).
        """
        self.path = Path(path) if path is not None else None
        self.key = signing.Signer.keying(key)
        if self.key is None:
            logger.warning(
                "WARNING custody log %s is not signed: set %s to MAC it",
                self.path or "(in memory)",
                signing.SIGNING_KEY_ENV,
            )
        self.entries: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            try:
                self.entries = [
                    json.loads(line)
                    for line in self.path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line.strip()
                ]
            except (json.JSONDecodeError, UnicodeDecodeError) as caught:
                raise errors.ArtifactError(
                    f"{self.path.name} is not JSON lines: {caught}"
                ) from caught
            self.verify()

    def append(
        self,
        name: str,
        event: str,
        actor: str,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adds an event and, when the log has a path, appends it to the file.

        Args:
            name: Set concerned (`C`, `final_test`, ...).
            event: Event name, for example `sealed`, `token_issued`,
                `bound`, `open` or `denied`.
            actor: Who acted.
            detail: Counts and reasons; never row values.

        Returns:
            The stored entry including its hash, and its MAC when the log
            has a key.
        """
        body = {
            "seq": len(self.entries),
            "set": name,
            "event": event,
            "actor": actor,
            "detail": dict(detail or {}),
            "prev": self.entries[-1]["hash"] if self.entries else GENESIS,
        }
        digest = self.hashed(body)
        entry = {**body, "hash": digest}
        if self.key is not None:
            entry["mac"] = self.authenticate(digest)
        self.entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def verify(self) -> None:
        """Checks every link of the chain.

        Raises:
            ArtifactError: At the first entry that does not verify.
        """
        previous = GENESIS
        for index, entry in enumerate(self.entries):
            if not isinstance(entry, dict):
                raise errors.ArtifactError(
                    f"custody log entry {index} is not a JSON object"
                )
            body = {k: v for k, v in entry.items() if k not in ("hash", "mac")}
            if (
                entry.get("seq") != index
                or entry.get("prev") != previous
                or entry.get("hash") != self.hashed(body)
            ):
                raise errors.ArtifactError(
                    f"custody log chain broken at entry {index}"
                )
            if self.key is None and "mac" in entry:
                raise errors.ArtifactError(
                    f"custody log entry {index} is signed and no key was "
                    "given: it cannot be verified"
                )
            if self.key is not None and not hmac.compare_digest(
                str(entry.get("mac", "")), self.authenticate(entry["hash"])
            ):
                raise errors.ArtifactError(
                    f"custody log MAC invalid at entry {index}"
                )
            previous = entry["hash"]

    @property
    def head(self) -> str:
        """Hash of the newest entry, or the genesis value when empty."""
        return str(self.entries[-1]["hash"]) if self.entries else GENESIS

    @staticmethod
    def hashed(body: Mapping[str, Any]) -> str:
        """Hashes the content of a log entry.

        Args:
            body: The entry fields without `hash` and `mac`.

        Returns:
            The SHA-256 hex digest of the canonical JSON of `body`.
        """
        return hashlib.sha256(signing.Signer.canonicalise(body)).hexdigest()

    def authenticate(self, value: str) -> str:
        """Computes the HMAC-SHA256 of an entry's hash under the log key.

        Args:
            value: The entry's hash, as hex text.

        Returns:
            The HMAC as a hex digest.

        Raises:
            ArtifactError: If the log has no key.
        """
        if self.key is None:
            raise errors.ArtifactError("the custody log has no key to MAC")
        return hmac.new(self.key, value.encode(), hashlib.sha256).hexdigest()


class Locker:
    """A named set behind a one-time, token-gated release, with a log."""

    def __init__(
        self, name: str, locked: splitters.Lockbox, log: Journal
    ) -> None:
        """Wraps a locked set and records that it was sealed.

        Args:
            name: Name of the set.
            locked: The locked set (a vault-backed one for real custody).
            log: The custody log.
        """
        self.identifier = name
        self.locked = locked
        self.log = log
        self.binding: str | None = None
        log.append(name, "sealed", ORCHESTRATOR, {"rows": len(locked)})

    @property
    def ids(self) -> tuple[int, ...]:
        """Row ids of the set (the rows themselves are not held here)."""
        return tuple(self.locked.ids)

    @property
    def opened(self) -> bool:
        """Whether the rows were released."""
        return bool(self.locked.opened)

    def mint(self) -> str:
        """Issues the release token; call only once selection is frozen.

        Returns:
            The token that `open` requires.
        """
        token = self.locked.mint()
        self.log.append(self.identifier, "token_issued", ORCHESTRATOR)
        return token

    @staticmethod
    def digest(claims: str, ledger: str) -> str:
        """Digests the claim set and the ledger state a release is bound to.

        Args:
            claims: Digest of the claims to be tested.
            ledger: Head hash of the hypothesis ledger.

        Returns:
            The SHA-256 hex digest of the canonical JSON of both hashes.
        """
        return hashlib.sha256(
            signing.Signer.canonicalise(
                {"claims_hash": claims, "ledger_hash": ledger}
            )
        ).hexdigest()

    @property
    def committed(self) -> bool:
        """Whether the release is bound to a claim set and a ledger."""
        return self.binding is not None

    def commit(self, claims: str, ledger: str) -> str:
        """Binds the single release to a claim set and a ledger state.

        After this, `open` releases the rows only when it is given the same
        two hashes; a release for any other selection is refused by the
        vault (or, for an in-process set, by the protocol check). The
        binding is logged with both hashes. The locked set raises
        LeakageError when the set is already committed or was opened, or
        when its vault process is gone.

        Args:
            claims: Digest of the claims (survivors) to be tested.
            ledger: Head hash of the hypothesis ledger.

        Returns:
            The binding digest.
        """
        binding = self.digest(claims, ledger)
        self.locked.bind(binding)
        self.binding = binding
        self.log.append(
            self.identifier,
            "bound",
            ORCHESTRATOR,
            {"claims_hash": claims, "ledger_hash": ledger},
        )
        return binding

    def open(
        self,
        token: str,
        actor: str = ORCHESTRATOR,
        claims: str | None = None,
        ledger: str | None = None,
    ) -> tuple[pandas.DataFrame, pandas.Series]:
        """Releases the rows a single time.

        Args:
            token: The token from `mint`.
            actor: Who is opening (recorded).
            claims: Digest of the claims being tested; required, with
                `ledger`, once the set is committed.
            ledger: Head hash of the ledger.

        Returns:
            The released features and labels.

        Raises:
            LeakageError: On a wrong token, a binding that does not match,
                or a repeated release (or a vault process that is gone). The
                refusal is logged as `denied`.
        """
        offered = (
            self.digest(claims, ledger)
            if claims is not None and ledger is not None
            else None
        )
        try:
            rows = self.locked.open(token, offered)
        except errors.LeakageError as error:
            self.log.append(
                self.identifier, "denied", actor, {"reason": str(error)}
            )
            raise
        self.log.append(self.identifier, "open", actor, {"rows": len(rows[0])})
        return rows


class Vault:
    """Holds every sealed set of a run and the shared custody log."""

    def __init__(self, log: Journal, process: bool = True) -> None:
        """Creates an empty vault.

        Args:
            log: The custody log.
            process: Seal into a separate vault process (real custody). False
                keeps rows in this process behind the token protocol only,
                for tests that must not spawn processes.
        """
        self.log = log
        self.process = process
        self.sets: dict[str, Locker] = {}

    @property
    def level(self) -> str:
        """Isolation level this vault gives."""
        return VAULT_LEVEL if self.process else PROTOCOL_LEVEL

    def adopt(self, name: str, locked: splitters.Lockbox) -> Locker:
        """Registers an already-locked set under a name.

        Args:
            name: Name of the set.
            locked: The locked set.

        Returns:
            The sealed set that wraps `locked`.

        Raises:
            ValueError: If a set of that name is already sealed.
        """
        if name in self.sets:
            raise errors.InputError(f"set {name} is already sealed")
        held = Locker(name, locked, self.log)
        self.sets[name] = held
        return held

    def seal(
        self,
        name: str,
        features: pandas.DataFrame,
        target: pandas.Series,
        ids: tuple[int, ...],
    ) -> Locker:
        """Locks the rows as a named set behind the custody protocol.

        The rows are held by a vault process when `process` is True and by an
        in-process locked set otherwise. A set name that is already sealed is
        rejected with the `ValueError` of `adopt`.

        Args:
            name: Name of the set.
            features: Feature rows to seal.
            target: Labels of those rows.
            ids: Row ids of the rows.

        Returns:
            The sealed set wrapping the locked rows.
        """
        locked: splitters.Lockbox = (
            vault.Vault(features, target, ids)
            if self.process
            else splitters.lockbox.Resident(features, target, ids)
        )
        return self.adopt(name, locked)

    def close(self) -> None:
        """Ends every vault process."""
        for held in self.sets.values():
            held.locked.close()


@dataclasses.dataclass(frozen=True, slots=True)
class View:
    """Everything exploration code may receive: `X` and nothing sealed.

    It holds no reference to a vault, a sealed set, a token or the log.

    Attributes:
        features: Exploration features.
        target: Exploration labels.
        ids: Row ids of the exploration rows.
        folds: Cross-validation folds over positions in these rows.
        digest: Hash of the governing split manifest.
    """

    features: pandas.DataFrame
    target: pandas.Series
    ids: tuple[int, ...]
    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    digest: str
