"""Chaining, loading and verifying the deployment ledger's rows."""

from collections.abc import Mapping
from collections.abc import Sequence
import json
import logging
from pathlib import Path
from typing import Any
from typing import Self

from scmle.contracts import errors
from scmle.contracts import signing
from scmle.governance.deployment_ledger import kinds
from scmle.governance.deployment_ledger import rules

logger = logging.getLogger(__name__)


class Ledger(rules.State):
    """The ledger of one deployment (file-backed or in memory)."""

    __module__ = "scmle.governance.deployment_ledger"  # pinned signatures

    @classmethod
    def create(
        cls,
        path: str | Path | None,
        *,
        charter_hash: str,
        policy: Mapping[str, Any],
        alpha_promo: str,
        system_keys: Sequence[str] = (),
        horizon: int | None = None,
    ) -> Self:
        """Starts a ledger and writes its `open` row.

        Args:
            path: File to persist to, or None for an in-memory ledger.
            charter_hash: Hash of the governing charter.
            policy: The loop policy as a JSON-ready mapping.
            alpha_promo: Probability of any false promotion over the
                ledger's lifetime, spent across challengers in registration
                order (`spending.Sequence`), as ``"p/q"``.
            system_keys: Fingerprints of keys the system holds; attestations
                signed with them are refused.
            horizon: Declared number of challengers; each gets
                ``alpha_promo / horizon``. None declares none, and the
                open-ended ``alpha_promo / (j (j + 1))`` applies; the `open`
                row then carries no ``horizon``.

        Returns:
            The new ledger, holding its `open` row.

        Raises:
            MisuseError: If the file exists.
        """
        target = Path(path) if path is not None else None
        if target is not None and target.exists():
            raise kinds.MisuseError(f"{target} exists; use load")
        created = cls(target)
        body = {
            "ledger_version": kinds.LEDGER_VERSION,
            "charter_hash": charter_hash,
            "policy": dict(policy),
            "policy_hash": signing.Signer.digest(policy),
            "alpha_promo": alpha_promo,
            "system_keys": sorted(system_keys),
        }
        if horizon is not None:
            body["horizon"] = horizon
        created.commit(kinds.OPEN, body)
        logger.debug(
            "opened a deployment ledger (in memory: %s)", target is None
        )
        return created

    @classmethod
    def load(cls, path: str | Path, expected_head: str | None = None) -> Self:
        """Reads a ledger, verifying the chain and replaying promotions.

        Args:
            path: The file.
            expected_head: Head recorded elsewhere; detects deleted rows at
                the end.

        Returns:
            The ledger with every row applied.

        Raises:
            MisuseError: On a missing file, a line that is not
                JSON, a broken chain, an invalid row, a replay mismatch, a
                file without rows, or a head that differs from
                `expected_head`.
        """
        source = Path(path)
        if not source.exists():
            raise kinds.MisuseError(f"ledger {source} does not exist")
        loaded = cls(source)
        for index, line in enumerate(
            source.read_text(encoding="utf-8").splitlines()
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise kinds.MisuseError(
                    f"ledger row {index} is not JSON"
                ) from error
            loaded.ingest(row)
        if not loaded.rows:
            raise kinds.MisuseError("ledger is empty")
        if expected_head is not None and loaded.head != expected_head:
            raise kinds.MisuseError(
                "ledger head does not match the recorded head: rows were "
                "removed from the end or the file was replaced"
            )
        logger.debug("loaded a deployment ledger of %d rows", len(loaded.rows))
        return loaded

    def commit(self, kind: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """Chains a row, ingests it and persists it.

        A row that `ingest` refuses is neither kept nor written. A file
        ledger gets the row appended as one JSON line, creating the parent
        directory if needed; an in-memory ledger only keeps it.

        Args:
            kind: The row kind.
            body: The row content.

        Returns:
            The row: its sequence number (the count of earlier rows), kind,
            body, previous hash and own hash.
        """
        content = {
            "seq": len(self.rows),
            "kind": kind,
            "body": dict(body),
            "prev": self.head,
        }
        row = {**content, "hash": signing.Signer.digest(content)}
        self.ingest(row)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def ingest(self, row: Mapping[str, Any]) -> None:
        """Checks one row against the chain and the rules, then applies it.

        Args:
            row: A row with `seq`, `kind`, `body`, `prev` and `hash`.

        Raises:
            MisuseError: If the row has the wrong fields, a wrong
                sequence number, previous hash or hash, an unknown kind, an
                `open` kind that is not first (or a second one), or a body
                that is malformed or fails the kind's rules, including a
                replay mismatch.
            TypeError: Raised internally for a body that is not an object; it
                is turned into `MisuseError` and never reaches the
                caller.
        """
        if set(row) != {"seq", "kind", "body", "prev", "hash"}:
            raise kinds.MisuseError(
                f"ledger row {len(self.rows)} has wrong fields"
            )
        content = {k: row[k] for k in ("seq", "kind", "body", "prev")}
        if (
            row["seq"] != len(self.rows)
            or row["prev"] != self.head
            or row["hash"] != signing.Signer.digest(content)
        ):
            raise kinds.MisuseError(
                f"ledger chain broken at row {len(self.rows)}"
            )
        kind, body = row["kind"], row["body"]
        if kind not in kinds.KINDS:
            raise kinds.MisuseError(f"unknown ledger row kind {kind!r}")
        if not self.rows and kind != kinds.OPEN:
            raise kinds.MisuseError("the first ledger row must be 'open'")
        if self.rows and kind == kinds.OPEN:
            raise kinds.MisuseError("a ledger has exactly one 'open' row")
        try:
            self.mapped(body)
            rules.Rule.find(kind, body).apply(self, body)
        except kinds.MisuseError:
            logger.debug("refused a %s row at %d", kind, len(self.rows))
            raise
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            logger.debug("refused a malformed %s row", kind)
            raise kinds.MisuseError(
                f"malformed {kind} row {len(self.rows)}: {error!r}"
            ) from error
        self.rows.append(dict(row))

    @staticmethod
    def mapped(body: Any) -> None:
        """Checks that a ledger row body is an object.

        Args:
            body: The body of a row.

        Raises:
            KindError: If `body` is not a dict.
        """
        if not isinstance(body, dict):
            raise errors.KindError("body must be an object")

    def verify(self) -> None:
        """Re-reads the file (or the rows) and checks it against memory.

        An in-memory ledger replays its rows into a fresh ledger instead.

        Raises:
            MisuseError: If the file cannot be loaded or differs
                from this ledger, or the rows fail to replay.
        """
        if self.path is None:
            again = Ledger(None)
            for row in self.rows:
                again.ingest(row)
            return
        if Ledger.load(self.path).rows != self.rows:
            raise kinds.MisuseError("ledger file differs from memory")
