"""The durable record that a confirmation set was spent.

`C` opens once per run: the ledger refuses a second confirmation of the same
run. A *new* run of the same signed charter on the same data carves the same
confirmation rows again, so without a record outside the run it would test
them a second time and the guarantee ``FDR <= alpha_confirm`` would no longer
hold for the claims that are kept (the user can rerun until a claim passes).

A use is keyed by the charter hash, a fingerprint of the exploration data
(the rows and target of `X`, a function of the data and the charter's split)
and the ids of the confirmation rows. Before `C` is opened, the use is written
as one entry per key in the register, created with ``O_CREAT | O_EXCL`` so two
runs racing for the same key cannot both win. The run that owns a key may
record it again (a resumed run; the ledger then decides); for any other run
`record` says why, and `confirm.Opening.confirm` refuses with `LeakageError`
(the `confirm.single_use` gate).

Ownership does not rest on the run's name alone: run directories are named
``run_<date>_NNN`` per output folder, so two output folders' first runs of a
day share a name. Each entry carries a random `token`, and a run owns the key
only when its output folder's mirror (and, when the run directory is given,
the copy in that directory's `FOLDER`) holds the same entry. A same-named run
in another output folder, after the output folder was deleted, or in a run
directory recreated under the old name holds no such copy and is refused.

Where the register lives (`Register.store`): the folder named by
`$SCMLE_CONFIRMATIONS` (set it per project to keep one project's register
apart), else ``confirmations`` under the scmle state directory:
`$SCMLE_STATE`, else ``$XDG_STATE_HOME/scmle``, else
``~/.local/state/scmle``. It is per user by default, so a run written to
another output folder sees the same register.
A copy of each entry (the mirror) is also kept in the output folder's
`FOLDER`, and every new use is appended to the register's `JOURNAL`.

Contract for a missing or altered register (each refusal fails closed: the
set is treated as spent and `C` stays sealed):

* With a signing key (`$SCMLE_SIGNING_KEY` or the file it names) every entry
  carries an HMAC-SHA256 signature. An entry whose signature does not match,
  an unsigned entry, or an entry filed under another key is refused as
  altered.
* An unreadable entry, or one that is not a JSON object of text fields
  naming its run, is refused.
* An entry that is missing while its mirror or the journal records the key is
  refused as removed.
* A mirror that disagrees with its entry is refused.
* A signed entry read with no key set cannot be verified: a `logs.Degraded`
  warning is raised and its owner is still honoured (the set stays spent
  for every other run).
* A register that cannot be written is refused.
* An entry naming this run whose mirror or run-directory copy is missing is
  refused: the copies are written right after the entry, so a run that
  stops between the two is refused on resume (fail closed).

Limits: removing the register entry, its journal line and every mirror
together (or pointing `$SCMLE_CONFIRMATIONS` at a new folder) forgets the use;
nothing outside the machine anchors the register. Without a key an entry can
be edited consistently with its mirror. The journal relies on ``O_APPEND``
writes of one short line being atomic, which holds on local filesystems. A
different split of the same data (other rows in `X`) is a different key.
"""

from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
from typing import Any

import pandas

from scmle.contracts import signing
from scmle.runtime import logs

logger = logging.getLogger(__name__)

# The output folder's mirror of the register entries it spent.
FOLDER = ".confirmations"
# Environment variable naming the register folder itself.
STORE = "SCMLE_CONFIRMATIONS"
# Environment variable naming the scmle state directory.
STATE = "SCMLE_STATE"
# The register's folder under the scmle state directory.
NAME = "confirmations"
# The register's append-only list of the keys it has recorded.
JOURNAL = "spent.log"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Use:
    """What identifies one confirmation set.

    Attributes:
        charter: The charter hash.
        data: The fingerprint of the exploration data (`fingerprint`).
        rows: The ids of the confirmation rows.
    """

    charter: str
    data: str
    rows: Iterable[Any]

    @staticmethod
    def fingerprint(features: pandas.DataFrame, target: pandas.Series) -> str:
        """Hashes the exploration rows and target, with index and columns.

        Args:
            features: Exploration features.
            target: Exploration target.

        Returns:
            The SHA-256 hex digest of the row hashes and column names.
        """
        digest = hashlib.sha256()
        digest.update(json.dumps([str(c) for c in features.columns]).encode())
        for part in (features, target):
            rows = pandas.util.hash_pandas_object(part, index=True)
            digest.update(rows.to_numpy().tobytes())
        return digest.hexdigest()

    def key(self) -> str:
        """Digests the charter, the data and the confirmation rows.

        Returns:
            The hex digest the use is recorded under.
        """
        return str(
            signing.Signer.digest(
                {
                    "charter_hash": self.charter,
                    "data": self.data,
                    "rows": [str(i) for i in self.rows],
                }
            )
        )


class Register:
    """The record, in the register and its mirror, of one confirmation set."""

    def __init__(
        self,
        folder: str | Path,
        digest: str,
        run: str,
        detail: Mapping[str, str] | None = None,
        *,
        location: str | Path | None = None,
        secret: str | bytes | None = None,
        directory: str | Path | None = None,
    ) -> None:
        """Names the record.

        Args:
            folder: The output folder; the mirror goes into its `FOLDER`.
            digest: The key from `Use.key`.
            run: Name of the run that would spend the set.
            detail: Further fields written with the record.
            location: The register folder; `Register.store()` when omitted.
            secret: The signing key; the configured one when omitted.
            directory: The run directory; when given, a copy of the entry
                goes into its `FOLDER` and ownership requires it.
        """
        where = self.store() if location is None else Path(location)
        self.digest = digest
        self.path = Path(folder) / FOLDER / f"{digest}.json"
        self.copies = [self.path]
        if directory is not None:
            self.copies.append(Path(directory) / FOLDER / f"{digest}.json")
        self.entry = where / f"{digest}.json"
        self.journal = where / JOURNAL
        self.run = run
        self.detail = dict(detail or {})
        self.secret = signing.Signer.keying(secret)

    @staticmethod
    def store(environ: Mapping[str, str] | None = None) -> Path:
        """Locates the register (module docstring, "Where the register lives").

        Args:
            environ: The environment variables; `os.environ` when omitted.

        Returns:
            `$SCMLE_CONFIRMATIONS`, else `NAME` under `$SCMLE_STATE`, else
            under ``$XDG_STATE_HOME/scmle``, else under
            ``~/.local/state/scmle``.
        """
        variables = os.environ if environ is None else environ
        if variables.get(STORE):
            return Path(variables[STORE]).expanduser()
        if variables.get(STATE):
            return Path(variables[STATE]).expanduser() / NAME
        if variables.get("XDG_STATE_HOME"):
            base = Path(variables["XDG_STATE_HOME"]).expanduser()
        else:
            base = Path.home() / ".local" / "state"
        return base / "scmle" / NAME

    @staticmethod
    def parse(loaded: object) -> dict[str, str] | None:
        """Reads the entry from a record that is a JSON object of text fields.

        Args:
            loaded: The parsed JSON of a record.

        Returns:
            The fields, or None when the record is not an object of text
            fields (the caller refuses it as unreadable, failing closed).
        """
        if not isinstance(loaded, dict):
            return None
        fields = {}
        for name, value in loaded.items():
            if not isinstance(value, str):
                return None
            fields[str(name)] = value
        return fields

    def body(self) -> dict[str, str]:
        """Builds the entry this run writes, signed when a key is set.

        Returns:
            The entry's fields, with `signature` when a key is set.
        """
        fields = {
            **self.detail,
            "key": self.digest,
            "run": self.run,
            "token": secrets.token_hex(16),
        }
        if self.secret is not None:
            fields["signature"] = signing.Signer(key=self.secret).mac(fields)
        return fields

    def record(self) -> str | None:
        """Writes the use, or accepts it when this run already wrote it.

        Returns:
            None when this run holds the set; otherwise why it is spent or
            why the register cannot be trusted (module docstring,
            "Contract"). The caller refuses the confirmation.
        """
        try:
            self.entry.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            # handled: no register means no record, so the set is refused
            return self.unwritable(error)
        kept = any(path.exists() for path in self.copies)
        if not self.entry.exists() and (kept or self.listed()):
            return (
                f"the confirmation set register entry {self.entry} was "
                "removed while the use is still recorded (the output "
                f"folder's record {self.path}, the run directory's copy or "
                f"the journal {self.journal}); the set is treated as spent"
            )
        text = json.dumps(self.body(), sort_keys=True) + "\n"
        try:
            handle = os.open(
                self.entry, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
            )
        except FileExistsError:
            # handled: another run recorded first; check names the spender
            return self.check()
        except OSError as error:
            # handled: a register that cannot be written refuses the set
            return self.unwritable(error)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        self.append()
        self.mirror(text)
        return None

    def unwritable(self, error: OSError) -> str:
        """Says why the set is refused when the register cannot be written.

        Args:
            error: The failure writing the register.

        Returns:
            The reason.
        """
        return (
            f"the confirmation set register {self.entry.parent} cannot be "
            f"written ({error}); set {STORE} to a writable folder; the set "
            "is treated as spent"
        )

    def mirror(self, text: str) -> None:
        """Writes the output folder's and the run directory's copies.

        Args:
            text: The entry's text.
        """
        for path in self.copies:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")

    def append(self) -> None:
        """Adds this key to the register's append-only journal."""
        line = {"key": self.digest, "run": self.run}
        if self.secret is not None:
            line["signature"] = signing.Signer(key=self.secret).mac(line)
        data = (json.dumps(line, sort_keys=True) + "\n").encode("utf-8")
        handle = os.open(
            self.journal, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644
        )
        try:
            os.write(handle, data)
            os.fsync(handle)
        finally:
            os.close(handle)

    def listed(self) -> bool:
        """Says whether the journal records this key.

        Returns:
            True when a journal line names the key.
        """
        try:
            lines = self.journal.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            # handled: no journal yet, nothing was recorded
            return False
        except (OSError, UnicodeError):
            # handled: an unreadable journal may hide the key; fail closed
            return True
        for line in lines:
            try:
                if json.loads(line).get("key") == self.digest:
                    return True
            except (json.JSONDecodeError, AttributeError):
                # handled: a torn or foreign line names no key; fail closed
                if self.digest in line:
                    return True
        return False

    def read(self, path: Path) -> tuple[dict[str, str] | None, str | None]:
        """Reads and verifies one copy of the entry.

        Args:
            path: The register entry or its mirror.

        Returns:
            The entry and None, or None and why it is refused. An entry is
            a JSON object of text fields naming its `run`; anything else is
            refused as unreadable.
        """
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            # handled: an unreadable record fails closed (the set is spent)
            loaded = None
        fields = self.parse(loaded)
        if fields is None or "run" not in fields:
            return None, (
                f"the confirmation set record {path} is unreadable; "
                "the set is treated as spent"
            )
        owner = fields["run"]
        signature = fields.get("signature")
        payload = {k: v for k, v in fields.items() if k != "signature"}
        if fields.get("key", self.digest) != self.digest:
            return None, self.altered(path, "it is filed under another key")
        if self.secret is None:
            if signature is not None:
                logs.Degraded.warn(
                    logger,
                    "the signed confirmation set record %s cannot be "
                    "verified without %s; its owner %s is honoured",
                    path,
                    signing.SIGNING_KEY_ENV,
                    owner,
                )
            return fields, None
        if not isinstance(signature, str):
            return None, self.altered(path, "it is unsigned")
        expected = signing.Signer(key=self.secret).mac(payload)
        if not hmac.compare_digest(signature, expected):
            return None, self.altered(path, "its signature does not match")
        return fields, None

    def altered(self, path: Path, why: str) -> str:
        """Says why an entry that fails verification is refused.

        Args:
            path: The record.
            why: What failed.

        Returns:
            The reason.
        """
        return (
            f"the confirmation set record {path} was altered or is "
            f"unsigned ({why}); the set is treated as spent"
        )

    def check(self) -> str | None:
        """Reads who spent the set.

        Returns:
            None when the register entry names this run and every copy
            (`copies`) holds the same entry, otherwise why the set is spent.
        """
        fields, reason = self.read(self.entry)
        if fields is None:
            return reason
        for path in self.copies:
            if not path.exists():
                continue
            copy, reason = self.read(path)
            if copy is None:
                return reason
            if copy != fields:
                return (
                    f"the record {path} disagrees with the register entry "
                    f"{self.entry}; the set is treated as spent"
                )
        owner = fields["run"]
        missing = [str(path) for path in self.copies if not path.exists()]
        if owner == self.run and not missing:
            return None
        spent = (
            "this charter already confirmed claims on these confirmation "
            f"rows in run {owner}; a confirmation set is used once "
            f"(record {self.entry})"
        )
        if owner != self.run:
            return spent
        return (
            f"{spent}; this run has the same name but not that run's copy "
            f"({', '.join(missing)}), so it is another run (another output "
            "folder, or a deleted and recreated one)"
        )
