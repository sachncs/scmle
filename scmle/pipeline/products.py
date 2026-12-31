"""Stage products: what one stage made, as a resumed run needs it again.

Each stage names its product (`makes`) and returns it. A product is a
frozen dataclass of what the stage made; the engine applies it to the
run's board, which holds it by type (`apply`), whether the stage ran or a
resumed run restored the product instead of running the stage.

There are two kinds, and every product is one of them:

- `Kept`: saved next to the stage record as an authenticated envelope
  (`Envelope.seal`) of its pickled fields. Unpickling executes code, so a
  kept product loads only when its envelope verifies with the signing key
  and its digest is the one the stage record names; anything else, an
  unsigned envelope included, is not loaded and its stage runs again
  (SEC-1). A run with no signing key cannot sign, so a kept product that
  has a JSON form (`Kept.record`) is written as that JSON instead, never
  pickled, and a resume with no key either rebuilds it from the JSON
  (`Kept.rebuild`): data is parsed, no code runs, and the rebuilt product
  must digest to what the stage record names, the same integrity rule the
  unsigned stage records themselves follow. A resume that has a key reads
  only signed envelopes.
- `Derived`: never written. It holds data that must not be copied into the
  run directory (the source rows, the locked test set, a held time
  reserve), so its stage runs again on resume. Its digest is that of a
  JSON summary of what it was derived from, the same in every process, so
  the stages after it can tell whether their inputs changed.

Both kinds are digested by the canonical JSON of what they hold, measured
durations and host readings left out (`Canon.untimed`), so two clean runs on the
same input name the same digests. A kept product with a field that has no
JSON form (a fitted model) is digested by its pickled bytes instead. A
reason a run gave for work it skipped to keep its time budget quotes the
seconds it estimated and had left; a kept product keeps that message for
its reports, but its digest holds only the message's wording with every
figure masked (`Canon.settle`), so the digest names which work was skipped and
why, not how loaded the host was.
"""

import abc
import dataclasses
import hashlib
import io
import json
import logging
import pathlib
import pickle  # nosec B403 -- for PicklingError only
import re
from typing import cast
from typing import Protocol
from typing import Self
from typing import TypeVar

import joblib

from scmle import durability
from scmle import envelope
from scmle.contracts import errors
from scmle.contracts import signing

logger = logging.getLogger(__name__)

T = TypeVar("T")
TIMING = "seconds"
"""The key suffix of a measured duration (`seconds`, `read_seconds`): it
differs between two runs of the same inputs, so it is no part of a digest."""
READINGS = frozenset(
    {
        "captured",
        "elapsed",
        "generated",
        "latency",
        "observed",
        "observed_peak_gb",
        "recorded",
        "time",
        "timestamp",
    }
)
"""Keys of a wall-clock stamp or a host reading, left out of every digest.

Not a tuned threshold but a census: the keys whose values differed between
two clean runs of the same project on the same input in the kill -9
reproducibility evidence (`elapsed`, `latency`, `observed_peak_gb`), and
the single-word names the phase-6 renames gave the record stamps (`*_at`
became `captured`, `generated`, `observed`, `recorded`, `time`,
`timestamp`). Each is a measurement of the clock or of the host, so its
variance between runs is not evidence that the inputs changed. A
configured limit that shares a name (the specification's `latency`) loses
nothing: every stage record carries the configuration hash, and a record
of another configuration is refused before any digest is compared
(`archive.Archive.read`)."""
NAMES = ("name", "source")
"""Keys that name the record a mapping belongs to: a holistic verdict's
coverage cell carries its probe under `name` and a card statement under
`source`, so the M3 `latency` probe's timings sit in list entries naming
`latency`, which are readings as much as a `latency` key is."""
FIGURE = re.compile(r"\d+(?:\.\d+)?")
"""A number in a message: masked in the digest of a skip reason (`Canon.mask`).

Not a tuned threshold: the figures a budget skip quotes (seconds needed,
seconds left, seconds reserved, rows timed) are readings of the clock and
of the host, so they vary between two clean runs on the same input."""
MASK = "#"
"""What every figure of a skip reason is replaced with in a digest."""
SKIPPED = "skipped"
"""The status of a trial that never started (`experiments.Termination`),
whose `error` is a skip reason."""
JSON = b"{"
"""The first byte of a kept product written as JSON (`Kept.record`); an
envelope starts with `envelope.MAGIC` instead."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Canon:
    """JSON-ready data as a product digests it.

    Attributes:
        value: The JSON-ready data.
    """

    value: object

    def untimed(self) -> object:
        """Drops measured durations and host readings, at any depth.

        A mapping entry goes when its key ends in `TIMING` or is one of
        `READINGS`; a list entry goes when it is a mapping whose `NAMES`
        value is one of `READINGS`.

        Returns:
            The data without measured durations or readings.
        """
        value = self.value
        if isinstance(value, dict):
            return {
                key: Canon(value=item).untimed()
                for key, item in value.items()
                if not str(key).endswith(TIMING) and str(key) not in READINGS
            }
        if isinstance(value, list | tuple):
            return [
                Canon(value=item).untimed()
                for item in value
                if not (
                    isinstance(item, dict)
                    and any(str(item.get(key)) in READINGS for key in NAMES)
                )
            ]
        return value

    def digest(self) -> str:
        """The digest of the data, durations and readings left out.

        Returns:
            The hex SHA-256 digest of its canonical JSON.
        """
        text = json.dumps(
            self.untimed(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return self.checksum(text.encode("utf-8"))

    def settle(self) -> object:
        """Replaces every skip reason by its stable code (`mask`), at any depth.

        A skip reason is the `reason` of a skipped-work entry (a mapping with
        `work` and `reason`, as `journal.Journal.forgo` writes it) and the
        `error` of a trial whose status is `SKIPPED`.

        Returns:
            The data with each skip reason masked; everything else as it was.
        """
        value = self.value
        if isinstance(value, list | tuple):
            return [Canon(value=item).settle() for item in value]
        if not isinstance(value, dict):
            return value
        settled = {
            key: Canon(value=item).settle() for key, item in value.items()
        }
        reason = settled.get("reason")
        if "work" in settled and isinstance(reason, str):
            settled["reason"] = self.mask(reason)
        error = settled.get("error")
        if settled.get("status") == SKIPPED and isinstance(error, str):
            settled["error"] = self.mask(error)
        return settled

    @classmethod
    def describe(cls, value: object) -> object:
        """The JSON form of a product field, as its own records write it.

        Args:
            value: A field value.

        Returns:
            JSON-ready data: `encode()` for a record type, the fields of a
            dataclass, containers element by element, plain values as they
            are.

        Raises:
            KindError: If some part has no JSON form (a fitted model, a
                function).
        """
        if value is None or isinstance(value, bool | int | float | str):
            return value
        if isinstance(value, dict):
            return {str(key): cls.describe(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [cls.describe(item) for item in value]
        convert = getattr(value, "encode", None)
        if callable(convert):
            return cls.describe(convert())
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: cls.describe(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
        raise errors.KindError(f"{type(value).__name__} has no JSON form")

    @staticmethod
    def mask(text: str) -> str:
        """The stable code of a skip reason: its wording, figures masked.

        Args:
            text: The human message, such as "needs about 0.2 s but 0.0 s
                remain before the run's end".

        Returns:
            The message with every number replaced by `MASK` ("needs about #
            s but # s remain before the run's end").
        """
        return FIGURE.sub(MASK, text)

    @staticmethod
    def checksum(payload: bytes) -> str:
        """Hashes product bytes.

        Args:
            payload: The bytes.

        Returns:
            The hex SHA-256 digest.
        """
        return hashlib.sha256(payload).hexdigest()


class Holder(Protocol):
    """A board that holds products by type (`engine.Board`).

    Attributes:
        made: The latest product of each type applied to the board.
    """

    made: dict[type["Product"], "Product"]


@dataclasses.dataclass(frozen=True)
class Product(abc.ABC):
    """What one stage made; the board holds it by type."""

    @staticmethod
    def require(value: T | None, name: str) -> T:
        """Returns a product field, failing loudly if its stage has not run.

        Args:
            value: The possibly unset field.
            name: Field name used in the error message.

        Returns:
            `value`, narrowed to non-None.

        Raises:
            ScmleError: If the producing stage has not executed.
        """
        if value is None:
            logger.debug("refusing to read %s before its stage ran", name)
            raise errors.ScmleError(
                f"'{name}' is unavailable: its stage has not run yet"
            )
        return value

    def apply(self, board: object) -> None:
        """Holds the product on the board, replacing one of the same type.

        The board keeps the latest product of each type in its `made`
        mapping (`engine.Board`, `Holder`), which is what a stage reading a
        product (`get`) finds. A product whose stage also changes the run's
        services or journal (the governor, the capabilities, the trials)
        sets them in its own `apply`, so a restored product changes them as
        the stage did.

        Args:
            board: The run's board.

        Raises:
            AttributeError: If the board keeps no `made` mapping.
        """
        cast("Holder", board).made[type(self)] = self

    def close(self) -> None:  # noqa: B027 -- most products hold nothing open
        """Releases what the product holds open; most hold nothing.

        The board closes every product it holds when the run ends
        (`engine.Board.close`).
        """

    @abc.abstractmethod
    def save(self, path: pathlib.Path) -> str | None:
        """Writes the product, if it is kept, and returns its digest.

        Args:
            path: Where a kept product is written.

        Returns:
            The digest the stage record names, or None when the product
            cannot be digested (its stage then always runs again, and so
            does every stage after it).
        """

    @classmethod
    @abc.abstractmethod
    def load(cls, path: pathlib.Path, expected: str) -> Self | None:
        """Reads a product its stage record names.

        Args:
            path: Where a kept product was written.
            expected: The digest the stage record names.

        Returns:
            The product, or None when it is not kept, is missing, does not
            authenticate or is not the one the record names.
        """


@dataclasses.dataclass(frozen=True)
class Kept(Product):
    """A product saved as an authenticated envelope of its pickled fields.

    With no signing key, a product with a JSON form (`record`) is written
    as that JSON instead (the module docstring).
    """

    def summary(self) -> object:
        """Every field in its JSON form (`Canon.describe`), by name.

        Returns:
            The fields; the digest leaves out durations and readings.

        Raises:
            KindError: If a field has no JSON form; the product is then
                digested by its pickled bytes.
        """
        return {
            field.name: Canon.describe(getattr(self, field.name))
            for field in dataclasses.fields(self)
        }

    def record(self) -> object | None:
        """The JSON form `rebuild` makes the product again from.

        Returns:
            JSON-ready data, or None (the default) when the product has no
            JSON form: it is then only ever pickled, and with no signing
            key its stage runs again on resume.
        """
        return None

    @classmethod
    def rebuild(
        cls,
        record: object,  # noqa: ARG003 -- overridden with `record`
    ) -> Self | None:
        """Makes the product again from its `record`, unpickling nothing.

        Args:
            record: What `record` returned, parsed from JSON.

        Returns:
            The product, or None (the default) when it has no JSON form.
        """
        return None

    def text(self) -> bytes | None:
        """The JSON file of the product, when it has a JSON form.

        Returns:
            The canonical JSON of the product name and its `record`, or
            None when `record` is None or is not JSON.
        """
        found = self.record()
        if found is None:
            return None
        try:
            text = json.dumps(
                {"product": type(self).__name__, "record": found},
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            # handled: no JSON form, so the product is pickled instead
            return None
        return text.encode("utf-8")

    def identify(self, fallback: bytes) -> str:
        """The digest the stage record names.

        Args:
            fallback: The bytes written, digested when a field has no JSON
                form.

        Returns:
            The digest of the summary (durations and readings left out,
            skip reasons masked by `Canon.settle`), else of `fallback`.
        """
        try:
            return Canon(value=Canon(value=self.summary()).settle()).digest()
        except errors.KindError:
            # handled: a fitted model has no JSON form; its bytes name it
            return Canon.checksum(fallback)

    def save(self, path: pathlib.Path) -> str | None:
        """Writes the product next to the stage record.

        With a signing key, or without a JSON form, the pickled fields are
        sealed in an envelope; with no key and a JSON form, the JSON is
        written and nothing is pickled.

        Args:
            path: The file to write.

        Returns:
            The product's digest (`identify`), or None (and no file) when
            it must be pickled and a field cannot be.
        """
        found = self.text() if signing.Signer.keying(None) is None else None
        if found is not None:
            durability.disk.write(path, found)
            return self.identify(found)
        values = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
        }
        buffer = io.BytesIO()
        try:
            joblib.dump(values, buffer)
        except (pickle.PicklingError, TypeError, AttributeError):
            # handled: returns None, so the stage runs again on resume
            path.unlink(missing_ok=True)
            return None
        payload = buffer.getvalue()
        name = self.identify(payload)
        envelope.Envelope(
            meta={"product": type(self).__name__, "digest": name},
            payload=payload,
        ).seal(path)
        return name

    @classmethod
    def load(cls, path: pathlib.Path, expected: str) -> Self | None:
        """Reads the product once its file is trusted as the run wrote it.

        An envelope is unpickled only once it authenticates and its
        authenticated digest is the recorded one. A JSON file is read only
        when no signing key is set, the rule the run wrote it under, and is
        parsed, never unpickled (`revive`).

        Args:
            path: The file.
            expected: The digest the stage record names.

        Returns:
            The product, or None when the file is missing, unsigned, not
            authentic, of another product, not the recorded one or kept
            with other field names (a product written before a rename).
        """
        try:
            with path.open("rb") as handle:
                start = handle.read(len(JSON))
        except OSError:
            # handled: returns None, so the stage runs again on resume
            return None
        if start == JSON:
            return cls.revive(path, expected)
        try:
            meta, payload = envelope.Envelope.read(path)
        except (OSError, errors.InputError, errors.ArtifactError):
            # handled: returns None, so the stage runs again on resume
            return None
        if meta.get("product") != cls.__name__ or meta.get("digest") != (
            expected
        ):
            return None
        values = joblib.load(io.BytesIO(payload))
        if set(values) != {field.name for field in dataclasses.fields(cls)}:
            # handled: a product kept before a field was renamed runs again
            return None
        return cls(**values)

    @classmethod
    def revive(cls, path: pathlib.Path, expected: str) -> Self | None:
        """Rebuilds a product written as JSON; nothing is unpickled.

        Args:
            path: The JSON file.
            expected: The digest the stage record names.

        Returns:
            The product, or None when a signing key is set (a keyed resume
            reads only signed envelopes), the file is not this product's
            JSON or the rebuilt product does not digest to `expected`.
        """
        stored = None
        if signing.Signer.keying(None) is None:
            try:
                stored = json.loads(path.read_bytes())
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                # handled: returns None, so the stage runs again on resume
                stored = None
        if not isinstance(stored, dict) or stored.get("product") != (
            cls.__name__
        ):
            return None
        try:
            made = cls.rebuild(stored.get("record"))
        except (KeyError, TypeError, ValueError, errors.ScmleError):
            # handled: a malformed record runs its stage again
            return None
        written = None if made is None else made.text()
        if made is None or written is None:
            return None
        return made if made.identify(written) == expected else None


@dataclasses.dataclass(frozen=True)
class Derived(Product):
    """A product its stage makes again on resume; only its digest is kept."""

    @abc.abstractmethod
    def summary(self) -> object:
        """What the product was derived from, as JSON-ready data.

        Entries whose key ends in `TIMING` or is one of `READINGS` are
        left out of the digest.

        Returns:
            Data that is equal in every process exactly when the product's
            inputs are.
        """

    def save(self, path: pathlib.Path) -> str:  # noqa: ARG002 -- Product.save
        """Digests the summary; nothing is written.

        Args:
            path: Unused: a derived product is never written.

        Returns:
            The digest of the canonical JSON of `summary`, durations and
            readings left out.
        """
        return Canon(value=self.summary()).digest()

    @classmethod
    def load(
        cls,
        path: pathlib.Path,  # noqa: ARG003 -- Product.load
        expected: str,  # noqa: ARG003 -- Product.load
    ) -> None:
        """A derived product is never loaded: its stage runs again.

        Args:
            path: Unused.
            expected: Unused.
        """
        return
