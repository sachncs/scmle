"""Signed records a person hands the loop: replies and envelopes."""

import abc
from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import hmac
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import signing
from scmle.governance.deployment_ledger import kinds

logger = logging.getLogger(__name__)


class Grant(abc.ABC):
    """What a signed reply and a signed envelope share.

    The signature covers every field but itself, in the stored layout.
    HMAC is symmetric: whoever can verify can also sign, so the verifier
    must keep the key where the system cannot read it.

    Attributes:
        current: The one schema version replies and envelopes read and
            write.
        noun: The record's name in a refusal of a blank field.
        term: The record's name in a refusal of its stored fields.
        required: The text fields that may not be blank.
    """

    __slots__ = ()

    current: ClassVar[int] = 2
    noun: ClassVar[str]
    term: ClassVar[str]
    required: ClassVar[tuple[str, ...]]

    signature: str
    date: str
    expires: str

    @staticmethod
    def thumbprint(key: str | bytes) -> str:
        """A short public fingerprint of a signing key (never the key).

        Args:
            key: The signing key.

        Returns:
            The first 16 hex characters of a domain-separated SHA-256 of the
            key; it cannot be used to recover the key.
        """
        raw = key.encode() if isinstance(key, str) else key
        return hashlib.sha256(b"scmle-key-fingerprint:" + raw).hexdigest()[:16]

    @staticmethod
    def parse(value: str, name: str) -> datetime.date:
        """Parses an ISO 8601 calendar date, normally ``YYYY-MM-DD``.

        Args:
            value: The text to parse; whatever `datetime.date.fromisoformat`
                accepts, which is wider than ``YYYY-MM-DD``.
            name: The field name, for the error message.

        Returns:
            The date.

        Raises:
            MisuseError: If `value` is not a string that
                `datetime.date.fromisoformat` accepts.
        """
        try:
            return datetime.date.fromisoformat(value)
        except (TypeError, ValueError) as error:
            raise kinds.MisuseError(f"{name} must be YYYY-MM-DD") from error

    def require(self) -> None:
        """Refuses a blank required text field.

        Raises:
            MisuseError: If a field in `required` is blank.
        """
        for name in self.required:
            if not str(getattr(self, name)).strip():
                raise kinds.MisuseError(f"{self.noun} {name} is required")

    def window(self) -> None:
        """Checks the dates and the schema version.

        Raises:
            MisuseError: If a date is not ``YYYY-MM-DD`` or the expiry is
                before the date.
            InputError: If the stored schema version is not the current one.
        """
        issued = self.parse(self.date, "date")
        if self.parse(self.expires, "expires") < issued:
            raise kinds.MisuseError("expires is before the date")
        records.Version(self.current, "ledger").check(
            self.preimage()["schema_version"]
        )

    @abc.abstractmethod
    def preimage(self) -> dict[str, Any]:
        """The signed content.

        Returns:
            The record's fields in its stored layout, without the signature.
        """

    def encode(self) -> dict[str, Any]:
        """The full record.

        Returns:
            The signed content plus the signature.
        """
        return {**self.preimage(), "signature": self.signature}

    @classmethod
    def coerce(cls, values: Mapping[str, Any]) -> dict[str, Any]:
        """Turns stored or given values into the record's field types.

        Args:
            values: The record's fields.

        Returns:
            The fields, unchanged here.
        """
        return dict(values)

    @classmethod
    def create(cls, key: str | bytes, **fields: Any) -> Self:
        """Builds and signs a record with `key` (the person's key).

        Args:
            key: Signing key; its fingerprint becomes `key_id`.
            **fields: The other fields, all of them required except
                `signature`; they are validated as in construction.

        Returns:
            The signed record.
        """
        unsigned = cls(key_id=cls.thumbprint(key), **cls.coerce(fields))  # type: ignore[call-arg]
        signature = signing.Signer(key=key).mac(unsigned.preimage())
        return dataclasses.replace(unsigned, signature=signature)  # type: ignore[type-var]

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> Self:
        """Rebuilds a record from `encode`.

        Args:
            record: A mapping as produced by `encode`.

        Returns:
            The record.

        Raises:
            MisuseError: If the version is unknown, or the fields differ from
                the record's fields or fail the checks of construction.
        """
        try:
            values = records.Version(cls.current, "ledger").load(record)
        except errors.InputError as error:
            raise kinds.MisuseError(str(error)) from error
        names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
        if set(values) != names:
            raise kinds.MisuseError(f"unexpected or missing {cls.term} fields")
        return cls(**cls.coerce(values))

    def verify(self, key: str | bytes) -> bool:
        """Whether the signature matches under `key`.

        Args:
            key: The verification key.

        Returns:
            True if the record is signed, was made with a key of this
            fingerprint and the signature matches its content.
        """
        content = self.preimage()
        if not self.signature or content["key_id"] != self.thumbprint(key):
            return False
        expected = signing.Signer(key=key).mac(content)
        return hmac.compare_digest(self.signature, expected)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attestation(Grant):
    """A person's signed reply to one escalation.

    The fields are a domain owner's sign-off: who, in what role, on
    what date, for what scope. The signature covers every
    other field, so a reply cannot be moved to another question, scope or
    date. The ledger refuses the fingerprints of keys the system declared
    as its own.

    Attributes:
        escalation: The escalation answered.
        digests: `question`, the hash of that escalation's question.
        decision: What the person decides.
        statement: What the person asserts.
        evidence: Ticket, log table or document id.
        role: The person's role.
        attestor: The person.
        date: Date of the reply.
        scope: Model version hash and stream id the reply applies to.
        expires: Last day the reply is valid.
        key_id: Fingerprint of the signing key.
        signature: HMAC-SHA256 of the other fields.
        schema_version: The layout the reply is stored (and signed) in.
    """

    noun: ClassVar[str] = "attestation"
    term: ClassVar[str] = "reply"
    required: ClassVar[tuple[str, ...]] = (
        "escalation",
        "statement",
        "evidence",
        "role",
        "attestor",
        "scope",
        "key_id",
    )

    escalation: str
    digests: Mapping[str, str]
    decision: kinds.Reply
    statement: str
    evidence: str
    role: str
    attestor: str
    date: str
    scope: str
    expires: str
    key_id: str
    signature: str = ""
    schema_version: int = Grant.current

    def __post_init__(self) -> None:
        """Validates the record's shape.

        Raises:
            MisuseError: If a required text field is blank, the
                decision is not a `Reply`, a date is not
                ``YYYY-MM-DD``, or the expiry is before the date.
            InputError: If `schema_version` is not the current version.
        """
        self.require()
        if not str(self.digests.get("question", "")).strip():
            raise kinds.MisuseError("attestation digests.question is required")
        if not isinstance(self.decision, kinds.Reply):
            raise kinds.MisuseError("decision must be a Reply")
        self.window()

    def preimage(self) -> dict[str, Any]:
        """The signed content.

        Returns:
            The record's fields in its stored layout, with the decision as
            text and without the signature.
        """
        record = dataclasses.asdict(self)
        record["decision"] = self.decision.value
        record["digests"] = dict(self.digests)
        del record["signature"]
        return record

    @classmethod
    def coerce(cls, values: Mapping[str, Any]) -> dict[str, Any]:
        """Reads the decision as a `Reply` and the digests as a dict.

        Args:
            values: The reply's fields; `decision` may be its text value.

        Returns:
            The fields with typed `decision` and `digests`.

        Raises:
            KeyError: If `decision` or `digests` is missing.
            ValueError: If `decision` is not a `Reply` value.
        """
        return {
            **values,
            "decision": kinds.Reply(values["decision"]),
            "digests": dict(values["digests"]),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Envelope(Grant):
    """Authority a person signs in advance for actions off the never list.

    The never list (`scmle.governance.never_list`) stays as it is: an
    envelope cannot name any of its actions, only the actions in
    `ENVELOPE_ACTIONS`. It bounds what the unattended controller may do by
    action, scope, count and time, and the signature covers every other
    field. The ledger refuses the fingerprints of keys the system declared
    as its own.

    Attributes:
        identifier: Identifier, unique in the ledger.
        limits: For each permitted action, how many times it may be used.
        statement: What the person authorises, in words.
        role: The person's role.
        attestor: The person.
        date: First day the envelope is valid.
        scope: Model version hash and stream id it applies to.
        expires: Last day the envelope is valid.
        key_id: Fingerprint of the signing key.
        signature: HMAC-SHA256 of the other fields.
        schema_version: The layout the envelope was stored (and signed) in.
    """

    noun: ClassVar[str] = "envelope"
    term: ClassVar[str] = "envelope"
    required: ClassVar[tuple[str, ...]] = (
        "identifier",
        "statement",
        "role",
        "attestor",
        "scope",
        "key_id",
    )

    identifier: str
    limits: Mapping[str, int]
    statement: str
    role: str
    attestor: str
    date: str
    scope: str
    expires: str
    key_id: str
    signature: str = ""
    schema_version: int = Grant.current

    def __post_init__(self) -> None:
        """Validates the record's shape.

        Raises:
            MisuseError: If a required text field is blank, no action
                is permitted, an action cannot be put in an envelope, a limit is
                not a positive integer, a date is not ``YYYY-MM-DD``, or the
                expiry is before the date.
            InputError: If `schema_version` is not the current version.
        """
        self.require()
        if not self.limits:
            raise kinds.MisuseError("an envelope permits at least one action")
        for action, raw in self.limits.items():
            limit: object = raw  # may be any value from a record
            if action not in kinds.ENVELOPE_ACTIONS:
                raise kinds.MisuseError(
                    f"{action!r} cannot be put in an envelope; only "
                    f"{list(kinds.ENVELOPE_ACTIONS)} can"
                )
            if (
                isinstance(limit, bool)
                or not isinstance(limit, int)
                or limit < 1
            ):
                raise kinds.MisuseError(
                    f"the limit for {action!r} must be a positive integer"
                )
        self.window()

    def preimage(self) -> dict[str, Any]:
        """The signed content.

        Returns:
            The record's fields in its stored layout, without the signature.
        """
        record = dataclasses.asdict(self)
        record["limits"] = dict(self.limits)
        del record["signature"]
        return record
