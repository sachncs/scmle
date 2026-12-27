"""Draft statuses, slot thresholds, the request and the framing result."""

from collections.abc import Mapping
import dataclasses
import hashlib
import re
from typing import Any
from typing import ClassVar

from scmle.assurance.charter import contracts
from scmle.assurance.framing import provenance
import scmle.assurance.framing.questions
from scmle.contracts import records
from scmle.contracts import signing

ISSUED = "issued"
WITH_QUESTIONS = "issued_with_questions"
REFUSED = "refused"
MAX_TARGET_MISSING = 0.2
MIN_DISTINCT_VALUES = 2
MIN_SUBSTRING_CHARS = 4
MIN_POPULATION_SHARE = 0.01
UNIT_DUPLICATE_TOLERANCE = 0.01
TARGET_WORDS = ("target", "label", "outcome", "y")
CAUSAL_WORDS = re.compile(
    r"\b(cause|causal|effect of|impact of|because of|treatment effect)\b",
    re.IGNORECASE,
)
BACKTICKED = re.compile(r"`([^`]+)`")
UNSPECIFIED = "unspecified (open question)"
CRITICAL_FIELDS = ("target", "prediction_moment", "unit")
MAX_MOMENT_VIOLATIONS = 0
COST_RANGE = (0.05, 0.5)


@dataclasses.dataclass(frozen=True, slots=True)
class Offer:
    """What the data source offers.

    Attributes:
        uri: Where the data lives.
        columns: Column names the source has.
        key: Declared key columns, if any.
        time: Column holding when the outcome is known, if any.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    uri: str
    columns: tuple[str, ...]
    key: tuple[str, ...] = ()
    time: str | None = None

    @classmethod
    def decode(cls, record: Mapping[str, Any]) -> "Offer":
        """Builds the description from a stored JSON object.

        Args:
            record: A mapping with `uri` and `columns`, and optionally `key`
                and `time`.

        Returns:
            The description. A missing `uri` or `columns` raises `KeyError`.
        """
        layout = records.Version(cls.current, cls.__name__).load(record)
        return cls(
            uri=str(layout["uri"]),
            columns=tuple(layout["columns"]),
            key=tuple(layout.get("key", ())),
            time=layout.get("time"),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Request:
    """A plain-language request and the source it is about.

    Attributes:
        text: The request in plain language.
        source: What the data source offers.
    """

    text: str
    source: Offer


@dataclasses.dataclass(frozen=True, slots=True)
class Probe:
    """One LLM-free check of a draft against `X`.

    Attributes:
        name: The check.
        ok: Whether it passed.
        blocking: Whether a failure stops the draft.
        detail: Counts behind the result.
    """

    name: str
    ok: bool
    blocking: bool
    detail: str

    def encode(self) -> dict[str, Any]:
        """Returns the check as a JSON-ready record.

        Returns:
            A mapping of every field to its value.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True)
class Draft:
    """The result of `frame`.

    Attributes:
        status: `issued`, `issued_with_questions` or `refused`.
        charter: The unsigned draft charter, or None when refused.
        fields: Source of each drafted field.
        checks: Data-side checks.
        questions: Tipping-point questions for a person.
        robust: Unknowns whose plausible range leaves the verdict unchanged.
        pending: Slots left at a placeholder, to be answered.
        baseline: The baseline measured on `X`, if a decision column exists.
        refusal: Why the draft was refused, if it was.
        llm: Model id, prompt, raw samples, hash and ambiguity, if used.
        discarded: What was dropped and why (the LLM path, for example).
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    status: str
    charter: contracts.Charter | None
    fields: dict[str, provenance.Filling]
    checks: tuple[Probe, ...]
    questions: tuple[scmle.assurance.framing.questions.Question, ...]
    robust: tuple[dict[str, Any], ...]
    pending: tuple[str, ...]
    baseline: dict[str, Any] | None
    refusal: dict[str, Any] | None
    llm: dict[str, Any] | None
    discarded: tuple[str, ...]

    def encode(self) -> dict[str, Any]:
        """Returns the `framing_draft.json` document.

        Returns:
            A JSON-ready mapping of the status, the charter and its hash
            (both None when refused), the source of each field, the checks,
            the open items, the LLM record, what was discarded, and a label
            that the draft is unverified.
        """
        return {
            records.KEY: self.current,
            "status": self.status,
            "charter": None if self.charter is None else self.charter.encode(),
            "charter_hash": (
                None if self.charter is None else self.charter.digest
            ),
            "fields": {k: v.value for k, v in sorted(self.fields.items())},
            "checks": [c.encode() for c in self.checks],
            "pending": list(self.pending),
            "llm": self.llm,
            "discarded": list(self.discarded),
            "label": (
                "a drafted charter is a draft: nothing here shows it is "
                "correct; llm fields are unverified until a person signs"
            ),
        }

    @property
    def sha(self) -> str:
        """The SHA-256 hex digest of the stored draft document."""
        return hashlib.sha256(
            signing.Signer.canonicalise(self.encode())
        ).hexdigest()
