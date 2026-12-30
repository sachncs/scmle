"""Draft statuses, slot thresholds, the request and the framing result."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any
from typing import ClassVar
from typing import Self

import pandas

from scmle.assurance.charter import contracts
from scmle.assurance.framing import costs
from scmle.assurance.framing import provenance
import scmle.assurance.framing.questions
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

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


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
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
    def decode(cls, record: Mapping[str, Any]) -> Self:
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


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """A plain-language request and the source it is about.

    Attributes:
        text: The request in plain language.
        source: What the data source offers.
    """

    text: str
    source: Offer

    @staticmethod
    def normalise(name: str) -> str:
        """Lower-cases a name and removes separators.

        Args:
            name: The name to normalise.

        Returns:
            The name in lower case with every non-word character and
            underscore removed.
        """
        return re.sub(r"[\W_]+", "", name.lower())

    @classmethod
    def linkage(
        cls, charter: contracts.Charter, columns: Sequence[str]
    ) -> dict[str, Any]:
        """Reports whether the charter's words name real columns.

        The report is descriptive: a name that matches no column is
        reported `unresolved`, never a failure, because the charter allows
        free text for these fields.

        Args:
            charter: The charter to check.
            columns: Column names of the data.

        Returns:
            A JSON-ready mapping with, for `target`, `prediction_moment` and
            `unit`, the text, the matching columns and a status of
            `resolved` or `unresolved`, and a `gating` flag that is always
            False.
        """
        known = {cls.normalise(c): c for c in columns}
        fields = {
            "target": charter.estimand.target,
            "prediction_moment": charter.estimand.moment,
            "unit": charter.unit,
        }
        out = {}
        for name, value in fields.items():
            parts = [p for p in re.split(r"[\s,;+&-]+", value) if p]
            hits = [
                known[cls.normalise(p)]
                for p in parts
                if cls.normalise(p) in known
            ]
            out[name] = {
                "text": value,
                "columns": hits,
                "status": "resolved" if hits else "unresolved",
            }
        return {"schema_version": 1, "fields": out, "gating": False}

    def mentioned(self) -> list[str]:
        """Finds the source columns that the request names.

        Returns:
            The columns whose normalised name is a word of the request, or,
            for names longer than four characters, appears anywhere in the
            normalised request. They keep the order of the source columns.
        """
        words = {self.normalise(w) for w in re.findall(r"[\w]+", self.text)}
        flat = self.normalise(self.text)
        return [
            c
            for c in self.source.columns
            if self.normalise(c) in words
            or (
                len(self.normalise(c)) > MIN_SUBSTRING_CHARS
                and self.normalise(c) in flat
            )
        ]

    def prefill(self, frame: pandas.DataFrame) -> dict[str, Any]:
        """Fills slots by rules from the request and the schema.

        Args:
            frame: The data sample, used to find datetime columns.

        Returns:
            The slots found: `target` (an explicit mention, a single column
            the request names, or a single column with a conventional target
            name), `prediction_moment` (the only datetime column other than
            the target-time column), `unit` (the declared primary key) and
            `question` (the request text). A slot that cannot be found is
            absent.
        """
        columns = list(self.source.columns)
        slots: dict[str, Any] = {}
        explicit = re.search(
            r"\b(?:target|label|predict(?:ing)?|outcome)\s*(?:column)?\s*[:=]?\s*`?(\w+)`?",
            self.text,
            re.IGNORECASE,
        )
        named = {self.normalise(c): c for c in columns}
        if explicit and self.normalise(explicit.group(1)) in named:
            slots["target"] = named[self.normalise(explicit.group(1))]
        else:
            hits = self.mentioned()
            if len(hits) == 1:
                slots["target"] = hits[0]
            else:
                fallback = [
                    c for c in columns if self.normalise(c) in TARGET_WORDS
                ]
                if len(fallback) == 1:
                    slots["target"] = fallback[0]
        stamps = [
            c
            for c in columns
            if c in frame.columns
            and pandas.api.types.is_datetime64_any_dtype(frame[c])
            and c != self.source.time
        ]
        if len(stamps) == 1:
            slots["prediction_moment"] = stamps[0]
        if self.source.key:
            slots["unit"] = list(self.source.key)
        slots["question"] = self.text.strip()
        return slots

    def assemble(
        self, slots: Mapping[str, Any], cost: costs.Tariff | None
    ) -> tuple[contracts.Charter, list[str]]:
        """Builds the unsigned charter, filling blanks with placeholders.

        Args:
            slots: The drafted slots. `unit`, `target` and
                `prediction_moment` must be present.
            cost: The costs, or None if none were supplied.

        Returns:
            The charter, and the names of the slots left at a placeholder.
            A missing required slot raises `KeyError`, and a record the
            charter rejects raises `ValueError` or `ConfigError`.
        """
        record = contracts.Charter.template()
        pending: list[str] = []
        blank: tuple[object, ...] = (None, "", [])
        fallbacks = {
            "population": f"all rows of {self.source.uri}",
            "summary_measure": UNSPECIFIED,
            "deployment_population": f"same as {self.source.uri}",
        }
        picked: dict[str, str] = {}
        for name, default in fallbacks.items():
            if name == "summary_measure" and cost:
                continue
            value = slots.get(name)
            if value in blank:
                pending.append(name)
                picked[name] = default
            else:
                picked[name] = str(value)
        kind = "causal" if CAUSAL_WORDS.search(self.text) else "predictive"
        unit = slots["unit"]
        record["question"] = slots.get("question") or UNSPECIFIED
        record["estimand"].update(
            kind=kind,
            population=picked["population"],
            target=str(slots["target"]),
            moment=str(slots["prediction_moment"]),
            intercurrent=[{"event": "none", "strategy": "not applicable"}],
            summary=(
                f"net benefit over thresholds [{cost.low}, {cost.high}]"
                if cost
                else picked["summary_measure"]
            ),
        )
        record["unit"] = (
            unit if isinstance(unit, str) else "-".join(map(str, unit))
        )
        record["population"] = picked["deployment_population"]
        pending.append("intercurrent_events")
        if cost is not None:
            record["costs"] = cost.encode()
        else:
            pending.append("cost_model")
        return contracts.Charter.decode(record), pending


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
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


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Draft:
    """The result of `Framer.frame`.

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
    robust: tuple[scmle.assurance.framing.questions.Robust, ...]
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

    @classmethod
    def refused(
        cls,
        reason: str,
        detail: Mapping[str, Any],
        checks: Sequence[Probe] = (),
        llm: dict[str, Any] | None = None,
        discarded: Sequence[str] = (),
    ) -> Self:
        """Builds a refused draft, with the reason on file.

        Args:
            reason: Why the draft was refused.
            detail: Further facts, stored with the reason.
            checks: The data-side checks run so far.
            llm: The LLM record, if the LLM path was used.
            discarded: What was dropped and why.

        Returns:
            A draft with status `refused`, no charter, and the reason and
            detail as its refusal.
        """
        logger.debug("framing refused: %s", reason)
        return cls(
            status=REFUSED,
            charter=None,
            fields={},
            checks=tuple(checks),
            questions=(),
            robust=(),
            pending=(),
            baseline=None,
            refusal={"reason": reason, **detail},
            llm=llm,
            discarded=tuple(discarded),
        )

    @staticmethod
    def dump(value: Any) -> str:
        """Serialises a value as stable JSON text, for artifacts.

        Args:
            value: The value to serialise. Sets and other values JSON cannot
                encode are converted with `list`.

        Returns:
            Indented JSON with sorted keys.
        """
        return json.dumps(value, indent=2, sort_keys=True, default=list)

    def emit(self, directory: str | Path) -> list[str]:
        """Writes the framing artifacts to a directory.

        The directory is created if needed. The files are the draft, the
        questions and, where they exist, the cost model, the baseline report
        and the refusal.

        Args:
            directory: Where to write.

        Returns:
            The sorted names of the files written.
        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        documents: dict[str, Any] = {"framing_draft.json": self.encode()}
        documents["framing_questions.json"] = {
            "questions": [q.encode() for q in self.questions],
            "robust": list(self.robust),
            "open_items": list(self.pending),
        }
        if self.charter is not None and self.charter.costs is not None:
            documents["decision_cost_model.json"] = self.charter.costs.encode()
        if self.baseline is not None:
            documents["baseline_report.json"] = self.baseline
        if self.refusal is not None:
            documents["framing_refusal.json"] = self.refusal
        for name, document in documents.items():
            (target / name).write_text(
                self.dump(document) + "\n", encoding="utf-8", newline="\n"
            )
        logger.debug("wrote %d framing artifact(s)", len(documents))
        return sorted(documents)
