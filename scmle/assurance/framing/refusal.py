"""LLM slot-filling interface, ambiguity score and the refusal rule.

No LLM client ships with the package. A `Sampler` is the interface a
caller implements; `Replayer` replays recorded responses so tests make
no network call. `k` drafts are drawn, each slot gets a canonical value, and
the ambiguity score is

    A = max over critical slots of (1 - m_s),

with `m_s` the share of drafts agreeing with the modal value (mean pairwise
Jaccard for the population). The draft is refused when `A > tau`. `tau` is the
largest value whose upper Clopper-Pearson bound on the error rate among
accepted drafts, on a calibration split, is at most `epsilon`. Self-
consistency is agreement, not correctness: a consistently wrong model passes.
Refusal protects only as far as disagreement predicts error, which the
held-out corpus measures. No such corpus ships with the package, so no `tau`
is on file and the LLM path is descriptive.
"""

from collections import Counter
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import itertools
import logging
import re
from typing import Any
from typing import ClassVar
from typing import Protocol
from typing import Self

import numpy
import pandas
from scipy import stats

from scmle.contracts import errors
from scmle.contracts import signing

logger = logging.getLogger(__name__)

CRITICAL_SLOTS = ("target", "prediction_moment", "unit", "population")
SLOT_NAMES = (
    "question",
    "target",
    "prediction_moment",
    "unit",
    "population",
    "deployment_population",
    "summary_measure",
)
DEFAULT_K = 10
DEFAULT_EPSILON = 0.05
PREDICATE = re.compile(
    r"^\s*(\w+)\s*(==|!=|<=|>=|<|>)\s*('[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?)\s*$"
)


class Sampler(Protocol):
    """Draws slot proposals for a request (an LLM adapter)."""

    model: str

    def sample(self, prompt: str, index: int) -> Mapping[str, Any]:
        """Returns one JSON-like proposal for the draw `index`.

        Args:
            prompt: The prompt text.
            index: Position of the draw among the `k` draws.

        Returns:
            A mapping from slot name to proposed value.
        """
        ...


class Replayer:
    """Replays recorded proposals; never touches the network."""

    def __init__(
        self, model_id: str, recorded: Sequence[Mapping[str, Any]]
    ) -> None:
        """Stores the proposals, served in order of draw index.

        Args:
            model_id: Name of the model the proposals are attributed to.
            recorded: The proposals, one per draw.
        """
        self.model = model_id
        self.recorded = [dict(r) for r in recorded]

    def sample(self, prompt: str, index: int) -> Mapping[str, Any]:  # noqa: ARG002 -- implements the Sampler protocol
        """Returns the recorded proposal for `index`.

        Args:
            prompt: The prompt text (not used; the replay is fixed).
            index: Position of the draw.

        Returns:
            The proposal recorded at position `index`.

        Raises:
            ConfigError: If fewer than `index + 1` proposals were recorded.
        """
        if index >= len(self.recorded):
            logger.debug("refused a draw past the recorded samples")
            raise errors.ConfigError("no recorded sample for this draw")
        return self.recorded[index]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Poll:
    """One prompt put to a sampler, and the drafts it returns.

    Attributes:
        sampler: The source of proposals.
        prompt: The prompt text, hashed with the samples into the draft.
    """

    sampler: Sampler
    prompt: str

    @classmethod
    def instruct(
        cls, sampler: Sampler, text: str, columns: Sequence[str]
    ) -> Self:
        """Builds the prompt asking `sampler` for the charter slots as JSON.

        Args:
            sampler: The source of proposals.
            text: The request in plain language.
            columns: Names of the data columns, listed in the prompt.

        Returns:
            The poll, holding the prompt.
        """
        prompt = (
            "Fill these charter slots as JSON: "
            + ", ".join(SLOT_NAMES)
            + ". Columns: "
            + ", ".join(columns)
            + ". Request: "
            + text
        )
        return cls(sampler=sampler, prompt=prompt)

    def draw(self, k: int = DEFAULT_K) -> list[dict[str, Any]]:
        """Draws `k` proposals and keeps only the known slot names in each.

        Args:
            k: Number of draws.

        Returns:
            One mapping per draw, holding only the entries whose key is in
            `SLOT_NAMES`.
        """
        out = []
        for index in range(k):
            proposal = self.sampler.sample(self.prompt, index)
            out.append({s: proposal[s] for s in SLOT_NAMES if s in proposal})
        return out

    def digest(self, samples: Sequence[Any]) -> str:
        """Hashes the model id, the prompt and the raw samples together.

        Args:
            samples: The raw proposals.

        Returns:
            The SHA-256 hex digest of their canonical payload.
        """
        body = {
            "model": self.sampler.model,
            "prompt": self.prompt,
            "samples": list(samples),
        }
        return hashlib.sha256(signing.Signer.canonicalise(body)).hexdigest()


class Slot:
    """A charter slot as the drafts propose it, compared as plain text.

    A subclass names the slot it handles and overrides how a proposal is
    made canonical and how agreement is measured; it registers itself.

    Attributes:
        frame: The data the proposals refer to.
        kinds: The subclass handling each named slot.
        name: The slot a subclass handles.
    """

    kinds: ClassVar[dict[str, type["Slot"]]] = {}
    name: ClassVar[str] = ""

    def __init__(self, frame: pandas.DataFrame) -> None:
        """Binds the slot to the data its proposals refer to.

        Args:
            frame: The data, used to evaluate a population predicate.
        """
        self.frame = frame

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers a subclass under the slot it names.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        Slot.kinds[cls.name] = cls

    @classmethod
    def named(cls, name: str, frame: pandas.DataFrame) -> "Slot":
        """Returns the handler of the slot `name`.

        Args:
            name: The slot name.
            frame: The data the proposals refer to.

        Returns:
            The registered subclass for `name`, or a plain-text slot.
        """
        return Slot.kinds.get(name, Slot)(frame)

    def canonical(self, value: Any) -> Any:
        """Puts a proposed value in a canonical, hashable form.

        Args:
            value: The proposed value.

        Returns:
            The text of the value, or None if it is None.
        """
        return None if value is None else str(value)

    def agree(
        self, raw: Sequence[Any], canon: Sequence[Any]
    ) -> tuple[float, Any]:
        """Measures how far the drafts agree, and picks the value kept.

        Args:
            raw: The proposed values, one per draft.
            canon: Their canonical forms, in the same order.

        Returns:
            The share of drafts holding the most common canonical value,
            and the first raw form of that value.
        """
        modal, hits = Counter(canon).most_common(1)[0]
        kept = next(r for r, c in zip(raw, canon, strict=True) if c == modal)
        return hits / len(canon), kept


class Unit(Slot):
    """The unit slot: one or more key columns, compared as a sorted tuple."""

    name: ClassVar[str] = "unit"

    def canonical(self, value: Any) -> Any:
        """Puts the proposed key columns in sorted order.

        Args:
            value: A column name, or a sequence of them.

        Returns:
            The sorted tuple of column names.
        """
        keys = [value] if isinstance(value, str) else list(value or [])
        return tuple(sorted(str(k) for k in keys))


class Population(Slot):
    """The population slot: a predicate, compared by the rows it selects."""

    name: ClassVar[str] = "population"

    def members(self, predicate: Any) -> frozenset[int] | None:
        """Row positions a simple predicate selects, or None if invalid.

        The grammar is `column op literal` joined by `and`; anything else
        is rejected, so a proposal is never evaluated as code.

        Args:
            predicate: The predicate text; empty, None, `true` and `all`
                select every row.

        Returns:
            The positions of the selected rows, or None if a part does not
            match the grammar, names a missing column, or compares a column
            to a value of an incompatible type.
        """
        frame = self.frame
        text = str(predicate or "").strip()
        mask = numpy.ones(len(frame), dtype=bool)
        if text and text.lower() not in {"true", "all"}:
            for part in re.split(r"\s+and\s+", text):
                match = PREDICATE.match(part)
                if match is None or match.group(1) not in frame.columns:
                    return None
                column, op, raw = match.groups()
                value: Any = raw[1:-1] if raw[0] in "'\"" else float(raw)
                series = frame[column]
                try:
                    mask &= {
                        "==": series == value,
                        "!=": series != value,
                        "<": series < value,
                        "<=": series <= value,
                        ">": series > value,
                        ">=": series >= value,
                    }[op].to_numpy()
                except TypeError:
                    # handled: incompatible comparison returns None,
                    # documented as invalid predicate
                    return None
        return frozenset(int(i) for i in numpy.flatnonzero(mask))

    @staticmethod
    def jaccard(first: frozenset[int], second: frozenset[int]) -> float:
        """Computes the Jaccard similarity of two row sets.

        Args:
            first: One set of row positions.
            second: The other set.

        Returns:
            The size of the intersection over the size of the union, or 1.0
            for two empty sets.
        """
        union = len(first | second)
        return 1.0 if union == 0 else len(first & second) / union

    def canonical(self, value: Any) -> Any:
        """Evaluates the proposed predicate on the data.

        Args:
            value: The predicate text.

        Returns:
            The set of selected row positions, or None if the predicate is
            invalid.
        """
        return self.members(value)

    def agree(
        self, raw: Sequence[Any], canon: Sequence[Any]
    ) -> tuple[float, Any]:
        """Measures agreement as the mean pairwise Jaccard of the row sets.

        Args:
            raw: The proposed predicates, one per draft.
            canon: Their row sets (None where invalid), in the same order.

        Returns:
            The mean pairwise Jaccard similarity of the valid row sets,
            scaled by the share of valid drafts (0 when none is valid), and
            the first proposal that parses (None if none does).
        """
        sets = [c for c in canon if c is not None]
        invalid = len(canon) - len(sets)
        pairs = list(itertools.combinations(sets, 2))
        mean = (
            float(numpy.mean([self.jaccard(p, q) for p, q in pairs]))
            if pairs
            else 1.0
        )
        share = mean * len(sets) / len(canon) if canon else 0.0
        if invalid == len(canon):
            share = 0.0
        first = next(
            (r for r, c in zip(raw, canon, strict=True) if c is not None),
            None,
        )
        return share, first


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Consensus:
    """Modal slot values across the drafts, and the ambiguity score.

    Attributes:
        values: Modal raw value per slot (population: first modal draw).
        agreement: `m_s` per critical slot.
        ambiguity: `A`, the largest disagreement on a critical slot.
        conflicts: Critical slots with disagreement above zero.
    """

    values: dict[str, Any]
    agreement: dict[str, float]
    ambiguity: float
    conflicts: tuple[str, ...]

    @classmethod
    def reach(
        cls, frame: pandas.DataFrame, samples: Sequence[Mapping[str, Any]]
    ) -> Self:
        """Computes canonical values, agreement and ambiguity of `samples`.

        Args:
            frame: The data, used to evaluate population predicates.
            samples: The proposals drawn for one request.

        Returns:
            The raw value of each slot (the most common canonical value's
            first raw form; for `population`, the first proposal that
            parses), the agreement `m_s` of each critical slot, the
            ambiguity score (the largest `1 - m_s`), and the critical slots
            whose agreement is below 1.

        Raises:
            ValueError: If there are no samples.
        """
        if not samples:
            logger.debug("refused a consensus over no samples")
            raise errors.InputError("at least one sample is needed")
        values: dict[str, Any] = {}
        agreement: dict[str, float] = {}
        for name in SLOT_NAMES:
            slot = Slot.named(name, frame)
            raw = [s.get(name) for s in samples]
            share, values[name] = slot.agree(
                raw, [slot.canonical(v) for v in raw]
            )
            if name in CRITICAL_SLOTS:
                agreement[name] = share
        ambiguity = max(1.0 - m for m in agreement.values())
        conflicts = tuple(s for s, m in agreement.items() if m < 1.0)
        return cls(
            values=values,
            agreement=agreement,
            ambiguity=ambiguity,
            conflicts=conflicts,
        )

    def refuse(self, tau: float | None) -> bool:
        """Decides whether to refuse the draft.

        Args:
            tau: The calibrated largest accepted ambiguity, or None if there
                is none.

        Returns:
            True when there is no calibrated `tau` or the ambiguity exceeds
            it.
        """
        return tau is None or self.ambiguity > tau


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Calibration:
    """`tau` and the risk-coverage curve behind it.

    Attributes:
        tau: Largest ambiguity accepted, or None if no value met `epsilon`.
        epsilon: Tolerated error rate among accepted drafts.
        calibration: Problems in the calibration split.
        curve: (tau, coverage, error rate, CP upper bound) per candidate.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    tau: float | None
    epsilon: float
    calibration: int
    curve: tuple[tuple[float, float, float, float], ...]

    @staticmethod
    def ceiling(count: int, n: int, level: float = 0.95) -> float:
        """Computes a one-sided upper Clopper-Pearson bound on an error rate.

        Args:
            count: Number of errors observed.
            n: Number of trials.
            level: Confidence level of the bound.

        Returns:
            The upper bound; 1.0 when there are no trials or every trial is
            an error.
        """
        if n < 1:
            return 1.0
        if count >= n:
            return 1.0
        return float(stats.beta.ppf(level, count + 1, n - count))

    def encode(self) -> dict[str, Any]:
        """Returns the calibration as a JSON-ready record.

        Returns:
            The risk-coverage certificate: `tau`, `epsilon`,
            `calibration` and the curve as lists.
        """
        return {
            "tau": self.tau,
            "epsilon": self.epsilon,
            "calibration": self.calibration,
            "risk_coverage": [list(c) for c in self.curve],
        }
