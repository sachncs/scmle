"""The declared specification grid and a cached, resumable runner.

The charter declares the defensible analysis choices before any result
exists (`Charter.multiverse`); its hash covers them, so adding an
option after exploration changes the charter hash. This module enumerates the
declared grid, picks a seeded subset when the grid is larger than the size
the run can afford, and evaluates a function over the specifications.

Everything is deterministic under a fixed seed: the order of specifications
and the subset depend only on the declaration and the seed. Results are
cached by ``(finding, specification hash, seed)`` so an interrupted run can
resume, and a time budget skips the remaining specifications and records
them, never silently.

Stability is relative to the declared set; it is not a claim about all
defensible analyses.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import itertools
import json
import logging
from pathlib import Path
import time

from scmle.assurance.charter import contracts
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DEFAULT_MAX_SPECS = 12


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Specification:
    """One point of the grid: an option for every declared choice.

    Attributes:
        values: (choice, option) pairs sorted by choice name.
    """

    values: tuple[tuple[str, str], ...]

    @staticmethod
    def digest(payload: object) -> str:
        """Hashes a value through its canonical JSON form.

        Args:
            payload: A JSON-serialisable value.

        Returns:
            The hex SHA-256 of the JSON text with sorted keys and no spaces.
        """
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def sha256(self) -> str:
        """The hex SHA-256 of the specification's (choice, option) pairs."""
        return self.digest([list(pair) for pair in self.values])

    def encode(self) -> dict[str, str]:
        """Converts the specification to a dictionary.

        Returns:
            Choice name to the option chosen.
        """
        return dict(self.values)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Grid:
    """The specifications to run.

    Attributes:
        specs: The default specification first, then the others in a fixed
            seeded order.
        total: Size of the full declared grid.
        digest: Hash of the declared choices.
        subset: Whether `specs` is a seeded subset of the full grid.
    """

    specs: tuple[Specification, ...]
    total: int
    digest: str
    subset: bool

    @property
    def default(self) -> Specification:
        """The primary analysis: every choice at its default."""
        return self.specs[0]

    @staticmethod
    def fingerprint(choices: Sequence[contracts.Choice]) -> str:
        """Hashes the declared choices.

        Args:
            choices: The declared choices.

        Returns:
            The hex SHA-256 of the choices sorted by name, so independent of
            their order.
        """
        return Specification.digest(
            sorted(
                (c.encode() for c in choices),
                key=lambda record: record["name"],
            )
        )

    def downgrade(
        self, used: str, tier: qualification.Tier
    ) -> qualification.Tier:
        """Downgrades the tier when the grid used differs from this one.

        Adding a specification after exploration is a charter amendment; the
        result is then `unverified` whatever it was.

        Args:
            used: Hash of the grid that was run; this grid's `digest` is the
                hash declared in the charter.
            tier: The tier reached before this check.

        Returns:
            `tier` when the two hashes are equal, otherwise
            `Tier.UNVERIFIED`.
        """
        if self.digest == used:
            return tier
        logger.info("tier downgraded: the grid run differs from the charter")
        return qualification.Tier.UNVERIFIED

    @classmethod
    def universe(
        cls,
        choices: Sequence[contracts.Choice],
        seed: int,
        limit: int = DEFAULT_MAX_SPECS,
    ) -> "Grid":
        """Enumerates the declared grid, or a seeded subset of fixed size.

        Args:
            choices: Declared choices (distinct names).
            seed: Seed that orders the subset.
            limit: Largest number of specifications to run, at least 1.

        Returns:
            The grid. The default specification is always included.

        Raises:
            InputError: On repeated choice names, or when `limit` is not an
                integer of at least 1.
        """
        qualification.Field(name="limit").count(limit, minimum=1)
        ordered = sorted(choices, key=lambda c: c.name)
        if len({c.name for c in ordered}) != len(ordered):
            logger.debug("grid refused: repeated choice names")
            raise errors.InputError("choice names must be distinct")
        names = [c.name for c in ordered]
        everything = [
            Specification(values=tuple(zip(names, combo, strict=True)))
            for combo in itertools.product(*(c.options for c in ordered))
        ]
        default = Specification(
            values=tuple((c.name, c.default) for c in ordered)
        )
        others = sorted(
            (s for s in everything if s != default),
            key=lambda s: Specification.digest([seed, s.sha256]),
        )
        chosen = (default, *others[: limit - 1])
        return cls(
            specs=chosen,
            total=len(everything),
            digest=cls.fingerprint(ordered),
            subset=len(chosen) < len(everything),
        )


class Memo:
    """Results keyed by ``(finding, specification hash, seed)``.

    The cache is a plain mapping that can be saved to JSON and loaded again,
    which makes a long multiverse run resumable.
    """

    def __init__(
        self, items: Mapping[str, Mapping[str, float]] | None = None
    ) -> None:
        """Creates a cache, optionally from stored items.

        Args:
            items: Cache key to stored result, as written by `save`. None
                starts an empty cache.
        """
        self.items: dict[str, dict[str, float]] = {
            key: dict(value) for key, value in (items or {}).items()
        }

    @staticmethod
    def key(finding: str, spec: Specification, seed: int) -> str:
        """Builds the cache key.

        Args:
            finding: Name of the finding.
            spec: The specification.
            seed: Run seed.

        Returns:
            The key `finding|specification hash|seed`.
        """
        return f"{finding}|{spec.sha256}|{seed}"

    def get(
        self, finding: str, spec: Specification, seed: int
    ) -> dict[str, float] | None:
        """Looks up a stored result.

        Args:
            finding: Name of the finding.
            spec: The specification.
            seed: Run seed.

        Returns:
            The stored result, or None when there is none.
        """
        return self.items.get(self.key(finding, spec, seed))

    def put(
        self,
        finding: str,
        spec: Specification,
        seed: int,
        result: Mapping[str, float],
    ) -> None:
        """Stores a result, replacing any earlier one under the same key.

        Args:
            finding: Name of the finding.
            spec: The specification.
            seed: Run seed.
            result: The numbers to store; a copy is kept.
        """
        self.items[self.key(finding, spec, seed)] = dict(result)

    def save(self, path: Path) -> None:
        """Writes the cache as stable JSON.

        Args:
            path: The file to write; it is overwritten.
        """
        path.write_text(
            json.dumps(self.items, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: Path) -> "Memo":
        """Reads a cache written by `save`.

        Args:
            path: The file to read.

        Returns:
            The cache, empty when `path` is not a file.
        """
        if not path.is_file():
            return cls()
        return cls(json.loads(path.read_text(encoding="utf-8")))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sweep:
    """What a run over the grid produced.

    Attributes:
        results: Specification hash to the evaluated result.
        skipped: (specification hash, reason) for every specification that
            was not evaluated.
        cached: How many results came from the cache.
        seconds: Wall time spent evaluating.
    """

    results: dict[str, dict[str, float]]
    skipped: tuple[tuple[str, str], ...]
    cached: int
    seconds: float

    @classmethod
    def run(
        cls,
        grid: Grid,
        evaluate: Callable[[Specification], Mapping[str, float]],
        *,
        finding: str,
        seed: int,
        cache: Memo | None = None,
        budget: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> "Sweep":
        """Evaluates every specification of the grid.

        Args:
            grid: The specifications.
            evaluate: Maps a specification to numbers. It must be
                deterministic given the specification and the seed.
            finding: Name of the finding, part of the cache key.
            seed: Run seed, part of the cache key.
            cache: Optional cache; hits are not re-evaluated.
            budget: Seconds allowed. Once spent, the remaining
                specifications are skipped and recorded.
            clock: Monotonic clock, replaceable in tests.

        Returns:
            The results and the specifications that were skipped.
        """
        start = clock()
        results: dict[str, dict[str, float]] = {}
        skipped: list[tuple[str, str]] = []
        hits = 0
        for spec in grid.specs:
            stored = None if cache is None else cache.get(finding, spec, seed)
            if stored is not None:
                results[spec.sha256] = stored
                hits += 1
                continue
            if budget is not None and clock() - start >= budget:
                skipped.append((spec.sha256, "time budget spent"))
                continue
            found = dict(evaluate(spec))
            results[spec.sha256] = found
            if cache is not None:
                cache.put(finding, spec, seed, found)
        if skipped:
            logger.warning(
                "time budget spent: %d specifications skipped", len(skipped)
            )
        return cls(
            results=results,
            skipped=tuple(skipped),
            cached=hits,
            seconds=clock() - start,
        )
