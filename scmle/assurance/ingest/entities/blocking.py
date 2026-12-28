"""Compared fields and blocking passes that choose the pairs to compare."""

import abc
from collections.abc import Sequence
import dataclasses
import itertools
import logging
from typing import Any
from typing import ClassVar

import pandas

from scmle.assurance.ingest.entities.similarity import Text
from scmle.contracts import errors

logger = logging.getLogger(__name__)

MAX_BLOCK = 200


Pair = tuple[int, int]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Field:
    """A field to compare.

    Attributes:
        name: Column name.
        fuzzy: Use a three-level string comparison (disagree, similar,
            agree) instead of exact agreement.
    """

    name: str
    fuzzy: bool = True


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Pass(abc.ABC):
    """One blocking pass; each kind of key is a subclass.

    Attributes:
        field: Column the key is built from.
        kind: Name the pass is registered under.
        kinds: Every registered pass class, by kind.
    """

    kind: ClassVar[str] = ""
    kinds: ClassVar[dict[str, type["Pass"]]] = {}

    field: str

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a pass under its kind.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super(Pass, cls).__init_subclass__(**kwargs)
        if cls.kind:
            Pass.kinds[cls.kind] = cls

    @classmethod
    def build(cls, *, kind: str, field: str, size: int = 3) -> "Pass":
        """Builds the pass registered under a kind.

        Args:
            kind: `exact`, `prefix` or `soundex`.
            field: Column the key is built from.
            size: Prefix length, read only by a `prefix` pass.

        Returns:
            The pass.

        Raises:
            InputError: If no pass is registered under `kind`.
        """
        if kind not in cls.kinds:
            logger.debug("refused the unknown blocking kind %r", kind)
            raise errors.InputError(f"unknown blocking kind: {kind}")
        return cls.kinds[kind].make(field=field, size=size)

    @classmethod
    def make(cls, *, field: str, size: int) -> "Pass":
        """Builds this kind of pass from the shared settings.

        Args:
            field: Column the key is built from.
            size: Prefix length; ignored unless the kind reads it.

        Returns:
            The pass.
        """
        del size
        return cls(field=field)

    def key(self, value: Any) -> str:
        """Builds the block key of one value.

        Args:
            value: The field value of a record.

        Returns:
            The key for this pass; an empty string means the record is not
            blocked in this pass.
        """
        text = Text.normalize(value)
        if not text:
            return ""
        return self.code(text)

    @abc.abstractmethod
    def code(self, text: str) -> str:
        """Builds the key of a normalized, non-empty value.

        Args:
            text: The normalized value.

        Returns:
            The key for this pass.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Exact(Pass):
    """A pass keyed by the whole normalized value."""

    kind = "exact"

    def code(self, text: str) -> str:
        """Keys a value by itself.

        Args:
            text: The normalized value.

        Returns:
            The value.
        """
        return text


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Prefix(Pass):
    """A pass keyed by the first `size` characters of the value.

    Attributes:
        size: Prefix length.
    """

    kind = "prefix"

    size: int = 3

    @classmethod
    def make(cls, *, field: str, size: int) -> "Pass":
        """Builds a prefix pass of the given length.

        Args:
            field: Column the key is built from.
            size: Prefix length.

        Returns:
            The pass.
        """
        return cls(field=field, size=size)

    def code(self, text: str) -> str:
        """Keys a value by its prefix.

        Args:
            text: The normalized value.

        Returns:
            The first `size` characters.
        """
        return text[: self.size]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Soundex(Pass):
    """A pass keyed by the American Soundex code of the value."""

    kind = "soundex"

    def code(self, text: str) -> str:
        """Keys a value by its Soundex code.

        Args:
            text: The normalized value.

        Returns:
            The code, or an empty string when the value has no letters.
        """
        return Text(text).soundex()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Blocking:
    """Blocking passes that choose the record pairs to compare.

    Attributes:
        passes: The passes; a pair sharing a key in any of them is compared.
        limit: Largest block that is compared.
    """

    passes: Sequence[Pass]
    limit: int = MAX_BLOCK

    def pairs(self, records: pandas.DataFrame) -> tuple[list[Pair], int]:
        """Finds pairs of records sharing a block key in any pass.

        A block larger than `limit` is skipped whole and counted, because
        its pair count would dominate the work; the loss shows up in pair
        completeness, never silently.

        Args:
            records: One row per record.

        Returns:
            The sorted, distinct record-index pairs, and the number of blocks
            skipped as too big.
        """
        pairs: set[Pair] = set()
        skipped = 0
        for rule in self.passes:
            blocks: dict[str, list[int]] = {}
            for index, value in enumerate(records[rule.field].tolist()):
                key = rule.key(value)
                if key:
                    blocks.setdefault(key, []).append(index)
            for members in blocks.values():
                if len(members) > self.limit:
                    skipped += 1
                    continue
                pairs.update(itertools.combinations(members, 2))
        return sorted(pairs), skipped
