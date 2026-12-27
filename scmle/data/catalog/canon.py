"""Deterministic JSON content and the digests taken over it."""

from collections.abc import Mapping
import dataclasses
import datetime
import hashlib
import json
import logging
import math
from typing import Any

import numpy
import pandas

from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Canon:
    """A value on its way to deterministic JSON content and its digest.

    Attributes:
        value: The value to serialize, digest or convert.
    """

    value: Any

    def canonize(self) -> str:
        """Returns deterministic JSON for an already JSON-compatible value.

        The value must be JSON-compatible: mappings, lists, strings, finite
        numbers, booleans, or None.

        Returns:
            Compact JSON text with sorted keys, non-ASCII characters kept, and
            no whitespace between tokens.
        """
        return json.dumps(
            self.value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    def fingerprint(self) -> str:
        """Returns a SHA-256 identity for deterministic JSON content.

        The value must be JSON-compatible; it is serialized with `canonize`.

        Returns:
            The string ``"sha256:"`` followed by 64 lowercase hex digits.
        """
        return f"sha256:{hashlib.sha256(self.canonize().encode()).hexdigest()}"

    def canonicalize(self) -> Any:
        """Converts the value into deterministic JSON-native content.

        The value may be a scalar, bytes, date or time, mapping, list, tuple,
        set, or NumPy value.

        Returns:
            None for missing values; a length-and-SHA-256 mapping for bytes;
            an ISO string for dates and times; a mapping with string keys
            sorted by key for mappings; lists in order for sequences; sorted
            lists for sets; a ``{"non_finite": ...}`` mapping for NaN and
            infinities; otherwise the plain string, number, or boolean.

        Raises:
            KindError: If the value is of a type that cannot be converted
                deterministically.
        """
        value = self.value
        if value is None or value is pandas.NA:
            return None
        if isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
            return {
                "bytes_length": len(raw),
                "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(value, numpy.generic):
            return Canon(value=value.item()).canonicalize()
        if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
            return value.isoformat()
        if isinstance(value, (Mapping, list, tuple, set, frozenset)):
            return self.convert()
        return self.normalise()

    def convert(self) -> Any:
        """Converts a mapping, sequence or set into JSON-native content.

        The value must be a mapping, list, tuple, set or frozenset.

        Returns:
            A mapping with string keys sorted by key for a mapping, a list in
            order for a list or tuple, and a list sorted by canonical JSON for
            a set.
        """
        value = self.value
        if isinstance(value, Mapping):
            return {
                str(key): Canon(value=item).canonicalize()
                for key, item in sorted(
                    value.items(), key=lambda pair: str(pair[0])
                )
            }
        if isinstance(value, (list, tuple)):
            return [Canon(value=item).canonicalize() for item in value]
        values = [Canon(value=item).canonicalize() for item in value]
        return sorted(values, key=lambda item: Canon(value=item).canonize())

    def normalise(self) -> Any:
        """Converts a value that is no container, bytes, date or NumPy scalar.

        The value may be a float, string, integer, boolean, NumPy array or
        another value pandas treats as missing.

        Returns:
            A ``{"non_finite": ...}`` mapping for NaN and infinities, None for
            a missing value, the value itself for a string, number or boolean,
            and a list for a NumPy array.

        Raises:
            KindError: If the value is of a type that cannot be converted
                deterministically.
        """
        value = self.value
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return {"non_finite": "nan"}
            return {"non_finite": "-inf" if value < 0 else "inf"}
        missing = pandas.isna(value)
        if isinstance(missing, (bool, numpy.bool_)) and bool(missing):
            return None
        if isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, numpy.ndarray):
            return [Canon(value=item).canonicalize() for item in value.tolist()]
        logger.debug("cannot catalog a value of type %s", type(value).__name__)
        raise errors.KindError(
            "cannot deterministically catalog value of type "
            f"{type(value).__name__}"
        )
