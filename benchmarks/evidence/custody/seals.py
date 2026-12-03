"""The digest of what one custody item is made of.

`contents` feeds an item's value to SHA-256 by its contents, not its
identity: frames and series by their names, types and cells, arrays by
their type, shape and bytes, mappings by sorted key, sequences in order and
dataclasses as mappings; anything else by its `repr`. Warnings and log
records the item raises while it is built are silenced, so the seal does
not depend on what a library prints.
"""

from collections.abc import Callable
import dataclasses
import hashlib
import logging
from typing import Any
import warnings

import numpy
import pandas


def fingerprint(value: Any, hasher: Any) -> None:
    """Feeds a value's contents to a hash, recursively.

    Args:
        value: Bytes, text, numbers, arrays, frames, series, mappings,
            sequences or dataclasses; anything else by its `repr`.
        hasher: A `hashlib` object.
    """
    if isinstance(value, pandas.DataFrame | pandas.Series):
        tabulate(value, hasher)
    elif isinstance(value, bytes):
        hasher.update(b"b%d:" % len(value) + value)
    elif isinstance(value, numpy.ndarray):
        hasher.update(f"array:{value.dtype}:{value.shape}".encode())
        hasher.update(numpy.ascontiguousarray(value).tobytes())
    elif isinstance(value, dict):
        hasher.update(b"dict%d:" % len(value))
        for key in sorted(value, key=repr):
            fingerprint(repr(key), hasher)
            fingerprint(value[key], hasher)
    elif isinstance(value, list | tuple):
        hasher.update(b"list%d:" % len(value))
        for part in value:
            fingerprint(part, hasher)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        fingerprint(dataclasses.asdict(value), hasher)
    else:
        hasher.update(f"r:{value!r};".encode())


def tabulate(value: pandas.DataFrame | pandas.Series, hasher: Any) -> None:
    """Feeds a frame's or series' names, types and cells to a hash.

    Args:
        value: The frame or series.
        hasher: A `hashlib` object.
    """
    if isinstance(value, pandas.DataFrame):
        hasher.update(b"frame:")
        fingerprint([str(c) for c in value.columns], hasher)
        for column in range(value.shape[1]):
            tabulate(value.iloc[:, column], hasher)
        return
    hasher.update(b"series:")
    fingerprint([str(value.name), str(value.dtype)], hasher)
    try:
        cells = pandas.util.hash_pandas_object(value, index=True)
        hasher.update(cells.to_numpy().tobytes())
    except TypeError:
        hasher.update(value.to_csv().encode())


def contents(content: Callable[[], Any]) -> str:
    """SHA-256 of what one item is made of.

    Args:
        content: Returns what the item is made of (`Item.content`).

    Returns:
        The hexadecimal digest.
    """
    hasher = hashlib.sha256()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logging.disable(logging.WARNING)
        try:
            fingerprint(content(), hasher)
        finally:
            logging.disable(logging.NOTSET)
    return hasher.hexdigest()
