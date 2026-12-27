"""Recorder for the characterisation (golden) tests of the data group.

With ``SCMLE_GOLDEN_RECORD=1`` a test writes its expected JSON under
``tests/golden/data/data``; otherwise it compares against the stored file.
"""

import dataclasses
import datetime
import enum
import hashlib
import inspect
import json
import math
import os
import pathlib
import re

import numpy
import pandas
import pytest
import threadpoolctl

from tests.golden import codec

DIRECTORY = pathlib.Path(__file__).parent / "data"
DIGITS = 12
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
MOMENT = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?([+-]\d{2}:\d{2}|Z)?"
)
RECENT = datetime.timedelta(days=1)


class Golden:
    """Serialises observed behaviour and records or compares it."""

    def __init__(self, name, placeholders):
        self.name = name
        self.placeholders = placeholders
        self.masks = []

    @staticmethod
    def capture(operation, *arguments, **keywords):
        """Calls an operation and returns its value, or the error it raised."""
        try:
            return operation(*arguments, **keywords)
        except Exception as error:  # noqa: BLE001 - characterisation
            return {"error": type(error).__name__, "message": str(error)}

    def recent(self, match):
        """Replaces a time within a day of now (a wall-clock stamp) with `<now>`."""
        text = match.group(0)
        try:
            moment = datetime.datetime.fromisoformat(text)
        except ValueError:
            return text
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=datetime.UTC)
        return (
            "<now>"
            if abs(datetime.datetime.now(datetime.UTC) - moment) < RECENT
            else text
        )

    def scrub(self, text):
        """Replaces temporary paths, wall-clock times and addresses with placeholders."""
        text = MOMENT.sub(self.recent, text)
        for actual in sorted(self.placeholders, key=len, reverse=True):
            text = text.replace(actual, self.placeholders[actual])
        for pattern, replacement in self.masks:
            text = pattern.sub(replacement, text)
        return ADDRESS.sub("", text)

    def mask(self, pattern, replacement):
        """Replaces every match of a path-dependent pattern in recorded text."""
        self.masks.append((re.compile(pattern), replacement))

    def number(self, value):
        """Rounds a float to `DIGITS` significant digits."""
        value = float(value)
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if value == 0:
            return 0.0
        return float(f"{value:.{DIGITS}g}")

    def plain(self, value):
        """Converts a value to sorted, rounded, placeholder-free JSON content."""
        if value is None or isinstance(value, (bool, numpy.bool_)):
            return None if value is None else bool(value)
        if isinstance(value, (int, numpy.integer)) and not isinstance(
            value, enum.Enum
        ):
            return int(value)
        if isinstance(value, (float, numpy.floating)):
            return self.number(value)
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, enum.Enum):
            return {
                "enum": type(value).__name__,
                "value": self.plain(value.value),
            }
        if isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
            return {
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        if isinstance(value, pathlib.PurePath):
            return self.scrub(str(value))
        if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
            return self.scrub(value.isoformat())
        if isinstance(value, (pandas.Timestamp, pandas.Timedelta)):
            return str(value)
        if isinstance(value, BaseException):
            return {
                "error": type(value).__name__,
                "message": self.scrub(str(value)),
            }
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": [self.plain(column) for column in value.columns],
                "dtypes": [str(dtype) for dtype in value.dtypes],
                "index": [self.plain(item) for item in value.index],
                "rows": [
                    [self.plain(cell) for cell in row]
                    for row in value.itertuples(index=False)
                ],
            }
        if isinstance(value, pandas.Series):
            return {
                "dtype": str(value.dtype),
                "index": [self.plain(item) for item in value.index],
                "name": self.plain(value.name),
                "values": [self.plain(item) for item in value.tolist()],
            }
        if isinstance(value, numpy.ndarray):
            return {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "values": self.plain(value.tolist()),
            }
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            content = {
                field.name: self.plain(getattr(value, field.name))
                for field in dataclasses.fields(value)
            }
            return {"class": type(value).__name__, "fields": content}
        if isinstance(value, dict) or (
            hasattr(value, "keys") and hasattr(value, "__getitem__")
        ):
            return {
                str(self.plain(key)): self.plain(value[key])
                # A duck-typed mapping need not iterate its keys (an object
                # with only `__getitem__` iterates it over 0, 1, ...).
                for key in value.keys()  # noqa: SIM118 - see above
            }
        if isinstance(value, (set, frozenset)):
            items = [self.plain(item) for item in value]
            return sorted(
                items, key=lambda item: json.dumps(item, sort_keys=True)
            )
        if isinstance(value, (list, tuple)):
            return [self.plain(item) for item in value]
        if isinstance(value, type):
            return f"{value.__module__}.{value.__qualname__}"
        if inspect.ismethod(value) or inspect.isfunction(value):
            raise TypeError(f"a callable is not an observation: {value!r}")
        if codec.Codec.encodes(value):
            return {
                "class": type(value).__name__,
                "dict": self.plain(value.encode()),
            }
        return {"class": type(value).__name__, "repr": self.scrub(repr(value))}

    def check(self, label, value):
        """Records or compares one observation under `label`."""
        content = (
            json.dumps(
                self.plain(value), sort_keys=True, indent=1, allow_nan=False
            )
            + "\n"
        )
        path = DIRECTORY / f"{self.name}.{label}.json"
        if os.environ.get("SCMLE_GOLDEN_RECORD") == "1":
            DIRECTORY.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return
        assert path.exists(), (
            f"missing golden file {path.name}; record with SCMLE_GOLDEN_RECORD=1"
        )
        expected = path.read_text(encoding="utf-8")
        assert json.loads(content) == json.loads(expected), (
            f"golden mismatch in {path.name}"
        )


class Recorder:
    """Provides the `golden` fixture to every test in this folder."""

    @pytest.fixture
    def golden(self, request, tmp_path):
        """A recorder named after the requesting test file and class."""
        placeholders = {
            str(tmp_path.resolve()): "<tmp>",
            str(tmp_path): "<tmp>",
        }
        stem = request.node.path.stem.removeprefix("test_")
        return Golden(
            f"{stem}.{request.node.cls.__name__.lower()}", placeholders
        )

    @pytest.fixture(autouse=True)
    def single(self):
        """Runs native thread pools single-threaded, for speed on a busy host."""
        with threadpoolctl.threadpool_limits(1):
            yield


golden = Recorder().golden
single = Recorder().single
