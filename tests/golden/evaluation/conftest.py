"""Golden recorder for the characterisation tests of `scmle.evaluation`.

Each test turns what a public entry point returns into plain JSON and hands
it to the `golden` fixture. With `SCMLE_GOLDEN_RECORD=1` the fixture writes
`data/<name>.json`; otherwise it compares against that file. Floats keep 12
significant digits, keys are sorted, and paths, timestamps and hex digests
are replaced by placeholders so the files do not move between machines or
runs.
"""

import dataclasses
import datetime
import enum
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

DATA = pathlib.Path(__file__).parent / "data"
DIGITS = 12
DIGEST = re.compile(r"^(sha256:)?[0-9a-f]{32,128}$")
CLOCK_DAYS = 2
STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


class Golden:
    """Normalises values to JSON and records or compares them."""

    def __init__(self, folder=DATA):
        self.folder = folder

    def plain(self, value):
        """Return `value` as JSON-ready data with stable placeholders."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, enum.Enum):
            return self.plain(value.value)
        if isinstance(value, (int, numpy.integer)):
            return int(value)
        if isinstance(value, (float, numpy.floating)):
            return self.number(float(value))
        if isinstance(value, numpy.bool_):
            return bool(value)
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, bytes):
            return {"bytes": len(value)}
        if isinstance(value, pathlib.PurePath):
            return "<path>"
        if isinstance(value, (datetime.datetime, datetime.date)):
            return "<time>"
        if isinstance(value, numpy.ndarray):
            return self.plain(value.tolist())
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": [str(c) for c in value.columns],
                "index": self.plain(list(value.index)),
                "values": self.plain(value.to_numpy().tolist()),
            }
        if isinstance(value, pandas.Series):
            return {
                "index": self.plain(list(value.index)),
                "values": self.plain(value.to_numpy().tolist()),
            }
        if isinstance(value, BaseException):
            return {"error": type(value).__name__, "message": str(value)}
        if isinstance(value, dict):
            return {str(self.plain(k)): self.plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.plain(v) for v in value]
        if isinstance(value, (set, frozenset)):
            return sorted((self.plain(v) for v in value), key=json.dumps)
        if hasattr(value, "model_dump"):
            return self.plain(value.model_dump(mode="json"))
        if codec.Codec.encodes(value):
            return self.plain(value.encode())
        if dataclasses.is_dataclass(value):
            return self.plain(
                {
                    f.name: getattr(value, f.name)
                    for f in dataclasses.fields(value)
                }
            )
        if callable(value):
            return (
                f"<callable {getattr(value, '__name__', type(value).__name__)}>"
            )
        return f"<{type(value).__name__}>"

    def number(self, value):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if value == 0:
            return 0.0
        return float(f"{value:.{DIGITS}g}")

    def text(self, value):
        if DIGEST.match(value):
            return "<digest>"
        if STAMP.match(value) and self.recent(value):
            return "<time>"
        if value.startswith("/") and os.sep in value[1:]:
            return "<path>"
        return value

    def recent(self, value):
        """True when a timestamp lies within `CLOCK_DAYS` of now.

        Such a stamp was read from the clock during the run; older ones are
        dates in the fixtures and are kept.
        """
        try:
            moment = datetime.date.fromisoformat(value[:10])
        except ValueError:
            return False
        today = datetime.datetime.now(datetime.UTC).date()
        return abs((moment - today).days) <= CLOCK_DAYS

    def check(self, name, value):
        """Record `value` under `name`, or assert it matches the record."""
        payload = self.plain(value)
        path = self.folder / f"{name}.json"
        text = json.dumps(payload, sort_keys=True, indent=1) + "\n"
        if os.environ.get("SCMLE_GOLDEN_RECORD") == "1":
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            return
        expected = json.loads(path.read_text())
        assert json.loads(text) == expected, name

    @staticmethod
    def missing(name):
        """True when the expected file for `name` is not recorded yet."""
        return not (DATA / f"{name}.json").exists()

    @staticmethod
    def attempt(call, *args, **kwargs):
        """Return `call(...)`, or the exception it raised, as a value."""
        try:
            return call(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - the error is the output
            return error

    @pytest.fixture
    def golden(self):
        return self

    @pytest.fixture(autouse=True)
    def threads(self):
        """One native thread: OpenMP fits run serially and repeatably.

        Gradient boosting on many threads is not faster on these small
        fixtures (it was 200 times slower) and may sum in another order.
        """
        with threadpoolctl.threadpool_limits(1):
            yield


golden = Golden().golden
threads = Golden().threads
