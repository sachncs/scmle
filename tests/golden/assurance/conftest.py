"""Shared recorder for the assurance characterisation (golden) tests.

With `SCMLE_GOLDEN_RECORD=1` a test writes its expected JSON under
`data/`; otherwise it compares the observed value with that file.
"""

import base64
import dataclasses
import datetime
import enum
import inspect
import json
import math
import numbers
import os
import pathlib
import re

import numpy
import pandas
import pytest
import threadpoolctl

from tests.golden import codec

DATA = pathlib.Path(__file__).parent / "data"
ROOT = pathlib.Path(__file__).resolve().parents[3]
DIGITS = 12
# Timestamps within this many seconds of now are treated as wall-clock
# stamps and replaced; fixed dates used as inputs are kept.
RECENT = 3 * 86400.0
STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)


class Golden:
    """Converts values to stable JSON and records or compares them."""

    def __init__(self, scratch):
        self.scratch = [str(scratch), str(pathlib.Path(scratch).resolve())]
        self.record = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"
        self.masked = frozenset()

    def scrub(self, text):
        for prefix in self.scratch:
            text = text.replace(prefix, "<tmp>")
        text = text.replace(str(ROOT), "<repo>")
        text = text.replace(str(pathlib.Path.home()), "<home>")
        return STAMP.sub(self.moment, text)

    @staticmethod
    def moment(match):
        raw = match.group(0)
        try:
            when = datetime.datetime.fromisoformat(
                raw.replace("Z", "+00:00").replace(",", ".")
            )
        except ValueError:
            return raw
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.UTC)
        now = datetime.datetime.now(datetime.UTC)
        if abs((now - when).total_seconds()) < RECENT:
            return "<timestamp>"
        return raw

    @staticmethod
    def number(value):
        value = float(value)
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return float(f"{value:.{DIGITS}g}")

    def key(self, value):
        plain = self.plain(value)
        if isinstance(plain, str):
            return plain
        return json.dumps(plain, sort_keys=True)

    def plain(self, value):
        """Return a JSON-ready copy of `value`."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, enum.Enum):
            return f"{type(value).__name__}.{value.name}"
        if isinstance(value, numpy.bool_):
            return bool(value)
        if isinstance(value, (int, numpy.integer)):
            return int(value)
        if isinstance(value, numbers.Rational) and not isinstance(
            value, numbers.Integral
        ):
            return f"{value.numerator}/{value.denominator}"
        if isinstance(value, (float, numpy.floating)):
            return self.number(value)
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, (bytes, bytearray)):
            return "b64:" + base64.b64encode(bytes(value)).decode()
        if isinstance(value, pathlib.PurePath):
            return self.scrub(str(value))
        if isinstance(value, (datetime.datetime, datetime.date)):
            return self.scrub(value.isoformat())
        if isinstance(value, datetime.timedelta):
            return value.total_seconds()
        if isinstance(value, numpy.ndarray):
            return {
                "dtype": str(value.dtype),
                "values": self.plain(value.tolist()),
            }
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": [self.key(c) for c in value.columns],
                "dtypes": [str(t) for t in value.dtypes],
                "index": self.plain(list(value.index)),
                "rows": self.plain(value.to_numpy(dtype=object).tolist()),
            }
        if isinstance(value, pandas.Series):
            return {
                "dtype": str(value.dtype),
                "index": self.plain(list(value.index)),
                "name": self.plain(value.name),
                "values": self.plain(value.tolist()),
            }
        if isinstance(value, pandas.Index):
            return self.plain(list(value))
        if value is pandas.NaT:
            return "NaT"
        if isinstance(value, pandas.Timestamp):
            return self.scrub(value.isoformat())
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            out = {"__type__": type(value).__name__}
            for field in dataclasses.fields(value):
                out[field.name] = self.hide(
                    field.name, getattr(value, field.name)
                )
            return out
        if isinstance(value, tuple) and hasattr(type(value), "__match_args__"):
            out = {"__type__": type(value).__name__}
            out.update(
                {
                    name: self.plain(getattr(value, name))
                    for name in type(value).__match_args__
                }
            )
            return out
        if isinstance(value, dict) or (
            hasattr(value, "items") and hasattr(value, "keys")
        ):
            return {self.key(k): self.hide(k, v) for k, v in value.items()}
        if isinstance(value, (set, frozenset)):
            items = [self.plain(v) for v in value]
            return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
        if isinstance(value, (list, tuple, range)):
            return [self.plain(v) for v in value]
        if inspect.ismethod(value):
            message = f"bound method {value.__name__} recorded; call it"
            raise TypeError(message)
        if isinstance(value, type):
            return f"<class {value.__name__}>"
        if callable(value) and not hasattr(value, "__dict__"):
            return f"<callable {getattr(value, '__name__', type(value))}>"
        if hasattr(value, "get_params"):
            return {
                "__type__": type(value).__name__,
                "params": self.plain(value.get_params(deep=False)),
            }
        if codec.Codec.encodes(value):
            return {
                "__type__": type(value).__name__,
                **self.plain(value.encode()),
            }
        if callable(value):
            return f"<callable {getattr(value, '__name__', type(value))}>"
        if hasattr(value, "__dict__"):
            out = {"__type__": type(value).__name__}
            out.update(
                {
                    k: self.plain(v)
                    for k, v in vars(value).items()
                    if not k.startswith("_")
                }
            )
            return out
        return f"<{type(value).__name__}>"

    def hide(self, key, value):
        """Masks a wall-clock or random entry named in `masked`."""
        if isinstance(key, str) and key in self.masked:
            return f"<{key}>"
        return self.plain(value)

    def text(self, value):
        plain = self.plain(value)
        return json.dumps(plain, indent=1, sort_keys=True, allow_nan=False)

    def check(self, name, value, masked=()):
        """Record or compare `value` against `data/<name>.json`.

        Args:
            name: Stem of the expected file.
            value: What the code returned.
            masked: Keys whose values depend on the wall clock or on fresh
                randomness; they are replaced by a placeholder.
        """
        self.masked = frozenset(masked)
        try:
            observed = self.text(value) + "\n"
        finally:
            self.masked = frozenset()
        path = DATA / f"{name}.json"
        if self.record:
            DATA.mkdir(parents=True, exist_ok=True)
            path.write_text(observed, encoding="utf-8")
            return
        assert path.exists(), f"no golden file {path.name}; record it first"
        expected = path.read_text(encoding="utf-8")
        assert json.loads(observed) == json.loads(expected), (
            f"{path.name} differs from the recorded behaviour"
        )

    def outcome(self, call, *args, **kwargs):
        """Return the call's value, or the exception type and message."""
        try:
            return {"value": call(*args, **kwargs)}
        except Exception as error:  # noqa: BLE001
            return {"raises": type(error).__name__, "message": str(error)}


class Recorder:
    """Provides the `golden` fixture to every test in this folder."""

    @pytest.fixture
    def golden(self, tmp_path):
        return Golden(tmp_path)

    @pytest.fixture(autouse=True)
    def single(self):
        """Runs native thread pools on one thread.

        Small fits are many times faster without thread start-up, and one
        thread fixes the order of floating-point reductions, so recorded
        and compared values come from the same arithmetic.
        """
        with threadpoolctl.threadpool_limits(1):
            yield


golden = Recorder().golden
single = Recorder().single
