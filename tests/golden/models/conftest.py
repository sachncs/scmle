"""Golden recorder for the characterisation tests of `scmle.models` and
`scmle.contracts`.

Each test turns what a public entry point returns into plain JSON and hands
it to the `golden` fixture. With `SCMLE_GOLDEN_RECORD=1` the fixture writes
`data/<name>.json`; otherwise it compares against that file. Floats keep 12
significant digits, keys are sorted, and paths and memory addresses are
replaced by placeholders. Digests of fixed content stay in the files, since
they are behaviour; a test that hashes time-dependent content blanks the
value itself before handing it over.
"""

import collections.abc
import dataclasses
import datetime
import enum
import importlib
import json
import math
import os
import pathlib
import re

import numpy
import pandas
import pydantic
import pytest
import threadpoolctl

DATA = pathlib.Path(__file__).parent / "data"
DIGITS = 12
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
DEFERRED = frozenset({"scmle.models.sklearn.classical"})
"""Modules of the group that were modified in the working tree when the
goldens were recorded; their tests exist but their data is not recorded."""
PATH = re.compile(r"(/private)?/(Users|tmp|var|home|private)/[^\s'\"),:]+")


class Golden:
    """Normalises values to JSON and records or compares them."""

    def __init__(self, folder=DATA):
        self.folder = folder

    def plain(self, value):
        """Return `value` as JSON-ready data with stable placeholders."""
        if value is None or isinstance(value, (bool, numpy.bool_)):
            return None if value is None else bool(value)
        if isinstance(value, enum.Enum):
            return self.plain(value.value)
        if isinstance(value, (int, numpy.integer)):
            return int(value)
        if isinstance(value, (float, numpy.floating)):
            return self.number(float(value))
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, bytes):
            return {"bytes": value.hex() if len(value) <= 256 else len(value)}
        if isinstance(value, pathlib.PurePath):
            return "<path>"
        if isinstance(value, (datetime.datetime, datetime.date)):
            return value.isoformat()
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
            return {
                "error": type(value).__name__,
                "message": self.text(str(value)),
            }
        if isinstance(value, collections.abc.Mapping):
            return {str(self.plain(k)): self.plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.plain(v) for v in value]
        if isinstance(value, (set, frozenset)):
            return sorted((self.plain(v) for v in value), key=json.dumps)
        if isinstance(value, type):
            return f"<class {value.__module__}.{value.__qualname__}>"
        if isinstance(value, pydantic.BaseModel):
            return self.plain(value.model_dump(mode="json"))
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return self.plain(value.to_dict())
        if dataclasses.is_dataclass(value):
            return self.plain(
                {
                    f.name: getattr(value, f.name)
                    for f in dataclasses.fields(value)
                }
            )
        if callable(value):
            name = getattr(value, "__qualname__", type(value).__name__)
            return f"<callable {name}>"
        return f"<{type(value).__name__}>"

    def number(self, value):
        """A float rounded to 12 significant digits, or a text marker."""
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if value == 0:
            return 0.0
        return float(f"{value:.{DIGITS}g}")

    def text(self, value):
        """Text with paths and memory addresses blanked."""
        return PATH.sub("<path>", ADDRESS.sub(" at <address>", value))

    def check(self, name, value):
        """Record `value` under `name`, or assert it matches the record."""
        payload = self.plain(value)
        path = self.folder / f"{name}.json"
        text = json.dumps(payload, sort_keys=True, indent=1) + "\n"
        if os.environ.get("SCMLE_GOLDEN_RECORD") == "1":
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert json.loads(text) == expected, name

    @staticmethod
    def missing(name):
        """True when the expected file for `name` is not recorded yet."""
        return not (DATA / f"{name}.json").exists()

    @classmethod
    def defer(cls, name, reason):
        """Skip a test until its expected file `name` is recorded.

        Used for tests of modules that were being edited when the goldens
        were recorded: the test is written, its data is not.
        """
        return pytest.mark.skipif(
            cls.missing(name), reason=f"deferred: {reason}"
        )

    @staticmethod
    def attempt(call, *args, **kwargs):
        """Return `call(...)`, or the exception it raised, as a value."""
        try:
            return call(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - the error is the output
            return error

    @staticmethod
    def locate(module, name, owner=None):
        """The callable `name` of `module`, wherever the refactor puts it.

        Today every census function is a module-level function; the planned
        refactor moves it onto `owner` (a class of the same module). Looking
        in both places keeps the characterisation valid across the move.
        """
        found = importlib.import_module(module)
        if hasattr(found, name):
            return getattr(found, name)
        return getattr(getattr(found, owner), name)

    @pytest.fixture
    def golden(self):
        """The recorder itself."""
        return self

    @pytest.fixture(autouse=True)
    def serial(self):
        """One native thread per test.

        Fits stay bit-for-bit repeatable, and the histogram boosters do not
        spend seconds oversubscribing the cores on 120-row problems.
        """
        with threadpoolctl.threadpool_limits(1):
            yield


golden = Golden().golden
serial = Golden().serial
