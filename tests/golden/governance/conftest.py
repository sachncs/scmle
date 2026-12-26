"""The recorder of the governance group's characterisation tests.

A test asks for the `golden` fixture and calls `golden.check(name, value)`.
With SCMLE_GOLDEN_RECORD=1 the value is normalised and written to
`data/<name>.json`; otherwise the stored file is read and compared. The
normalisation rounds floats to 12 significant digits, sorts keys, turns
dataclasses, enums, arrays, frames, paths and bytes into plain JSON, and
replaces the test's temporary folder with `<tmp>`.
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

DATA = pathlib.Path(__file__).parent / "data"


class Recorder:
    """Writes or compares one test's expected JSON documents."""

    digits = 12

    def __init__(self, tmp=None, masks=()):
        self.tmp = str(tmp) if tmp is not None else None
        self.masks = tuple(masks)
        self.record = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"

    unset = ("SCMLE_SIGNING_KEY", "SCMLE_SIGNING_KEY_FILE", "SCMLE_ENV")

    @pytest.fixture
    def golden(self, tmp_path, monkeypatch):
        """A recorder bound to this test's temporary folder.

        The signing-key and environment variables are cleared so a value in
        the caller's shell cannot change what is recorded.
        """
        for name in self.unset:
            monkeypatch.delenv(name, raising=False)
        return Recorder(tmp_path.resolve())

    def plain(self, value):
        """The JSON form of a value, as it is stored."""
        if isinstance(value, enum.Enum):
            return {
                "enum": type(value).__name__,
                "value": self.plain(value.value),
            }
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, numpy.integer)):
            return int(value)
        if isinstance(value, (float, numpy.floating)):
            number = float(value)
            if math.isnan(number):
                return "nan"
            if math.isinf(number):
                return "inf" if number > 0 else "-inf"
            return float(f"{number:.{self.digits}g}")
        if isinstance(value, numpy.bool_):
            return bool(value)
        if isinstance(value, str):
            return self.scrub(value)
        if isinstance(value, bytes):
            try:
                return {"bytes": self.scrub(value.decode("utf-8"))}
            except UnicodeDecodeError:
                return {"hex": value.hex()}
        if isinstance(value, pathlib.PurePath):
            return self.scrub(str(value))
        if isinstance(value, (datetime.datetime, datetime.date)):
            return value.isoformat()
        if isinstance(value, numpy.ndarray):
            return self.plain(value.tolist())
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": [str(c) for c in value.columns],
                "dtypes": [str(d) for d in value.dtypes],
                "rows": self.plain(value.to_dict(orient="split")["data"]),
            }
        if isinstance(value, pandas.Series):
            return self.plain(value.tolist())
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {
                f.name: (
                    "<masked>"
                    if f.name in self.masks
                    else self.plain(getattr(value, f.name))
                )
                for f in dataclasses.fields(value)
            }
            return {"class": type(value).__name__, "fields": fields}
        if isinstance(value, dict) or hasattr(value, "items"):
            return {
                self.scrub(str(k)): (
                    "<masked>" if k in self.masks else self.plain(v)
                )
                for k, v in sorted(value.items(), key=lambda p: str(p[0]))
            }
        if isinstance(value, (set, frozenset)):
            return sorted((self.plain(v) for v in value), key=json.dumps)
        if isinstance(value, (list, tuple)):
            return [self.plain(v) for v in value]
        if isinstance(value, BaseException):
            return {
                "raises": type(value).__name__,
                "message": self.plain(str(value)),
            }
        return {"repr": type(value).__name__}

    def scrub(self, text):
        """Replace the temporary folder with a stable placeholder."""
        if self.tmp:
            text = text.replace(self.tmp, "<tmp>")
            private = "/private" + self.tmp
            text = text.replace(private, "<tmp>")
        return re.sub(r"<tmp>/+", "<tmp>/", text)

    def check(self, name, value, masks=()):
        """Write the document when recording, else compare with it."""
        self.masks = tuple(masks)
        document = json.loads(json.dumps(self.plain(value), sort_keys=True))
        path = DATA / f"{name}.json"
        if self.record:
            DATA.mkdir(parents=True, exist_ok=True)
            text = json.dumps(document, indent=1, sort_keys=True)
            path.write_text(text + "\n", encoding="utf-8")
            return
        assert path.exists(), f"no golden file {path.name}; record it"
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert document == expected

    def attempt(self, call, *args, **kwargs):
        """The value of a call, or the error it raised, as plain data."""
        try:
            return call(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 -- every error is data
            return error


golden = Recorder().golden
