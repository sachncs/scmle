"""Golden recorder for the 'rest' group's characterisation tests.

With `SCMLE_GOLDEN_RECORD=1` a test writes its expected JSON under `data/`;
otherwise it compares its output with the stored file and fails when the
file is missing. Outputs are made stable first: floats are rounded to 12
significant digits, keys are sorted, and paths, timestamps and digests of
time-dependent content are replaced by placeholders.
"""

import dataclasses
import datetime
import enum
import json
import math
import os
import pathlib
import re
from typing import Any

import numpy
import pandas
import pytest

FOLDER = pathlib.Path(__file__).parent / "data"
SWITCH = "SCMLE_GOLDEN_RECORD"
DIGITS = 12
DEPTH = 3
STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)


class Golden:
    """Records or compares one test's outputs.

    Attributes:
        name: Stem of the expected file under `data/`.
        paths: Real paths mapped to their placeholder.
        hide: Exact strings to replace by `<hidden>`.
        stamps: Whether ISO timestamps in text become `<time>`.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.paths: dict[str, str] = {}
        self.hide: set[str] = set()
        self.stamps = True
        self.depth = 0

    @staticmethod
    def exists(name: str) -> bool:
        """Whether an expected file is recorded (for `skipif` deferrals)."""
        return (FOLDER / f"{name}.json").exists()

    def place(self, path: Any, label: str = "<tmp>") -> None:
        """Replaces a real path (and its resolved form) by `label`."""
        real = str(path)
        self.paths[real] = label
        self.paths.setdefault(str(pathlib.Path(real).resolve()), label)
        self.paths.setdefault(pathlib.Path(real).resolve().as_uri(), label)

    def clean(self, value: Any) -> Any:
        """Returns `value` as stable, JSON-ready data."""
        if isinstance(value, BaseException):
            return {
                "error": type(value).__name__,
                "message": self.clean(
                    "\n".join(
                        line
                        for line in str(value).splitlines()
                        if "errors.pydantic.dev" not in line
                    )
                ),
            }
        if isinstance(value, enum.Enum):
            return self.clean(value.value)
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, numpy.bool_):
            return bool(value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return repr(float(value))
            if value == 0:
                return 0.0
            return float(f"{value:.{DIGITS}g}")
        if isinstance(value, str):
            text = value
            for real in sorted(self.paths, key=len, reverse=True):
                text = text.replace(real, self.paths[real])
            for secret in self.hide:
                if secret:
                    text = text.replace(secret, "<hidden>")
            return STAMP.sub("<time>", text) if self.stamps else text
        if isinstance(value, bytes):
            return self.clean(value.decode("utf-8", "replace"))
        if isinstance(value, pathlib.PurePath):
            return self.clean(str(value))
        if isinstance(value, (datetime.datetime, datetime.date)):
            return "<time>"
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": self.clean([str(c) for c in value.columns]),
                "index": self.clean(value.index.tolist()),
                "rows": self.clean(value.astype(object).to_numpy().tolist()),
            }
        if isinstance(value, pandas.Series):
            return {
                "index": self.clean(value.index.tolist()),
                "values": self.clean(value.astype(object).tolist()),
            }
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {
                field.name: getattr(value, field.name)
                for field in dataclasses.fields(value)
            }
            return self.clean(fields)
        if isinstance(value, dict) or hasattr(value, "keys"):
            return {
                str(self.clean(key)): self.clean(value[key])
                for key in list(value.keys())
            }
        if isinstance(value, (set, frozenset)):
            items = [self.clean(item) for item in value]
            return sorted(items, key=json.dumps)
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if hasattr(value, "model_dump"):
            return self.clean(value.model_dump(mode="json"))
        if hasattr(value, "tolist"):
            return self.clean(value.tolist())
        if hasattr(value, "item"):
            return self.clean(value.item())
        return self.inspect(value)

    def inspect(self, value: Any) -> Any:
        """Returns an object's type and public attributes, cleaned."""
        fields = getattr(value, "__dict__", None)
        if fields is None or self.depth > DEPTH:
            return f"<{type(value).__name__}>"
        self.depth += 1
        try:
            public = {
                key: item
                for key, item in fields.items()
                if not key.startswith("_") and not callable(item)
            }
            return {"type": type(value).__name__, **self.clean(public)}
        finally:
            self.depth -= 1

    def attempt(self, operation: Any, *args: Any, **kwargs: Any) -> Any:
        """Runs `operation` and returns its cleaned result or error."""
        try:
            return self.clean(operation(*args, **kwargs))
        except Exception as error:  # noqa: BLE001 -- the error is the output
            return self.clean(error)

    def check(self, value: Any) -> None:
        """Records `value` under the test's name or compares with it."""
        data = self.clean(value)
        text = json.dumps(data, indent=1, sort_keys=True) + "\n"
        path = FOLDER / f"{self.name}.json"
        if os.environ.get(SWITCH) == "1":
            FOLDER.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return
        if not path.exists():
            pytest.fail(f"no golden file {path.name}; record with {SWITCH}=1")
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert json.loads(text) == expected


class Recorder:
    """Provides the `golden` fixture."""

    @pytest.fixture
    def golden(self, request: pytest.FixtureRequest) -> Golden:
        """A `Golden` named after the test's module, class and function."""
        owner = request.cls.__name__ if request.cls else "module"
        stem = request.module.__name__.rsplit(".", 1)[-1]
        name = f"{stem.removeprefix('test_rest')}.{owner}."
        name += request.node.name.replace("[", ".").rstrip("]")
        recorder = Golden(name)
        recorder.place(request.getfixturevalue("tmp_path"))
        return recorder


golden = Recorder().golden
