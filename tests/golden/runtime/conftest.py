"""Golden recorder for the runtime group's characterisation tests.

With `SCMLE_GOLDEN_RECORD=1` a test writes its expected JSON under `data/`;
otherwise it compares its output with the stored file. Outputs are made
stable first: floats are rounded to 12 significant digits, keys are sorted,
and paths, timestamps and digests of time-dependent content are replaced by
placeholders.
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

import pytest

FOLDER = pathlib.Path(__file__).parent / "data"
REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
SWITCH = "SCMLE_GOLDEN_RECORD"
DIGITS = 12
LIMIT = 3
AMBIENT = ("SCMLE_SIGNING_KEY", "SCMLE_CUSTODY", "SCMLE_CONFIRMATIONS")
STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}([.,]\d+)?(Z|[+-]\d{2}:?\d{2})?"
)


class Golden:
    """Records or compares one test's outputs.

    Attributes:
        name: Stem of the expected file under `data/`.
        paths: Real paths to replace by their placeholder, longest first.
        hide: Exact strings (digests of time-dependent content and the
            like) to replace by `<hidden>`.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.paths: dict[str, str] = {}
        self.hide: set[str] = set()
        self.depth = 0

    @staticmethod
    def exists(name: str) -> bool:
        """Whether the expected file of a test is recorded."""
        return (FOLDER / f"{name}.json").exists()

    def place(self, path: Any, label: str = "<tmp>") -> None:
        """Replaces a real path by `label` in every output."""
        real = str(path)
        self.paths[real] = label
        resolved = str(pathlib.Path(real).resolve())
        self.paths.setdefault(resolved, label)

    def clean(self, value: Any) -> Any:
        """Returns `value` as stable, JSON-ready data."""
        if isinstance(value, BaseException):
            described = {
                "error": type(value).__name__,
                "message": self.clean(str(value)),
            }
            if getattr(value, "category", None):
                described["category"] = self.clean(value.category)
            if getattr(value, "details", None):
                described["details"] = self.clean(value.details)
            return described
        if isinstance(value, enum.Enum):
            return self.clean(value.value)
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                return repr(value)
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
            return STAMP.sub("<time>", text)
        if isinstance(value, bytes):
            return self.clean(value.decode("utf-8", "replace"))
        if isinstance(value, pathlib.PurePath):
            return self.clean(str(value))
        if isinstance(value, (datetime.datetime, datetime.date)):
            return "<time>"
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            fields = {
                field.name: getattr(value, field.name)
                for field in dataclasses.fields(value)
            }
            return self.clean(fields)
        if isinstance(value, dict):
            return {
                str(self.clean(key)): self.clean(item)
                for key, item in value.items()
            }
        if isinstance(value, (set, frozenset)):
            items = [self.clean(item) for item in value]
            return sorted(items, key=json.dumps)
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        if hasattr(value, "tolist"):
            return self.clean(value.tolist())
        if hasattr(value, "item"):
            return self.clean(value.item())
        return self.inspect(value)

    def inspect(self, value: Any) -> Any:
        """Returns an object's type and public attributes, cleaned."""
        mapping = getattr(value, "to_dict", None)
        if callable(mapping):
            try:
                return self.clean(mapping())
            except Exception as error:  # noqa: BLE001 -- recorded as output
                return self.clean(error)
        fields = getattr(value, "__dict__", None)
        if fields is None or self.depth > LIMIT:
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
        except Exception as error:  # noqa: BLE001 -- recorded as output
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
        """A `Golden` named after the test's class and function.

        The signing key and the custody and confirmation folders are read
        from the environment by the trail and records code, so they are
        cleared to keep the outputs independent of the caller's shell.
        """
        patch = request.getfixturevalue("monkeypatch")
        for variable in AMBIENT:
            patch.delenv(variable, raising=False)
        owner = request.cls.__name__ if request.cls else "module"
        name = f"{request.module.__name__.rsplit('.', 1)[-1]}.{owner}."
        name += request.node.name.replace("[", ".").rstrip("]")
        recorder = Golden(name.removeprefix("test_runtime_"))
        tmp = request.getfixturevalue("tmp_path")
        recorder.place(tmp)
        recorder.place(REPOSITORY, "<repo>")
        return recorder


golden = Recorder().golden
