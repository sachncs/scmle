"""Golden recorder for the characterisation tests of the pipeline group.

A test hands a result to `golden.check(value)`, or `golden.check(value,
"name")` for a second result. The value is turned into canonical JSON
(floats to 12 significant digits, keys sorted, temporary paths, timestamps
and masked keys replaced by stable placeholders) and compared with
`data/<Class>.<test>[.<name>].json`. With the environment variable
SCMLE_GOLDEN_RECORD=1 the file is written instead.

The snapshots pin what the committed code does on fixed inputs; they do
not show that it is right, only that a refactor which changes it is
noticed.

A deferred test module (one whose code is being edited elsewhere) is
marked `skipif` on its missing data file, so it neither fails nor records
until the module settles and a recording run writes its files.
"""

from collections.abc import Iterator
import dataclasses
import datetime
import enum
import fractions
import json
import os
import pathlib
import re
import tempfile
from typing import Any

import numpy
import pandas
import pytest
import support
import threadpoolctl

from scmle.contracts import tasks

DATA = pathlib.Path(__file__).parent / "data"
DIGITS = 12
RECORD = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"
STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)
# Models an optional extra adds; left out so a plan is the same whichever
# extras are installed.
OPTIONAL = ("catboost", "lightgbm", "xgboost", "keras_mlp", "tabpfn")
# Keys whose values are wall-clock readings, host facts or digests of
# time-dependent content, masked wherever they occur.
VOLATILE = frozenset(
    {
        "created",
        "created_at",
        "duration",
        "duration_seconds",
        "elapsed",
        "elapsed_seconds",
        "fit_seconds",
        "fit_time",
        "host",
        "hostname",
        "latency",
        "memory_mb",
        "peak_memory_mb",
        "pid",
        "predict_seconds",
        "read_seconds",
        "score_seconds",
        "score_time",
        "seconds",
        "started",
        "started_at",
        "timestamp",
        "wall_seconds",
    }
)


class Canon:
    """Turns a result into JSON-ready, stable data.

    Attributes:
        roots: Directory prefixes replaced by `<tmp>` in strings.
        masked: Key names whose values become `<masked>` wherever they occur.
    """

    def __init__(self, roots: list[str], masked: frozenset[str]) -> None:
        self.roots = sorted({root for root in roots if root}, key=len)[::-1]
        self.masked = masked

    def text(self, value: str) -> str:
        """Replaces temporary roots and timestamps in a string."""
        for root in self.roots:
            value = value.replace(root, "<tmp>")
        return STAMP.sub("<time>", value)

    def number(self, value: float) -> Any:
        """Rounds a float to 12 significant digits; names the non-finite."""
        if value != value:
            return "nan"
        if value in (float("inf"), float("-inf")):
            return "inf" if value > 0 else "-inf"
        rounded = float(f"{value:.{DIGITS}g}")
        return 0.0 if rounded == 0 else rounded

    def convert(self, value: Any) -> Any:
        """Returns the canonical form of `value`."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, enum.Enum):
            return self.convert(value.value)
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return self.number(value)
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, fractions.Fraction):
            return str(value)
        if isinstance(value, bytes):
            return {"bytes": len(value)}
        if isinstance(value, pathlib.PurePath):
            return self.text(str(value))
        if isinstance(value, datetime.datetime | datetime.date):
            return "<time>"
        if isinstance(value, numpy.generic):
            return self.convert(value.item())
        if isinstance(value, numpy.ndarray):
            return self.convert(value.tolist())
        if isinstance(value, pandas.DataFrame):
            return {
                "columns": [str(column) for column in value.columns],
                "rows": self.convert(value.astype(object).to_numpy().tolist()),
            }
        if isinstance(value, pandas.Series):
            return self.convert(value.astype(object).tolist())
        if isinstance(value, pandas.Index):
            return self.convert(list(value))
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return self.convert(
                {
                    field.name: getattr(value, field.name)
                    for field in dataclasses.fields(value)
                }
            )
        if isinstance(value, dict):
            return {
                self.text(str(key)): (
                    "<masked>"
                    if str(key) in self.masked
                    else self.convert(item)
                )
                for key, item in sorted(
                    value.items(), key=lambda pair: str(pair[0])
                )
            }
        if isinstance(value, set | frozenset):
            return sorted(
                (self.convert(item) for item in value),
                key=lambda item: json.dumps(item, sort_keys=True),
            )
        if isinstance(value, list | tuple):
            return [self.convert(item) for item in value]
        if hasattr(value, "to_dict"):
            return self.convert(value.to_dict())
        if hasattr(value, "model_dump"):
            return self.convert(value.model_dump(mode="json"))
        if isinstance(value, type):
            return f"{value.__module__}.{value.__qualname__}"
        return self.text(f"<{type(value).__name__}>")


class Golden:
    """Records or compares the results of one test.

    Attributes:
        name: Stem of the test's expected files: `Class.test`.
        roots: Directory prefixes replaced by `<tmp>`.
    """

    def __init__(self, name: str, roots: list[str]) -> None:
        self.name = name
        self.roots = roots

    @staticmethod
    def exists(name: str) -> bool:
        """Whether the expected file of a `Class.test` stem was recorded."""
        return (DATA / f"{name}.json").exists()

    def missing(self, label: str = "") -> bool:
        """Whether this test's expected file is absent and not being
        recorded: a result that needs an optional extra (Pillow) was
        recorded only where the extra was installed."""
        stem = f"{self.name}.{label}" if label else self.name
        return not RECORD and not (DATA / f"{stem}.json").exists()

    def place(self, path: Any) -> None:
        """Masks a further directory prefix as `<tmp>`."""
        self.roots.extend([str(path), str(pathlib.Path(path).resolve())])

    def canonical(
        self, value: Any, masked: tuple[str, ...] = (), plain: bool = False
    ) -> Any:
        """Returns the canonical JSON-ready form of `value`.

        Args:
            value: The result.
            masked: Further key names whose values vary between runs.
            plain: Keep the `VOLATILE` keys (for results whose inputs are
                fixed literals, not clock readings).
        """
        common = frozenset() if plain else VOLATILE
        canon = Canon(self.roots, common | frozenset(masked))
        return json.loads(json.dumps(canon.convert(value), sort_keys=True))

    def attempt(self, operation: Any, *args: Any, **kwargs: Any) -> Any:
        """Calls an operation; returns its result or its error's class
        and message."""
        try:
            return {"value": operation(*args, **kwargs)}
        except Exception as error:  # noqa: BLE001 -- the error is the result
            return {"error": type(error).__name__, "message": str(error)}

    def check(
        self,
        value: Any,
        label: str = "",
        masked: tuple[str, ...] = (),
        plain: bool = False,
    ) -> None:
        """Records or compares one result.

        Args:
            value: The result.
            label: Suffix naming a further result of the same test.
            masked: Further key names whose values vary between runs.
            plain: Keep the `VOLATILE` keys (see `canonical`).
        """
        stem = f"{self.name}.{label}" if label else self.name
        actual = self.canonical(value, masked, plain)
        path = DATA / f"{stem}.json"
        if RECORD:
            DATA.mkdir(exist_ok=True)
            path.write_text(
                json.dumps(actual, indent=1, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return
        if not path.exists():
            pytest.fail(f"no recorded golden {path.name}; record it first")
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert actual == expected, f"golden {stem} changed"


class Recorder:
    """Fixtures of the golden tests."""

    @pytest.fixture
    def golden(
        self, request: pytest.FixtureRequest, tmp_path: pathlib.Path
    ) -> Iterator[Golden]:
        """A `Golden` named after the test's class and function."""
        owner = request.cls.__name__ if request.cls else "module"
        roots = [
            str(tmp_path),
            str(tmp_path.resolve()),
            str(pathlib.Path(tempfile.gettempdir()).resolve()),
            tempfile.gettempdir(),
            str(pathlib.Path.cwd()),
            str(pathlib.Path.home()),
        ]
        # One math-library thread: results do not depend on the host's
        # cores, and OpenMP learners do not oversubscribe a loaded machine.
        with threadpoolctl.threadpool_limits(1):
            yield Golden(f"{owner}.{request.node.originalname}", roots)


class Bench:
    """Seeded tables and a planned board shared by the pipeline goldens."""

    @staticmethod
    def table(task: str = "binary", rows: int = 240, seed: int = 7):
        """A seeded synthetic table with a learnable target `y`."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "x0": rng.normal(size=rows),
                "x1": rng.normal(size=rows),
                "x2": rng.choice(["a", "b", "c"], rows),
            }
        )
        signal = (
            frame["x0"] + 0.5 * frame["x1"] + rng.normal(scale=0.5, size=rows)
        )
        if task == "binary":
            frame["y"] = (signal > 0).astype(int)
        elif task == "multiclass":
            frame["y"] = pandas.cut(
                signal, 3, labels=["low", "mid", "high"]
            ).astype(str)
        else:
            frame["y"] = signal
        return frame

    @staticmethod
    def candidates():
        """The fast models, without those an optional extra adds.

        PyTorch trains slowly; the extras differ between environments, so
        a plan that named them would differ too.
        """
        return tasks.Candidates(
            families=["bagging", "deep_learning", "foundation"],
            models=list(OPTIONAL),
        )

    @pytest.fixture(scope="session")
    def prepared(self, tmp_path_factory: pytest.TempPathFactory):
        """A fast binary project and its board after planning.

        `Orchestrator.prepare` ingests, profiles and plans without writing
        files; the board stays open for the session.
        """
        root = tmp_path_factory.mktemp("prepared")
        with (
            pytest.MonkeyPatch.context() as patch,
            threadpoolctl.threadpool_limits(1),
        ):
            patch.setenv("SCMLE_CONFIRMATIONS", str(root / "confirmations"))
            patch.setenv("SCMLE_CUSTODY", str(root / "custody"))
            project = support.make_project(
                Bench.table(),
                "y",
                directory=str(root / "runs"),
                models=Bench.candidates(),
            )
            board = project.orchestrator.prepare()
            yield project, board
            board.close()


golden = Recorder().golden
prepared = Bench().prepared
