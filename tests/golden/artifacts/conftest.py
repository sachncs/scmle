"""Golden recorder for the characterisation tests of the artifacts group.

A test hands a result to `golden.check(name, value)`. The value is turned
into canonical JSON (floats to 12 significant digits, keys sorted, temporary
paths, timestamps and digests of time-dependent content replaced by stable
placeholders) and compared with `data/<name>.json`. With the environment
variable SCMLE_GOLDEN_RECORD=1 the file is written instead.

The snapshots pin what the committed code does on fixed inputs; they do not
show that it is right, only that a refactor which changes it is noticed.
"""

import dataclasses
import datetime
import enum
import fractions
import json
import os
import pathlib
import re
import tempfile
import types
from typing import Any

import numpy
import pandas
import pytest

from scmle.artifacts import bundle
from scmle.contracts import data
from scmle.contracts import tasks
import scmle.models.registry
from scmle.preparation import preprocessing
from tests import support
from tests.golden import codec
from tests.golden import extras

DATA = pathlib.Path(__file__).parent / "data"
REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
DIGITS = 12
STAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)
# Run directories are named `run_YYYYMMDD_NNN` after the day they ran.
RUN = re.compile(r"run_\d{8}_(\d{3})")
# Object reprs carry their memory address.
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
# Erasure ids digest a request that names temporary paths.
OPERATION = re.compile(r"\b(forget|retire|delete)-[0-9a-f]{16}\b")
# Atomic writes go through a randomly named temporary file.
SCRATCH = re.compile(r"\.[a-z0-9_]{8}\.tmp\b")
# Hashes of the package's own code: a refactor changes them by design.
CODE = frozenset({"code", "method_hash", "code_hash"})


class Canon:
    """Turns a result into JSON-ready, stable data.

    Attributes:
        roots: Directory prefixes and the placeholders they become.
        masked: Key names whose values become `<masked>` wherever they occur.
    """

    def __init__(
        self, roots: list[tuple[str, str]], masked: frozenset[str]
    ) -> None:
        self.roots = sorted(roots, key=lambda pair: -len(pair[0]))
        self.masked = masked | CODE

    def text(self, value: str) -> str:
        """Replaces temporary roots and timestamps in a string."""
        for root, placeholder in self.roots:
            value = value.replace(root, placeholder)
        value = ADDRESS.sub(" at 0x<address>", STAMP.sub("<time>", value))
        value = OPERATION.sub(r"\1-<digest>", value)
        value = SCRATCH.sub(".<random>.tmp", value)
        return RUN.sub(r"run_<day>_\1", value)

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
        if codec.Codec.encodes(value):
            return self.convert(value.encode())
        if hasattr(value, "model_dump"):
            return self.convert(value.model_dump(mode="json"))
        if isinstance(value, type):
            return f"{value.__module__}.{value.__qualname__}"
        return self.text(f"<{type(value).__name__}>")


class Recorder:
    """Compares canonical results with the stored files, or writes them.

    Attributes:
        roots: Directory prefixes and the placeholders they become.
        record: Whether to write the expected files instead of comparing.
    """

    def __init__(self, roots: list[tuple[str, str]], record: bool) -> None:
        self.roots = roots
        self.record = record

    def canonical(self, value: Any, masked: tuple[str, ...] = ()) -> Any:
        """Returns the canonical JSON-ready form of `value`."""
        return Canon(self.roots, frozenset(masked)).convert(value)

    @staticmethod
    def outcome(call: Any, *args: Any, **kwargs: Any) -> Any:
        """Returns `call(*args, **kwargs)`, or the error it raises as data.

        A refusal is behaviour too: the error's class name and message are
        recorded in place of a result.
        """
        try:
            return call(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - recorded, not hidden
            return {"raised": type(error).__name__, "message": str(error)}

    def check(self, name: str, value: Any, masked: tuple[str, ...] = ()):
        """Records or compares one named result.

        Args:
            name: Stem of the expected file under `data/`.
            value: The result.
            masked: Key names whose values vary between runs.
        """
        actual = json.loads(
            json.dumps(self.canonical(value, masked), sort_keys=True)
        )
        path = DATA / f"{name}.json"
        if self.record:
            DATA.mkdir(exist_ok=True)
            path.write_text(
                json.dumps(actual, indent=1, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return
        if not path.exists():
            pytest.fail(f"no recorded golden {path.name}; record it first")
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert actual == expected, f"golden {name} changed"


class Fitted:
    """Small bundles built from fitted pipelines, without a run.

    Attributes:
        plan: The column plan of `table`.
    """

    plan = data.Blueprint(numeric=("num",), categorical=("cat",))

    @staticmethod
    def table(rows=120, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {"num": rng.normal(size=rows), "cat": rng.choice(["a", "b"], rows)}
        )

    @staticmethod
    def build(task, name, metric, target):
        features = Fitted.table()
        adapter = scmle.models.registry.Catalog.stock().get(name)
        pipe = (
            preprocessing.Candidate(plan=Fitted.plan)
            .instantiate(adapter, task, 0)
            .fit(features, target(features))
        )
        built = bundle.Bundle.create(
            pipe, Fitted.plan, features, "y", task.value, metric, name, seed=0
        )
        return built, features, pandas.Series(target(features))

    @staticmethod
    def binary():
        return Fitted.build(
            tasks.Task.BINARY,
            "logistic_regression",
            "roc_auc",
            lambda frame: (frame.num > 0).astype(int),
        )

    @staticmethod
    def regressor():
        return Fitted.build(
            tasks.Task.REGRESSION,
            "ridge",
            "rmse",
            lambda frame: 2.0 * frame.num + 1.0,
        )

    @staticmethod
    def people(rows=300, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "age": rng.integers(20, 70, rows).astype(float),
                "income": rng.normal(50, 15, rows),
                "city": rng.choice(["north", "south", "east"], rows),
            }
        )
        score = (frame.income - 50) / 15 + (frame.city == "north") * 1.0
        target = numpy.where(
            score + rng.normal(0, 0.3, rows) > 0.4, "yes", "no"
        )
        plan = data.Blueprint(numeric=("age", "income"), categorical=("city",))
        fitted = (
            preprocessing.Candidate(plan=plan)
            .instantiate(
                scmle.models.registry.Catalog.stock().get(
                    "logistic_regression"
                ),
                tasks.Task.BINARY,
                0,
            )
            .fit(frame, target)
        )
        built = bundle.Bundle.create(
            fitted,
            plan,
            frame,
            "approved",
            "binary_classification",
            "roc_auc",
            "lr",
        )
        return built, frame


class Golden:
    """Fixtures of the golden tests."""

    @pytest.fixture
    def golden(
        self,
        tmp_path: pathlib.Path,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> Recorder:
        """The recorder, with the temporary directories masked."""
        base = tmp_path_factory.getbasetemp()
        temporary = [
            str(tmp_path),
            str(tmp_path.resolve()),
            str(base),
            str(base.resolve()),
            str(pathlib.Path(tempfile.gettempdir()).resolve()),
            tempfile.gettempdir(),
        ]
        roots = [(root, "<tmp>") for root in temporary]
        roots.append((str(REPOSITORY), "<repo>"))
        roots.append((str(pathlib.Path.home()), "<home>"))
        record = os.environ.get("SCMLE_GOLDEN_RECORD") == "1"
        return Recorder(roots, record)

    @pytest.fixture
    def fitted(self) -> type[Fitted]:
        """The builders of small fitted bundles."""
        return Fitted

    @pytest.fixture(scope="session")
    def trained(
        self, tmp_path_factory: pytest.TempPathFactory
    ) -> types.SimpleNamespace:
        """One small project trained once for the whole session.

        Only logistic regression and the dummy baseline may run, and the
        budget is far above what they need, so no step is cut short by the
        clock and the run is the same on every machine load. Every optional
        extra is hidden while it plans and runs, so its decisions are those
        of a core-only install whichever extras are installed.

        The folder is unnumbered: a numbered `trained` folder takes the next
        free suffix, so its path, which the goldens record, would depend on
        how many other tests asked for one earlier in the session.
        """
        base = tmp_path_factory.mktemp("trainedsession", numbered=False)
        frame = Trainer.people()
        frame.to_csv(base / "people.csv", index=False)
        with pytest.MonkeyPatch.context() as patch:
            extras.Extras.hide(patch)
            patch.setenv("SCMLE_CONFIRMATIONS", str(base / "confirmations"))
            patch.setenv("SCMLE_CUSTODY", str(base / "custody"))
            project = Trainer.project(base / "people.csv", base / "project")
            plan = project.plan()
            run = project.run()
            saved = run.bundle.save(base / "saved")
        return types.SimpleNamespace(
            base=base,
            frame=frame,
            project=project,
            plan=plan,
            run=run,
            saved=saved,
        )

    @pytest.fixture
    def trainer(self) -> type["Trainer"]:
        """The builders of small, fast projects."""
        return Trainer


class Trainer:
    """Small projects whose runs do not depend on the clock."""

    keep = frozenset({"logistic_regression", "dummy"})

    @staticmethod
    def people(rows: int = 200, seed: int = 0) -> pandas.DataFrame:
        """A table of people with an identifier and a binary outcome."""
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "id": [f"P-{n:04d}" for n in range(rows)],
                "a": rng.normal(size=rows).round(6),
                "b": rng.normal(size=rows).round(6),
                "c": rng.choice(list("xyz"), rows),
            }
        )
        frame["y"] = (frame.a + rng.normal(size=rows) > 0).astype(int)
        return frame

    @staticmethod
    def candidates() -> tasks.Candidates:
        """Excludes every model but those in `keep`."""
        names = scmle.models.registry.Catalog.stock().adapters
        return tasks.Candidates(models=sorted(set(names) - Trainer.keep))

    @staticmethod
    def project(data: Any, directory: pathlib.Path, **options: Any):
        """A project of the fast candidates with a generous budget."""
        options.setdefault("identifiers", ["id"])
        options.setdefault("budget", 600)
        options.setdefault("seed", 0)
        options.setdefault("models", Trainer.candidates())
        return support.Support.make_project(
            data, options.pop("target", "y"), directory=directory, **options
        )


golden = Golden().golden
fitted = Golden().fitted
trained = Golden().trained
trainer = Golden().trainer
