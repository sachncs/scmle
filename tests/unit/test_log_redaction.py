"""No row value, category level or secret reaches a log record or a run file.

A small end-to-end run plants each kind of sensitive value and captures
every `scmle` logger at DEBUG, unfiltered: the records are checked as the
code emits them, before `logs.Redact` runs, so a leak is found at its source
and not hidden by the handler's mask. Every file the run writes (artifacts,
diagnostics, cards, the report, the experiment store) is then searched for
each value.

Exclusions, stated first: the model bundle and the dataset profile must
hold a frequent category level. The bundle encodes it (`pipeline.joblib`,
`novelty.joblib`), validates requests against it (`schema.json`) and
monitors drift on its frequency (`reference.json`); the profile keeps a
level only when at least `artifacts.FLOOR` rows share it (k-anonymity), so
a frequent level is not a row value there. Those five files are named in
`CARRIERS` and the level is still refused everywhere else, in every log
record, and a rare level (one row, so a row value) is refused in every
file outside the model bundle.
"""

import io
import logging
import pathlib
import sys

import numpy
import pandas
import pytest

from scmle.runtime import logs
from tests import support

ROW = "zqrowvalue"
"""Prefix of the per-row text values; no run writes it unless it copies a row."""
LEVEL = "zqcategorylevel"
"""A frequent category level of the `region` column."""
RARE = "zqrarelevel"
"""A category level held by one row, so a row value."""
KEY = "sk-zq" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
"""An API-key-shaped secret, planted in the environment."""
PASSWORD = "zqPassw0rdPlanted"
"""A password, planted in the cluster address of the configuration."""
ROWS = 300
MODEL = "model"
CARRIERS = frozenset(
    {
        "dataset_profile.json",
        "model/novelty.joblib",
        "model/pipeline.joblib",
        "model/reference.json",
        "model/schema.json",
    }
)


class Keeper(logging.Handler):
    """Keeps every record it sees, with no filter and no formatter."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def texts(self) -> list[str]:
        """Each record's message, traceback and stack as one text."""
        formatter = logging.Formatter()
        return [
            " ".join(
                [
                    record.getMessage(),
                    formatter.formatException(record.exc_info)
                    if record.exc_info
                    else "",
                    record.stack_info or "",
                ]
            )
            for record in self.records
        ]


class Planted:
    """A run over a table holding every planted value."""

    @staticmethod
    def frame() -> pandas.DataFrame:
        """The table: a signal, a categorical column and per-row text."""
        rng = numpy.random.default_rng(0)
        signal = rng.normal(size=ROWS)
        region = numpy.where(
            rng.random(ROWS) < 0.4,
            LEVEL,
            numpy.where(rng.random(ROWS) < 0.5, "north", "south"),
        ).astype(object)
        region[7] = RARE
        noise = rng.normal(scale=0.5, size=ROWS)
        return pandas.DataFrame(
            {
                "signal": signal,
                "region": region,
                "note": [f"{ROW}{i:04d}" for i in range(ROWS)],
                "y": (signal + (region == LEVEL) + noise > 0.5).astype(int),
            }
        )


class TestLogRedaction:
    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        """Runs the planted project; yields its directory and its records."""
        directory = tmp_path_factory.mktemp("planted")
        keeper = Keeper()
        package = logging.getLogger(logs.PACKAGE)
        named = [
            logging.getLogger(name)
            for name in list(logging.Logger.manager.loggerDict)
            if name == logs.PACKAGE or name.startswith(logs.PACKAGE + ".")
        ]
        saved = [(item, item.level, item.propagate) for item in named]
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("OPENAI_API_KEY", KEY)
            patch.setenv("SCMLE_API_KEY", KEY)
            for item in named:
                item.setLevel(logging.NOTSET)
                item.propagate = True
            package.setLevel(logging.DEBUG)
            package.addHandler(keeper)
            try:
                support.Support.make_project(
                    Planted.frame(),
                    "y",
                    directory=directory,
                    budget=60,
                    address=f"ray://admin:{PASSWORD}@localhost:10001",
                ).run()
            finally:
                package.removeHandler(keeper)
                for item, level, propagate in saved:
                    item.setLevel(level)
                    item.propagate = propagate
        files = {
            path.relative_to(directory): path.read_bytes()
            for path in directory.rglob("*")
            if path.is_file()
        }
        return files, keeper

    @staticmethod
    def carrying(files, value):
        """The files under each run directory that hold `value`."""
        return sorted(
            str(pathlib.PurePosixPath(*path.parts[1:]))
            if len(path.parts) > 1
            else str(path)
            for path, body in files.items()
            if value.encode() in body
        )

    def test_the_run_logged_at_debug_and_wrote_its_files(self, run):
        files, keeper = run
        assert len(keeper.records) > 100
        assert any(r.levelno == logging.DEBUG for r in keeper.records)
        names = {path.name for path in files}
        assert {"config.json", "report.html", "model_card.json"} <= names
        assert any("diagnostics" in path.parts for path in files)

    @pytest.mark.parametrize("value", [ROW, LEVEL, RARE, KEY, PASSWORD])
    def test_no_record_holds_a_planted_value(self, run, value):
        keeper = run[1]
        assert [text for text in keeper.texts() if value in text] == []

    @pytest.mark.parametrize("value", [ROW, KEY, PASSWORD])
    def test_no_file_holds_a_row_value_or_a_secret(self, run, value):
        assert self.carrying(run[0], value) == []

    def test_the_rare_level_stays_inside_the_model_bundle(self, run):
        outside = [
            name
            for name in self.carrying(run[0], RARE)
            if not name.startswith(MODEL + "/")
        ]
        assert outside == []

    def test_a_frequent_level_is_only_in_the_model_and_the_profile(self, run):
        assert set(self.carrying(run[0], LEVEL)) <= CARRIERS

    def test_the_stored_address_keeps_the_host_not_the_password(self, run):
        stored = [
            body.decode()
            for path, body in run[0].items()
            if path.name == "config.json"
        ]
        assert stored
        assert all("admin:[redacted]@localhost:10001" in t for t in stored)


class TestRedact:
    @staticmethod
    def handled(message, *args, error=None):
        """The text `logs.Handler` writes for one record."""
        stream = io.StringIO()
        handler = logs.Handler(stream=stream)
        record = logging.LogRecord(
            "scmle.tests.redact", logging.INFO, __file__, 1, message, args, None
        )
        if error is not None:
            try:
                raise error
            except type(error):
                record.exc_info = sys.exc_info()
        handler.handle(record)
        return stream.getvalue()

    @pytest.mark.parametrize(
        ("message", "argument"),
        [
            ("connecting with password=%s", PASSWORD),
            ("joining %s", f"ray://admin:{PASSWORD}@host:1"),
            ("key %s", KEY),
            ('settings {"api_key": "%s"}', PASSWORD),
        ],
    )
    def test_a_secret_is_masked(self, message, argument):
        written = self.handled(message, argument)
        secret = PASSWORD if PASSWORD in argument else KEY
        assert secret not in written
        assert logs.REDACTED in written

    def test_a_secret_in_a_traceback_is_masked(self):
        written = self.handled(
            "failed", error=ValueError(f"password={PASSWORD}")
        )
        assert "ValueError" in written
        assert PASSWORD not in written

    def test_a_frame_argument_becomes_its_shape(self):
        frame = pandas.DataFrame({"region": [LEVEL, RARE]})
        written = self.handled("rows %s", frame)
        assert LEVEL not in written
        assert RARE not in written
        assert "<DataFrame shape=(2, 1)>" in written
        assert "<ndarray shape=(2,)>" in self.handled(
            "values %s", frame["region"].to_numpy()
        )

    def test_a_digest_and_plain_words_are_kept(self):
        digest = "0123456789abcdef" * 4
        written = self.handled("bundle %s holds %d rows", digest, 12)
        assert digest in written
        assert "holds 12 rows" in written
