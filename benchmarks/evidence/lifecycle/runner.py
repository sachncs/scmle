"""Runs the arms over the projects, append-only and resumable.

c15.md, Stopping rule: fixed n, every project on every arm in stream order,
no interim look. A run of 501 projects on six arms takes hundreds of
CPU-hours, so every finished (arm, project) row is appended at once to
`lifecycle.jsonl` (one JSON object per line, flushed and synced) and a
restarted run skips the rows already there: an interrupted run loses at
most the project in progress. The rows file is never rewritten.

`Runner.write` then builds `lifecycle.json`: failures and exclusions first
(c15.md, What is reported if it fails), then the verdict, the per-arm
rates with their bounds, and every row. A project is scored only when
every arm asked for has finished it.
"""

import collections
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import competitor
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import rivals
from benchmarks.evidence.lifecycle import scoring
from benchmarks.evidence.lifecycle import settings

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DOCUMENT = HERE.parent / "lifecycle.json"
ROWS = HERE.parent / "lifecycle.jsonl"
KINDS = {
    "full": arms.Full,
    "plain": arms.Plain,
    "single": arms.Single,
    "promotion": arms.Promotion,
    "autogluon": rivals.Gluon,
    "flaml": rivals.Flame,
}


class Runner:
    """Runs the arms over a list of projects.

    Attributes:
        config: The C15 settings.
        stream: The seed stream.
        rows: The append-only rows file.
        document: The summary document.
    """

    def __init__(
        self,
        config: settings.Settings,
        stream: str = settings.STREAM,
        rows: Path = ROWS,
        document: Path = DOCUMENT,
    ) -> None:
        """Binds the settings and the files."""
        self.config = config
        self.stream = stream
        self.rows = rows
        self.document = document

    def read(self) -> list[dict[str, Any]]:
        """Every row appended so far; a torn last line is skipped."""
        if not self.rows.exists():
            return []
        found = []
        for line in self.rows.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                found.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("skipping a torn row in %s", self.rows)
        return found

    def done(self) -> set[tuple[str, str]]:
        """The (arm, project) pairs already finished in this stream."""
        return {
            (r["arm"], r["project"])
            for r in self.read()
            if r.get("stream") == self.stream
        }

    def append(self, row: dict[str, Any]) -> None:
        """Appends one row and syncs it to disk."""
        self.rows.parent.mkdir(parents=True, exist_ok=True)
        torn = False
        if self.rows.exists() and self.rows.stat().st_size:
            with self.rows.open("rb") as source:
                source.seek(-1, os.SEEK_END)
                torn = source.read(1) != b"\n"
        with self.rows.open("a", encoding="utf-8", newline="\n") as handle:
            # A write cut short leaves a line without its end; ending it
            # keeps the new row on a line of its own (`read` skips it).
            handle.write(
                ("\n" if torn else "") + json.dumps(row, sort_keys=True) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())

    def run(
        self, chosen: list[projects.Project], names: tuple[str, ...]
    ) -> int:
        """Runs every arm on every project not yet done.

        Args:
            chosen: The projects, in stream order.
            names: The arms to run.

        Returns:
            How many rows were appended.
        """
        finished = self.done()
        worker = analyst.Analyst(self.config)
        score = scoring.Score()
        appended = 0
        for project in chosen:
            pending = [n for n in names if (n, project.name) not in finished]
            if not pending:
                continue
            shared = engine.Engine(project, self.config)
            with tempfile.TemporaryDirectory(prefix="lifecycle-") as folder:
                for name in pending:
                    arm = KINDS[name](self.config)
                    arm.start(project, shared, Path(folder) / name)
                    outcome = worker.work(project, arm, shared.columns())
                    row = score.row(name, project, outcome)
                    row["stream"] = self.stream
                    self.append(row)
                    appended += 1
                    logger.info(
                        "%s on %s: %d promotions in %d rounds",
                        name,
                        project.name,
                        row["promotions"],
                        row["rounds"],
                    )
        return appended

    def digest(self) -> str:
        """SHA-256 of the harness and the competitors' environments.

        c15.md, Grader: the digest covers the analyst, the charter template
        (`product.Product.charter`) and the competitor lock files.

        Returns:
            The hash over every module of this package and every lock file
            (`competitor.LOCKS`), each by name and content.
        """
        found = hashlib.sha256()
        files = [*HERE.glob("*.py"), *competitor.LOCKS.values()]
        for path in sorted(files, key=lambda found: found.name):
            found.update(path.name.encode())
            found.update(hashlib.sha256(path.read_bytes()).digest())
        return found.hexdigest()

    def write(
        self,
        chosen: list[projects.Project],
        names: tuple[str, ...],
        exclusions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Builds and writes the summary document from the rows.

        Args:
            chosen: The projects of the run.
            names: The arms of the run.
            exclusions: Every replaced draw, with its reason.

        Returns:
            The document written to `document`.
        """
        wanted = {p.name for p in chosen}
        rows = [
            r
            for r in self.read()
            if r.get("stream") == self.stream
            and r["project"] in wanted
            and r["arm"] in names
        ]
        complete = {
            p
            for p in wanted
            if all(
                any(r["project"] == p and r["arm"] == n for r in rows)
                for n in names
            )
        }
        scored = [r for r in rows if r["project"] in complete]
        report = scoring.Report(self.config)
        stats = {
            n: report.arm([r for r in scored if r["arm"] == n]) for n in names
        }
        counted = collections.Counter(
            p.population for p in chosen if p.name in complete
        )
        nulls = counted[projects.REAL] + counted[projects.SIMULATED]
        signals = counted[projects.SIGNAL]
        secondaries = counted[projects.SECONDARY]
        document = {
            "claim": "C15",
            "failures": [
                r
                for r in scored
                if r["crashes"] or r["kills"] or r["recoveries"]
            ],
            "exclusions": exclusions,
            "stream": self.stream,
            "registered": nulls == self.config.projects
            and signals == self.config.signals
            and secondaries == self.config.secondaries
            and set(settings.ARMS) <= set(names),
            "projects": {
                "null": nulls,
                "signal": signals,
                "secondary": secondaries,
                "pending": len(wanted - complete),
            },
            "verdict": report.verdict(stats),
            "arms": stats,
            "settings": {
                k: getattr(self.config, k) for k in settings.Settings.NAMES
            },
            "code": self.digest(),
            "rows": scored,
        }
        self.document.write_text(
            json.dumps(document, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        return document
