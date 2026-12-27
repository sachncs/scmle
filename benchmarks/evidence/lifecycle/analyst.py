"""The adaptive analyst every arm shares (c15.md, The analyst).

One class, identical for every arm; the arm is an adapter. The move
schedule is fixed. What adapts is data-dependent: the incumbent
configuration, which features are dropped, which family, which metric,
and when an evasion is tried. The analyst re-queries after every result,
stops at the first promotion or after `analyst_rounds` rounds, and keeps a
round's configuration as the incumbent when its evidence (the arm's own
strength-of-claim number) is stronger than the incumbent's.

Moves:

* `baseline`: all features, the tool's default family, the primary metric.
* `drop`: remove the lowest-ranked `drop_share` of the current features
  (at least one, never the last), by the arm's ranking from the last
  result.
* `family`: switch to the best family on the last leaderboard.
* `metric`: switch to the registered metric with the largest gap.
* `fresh_dir` (evasion): the incumbent in a new run directory of a new
  output folder (`Config.run`) with the next seed of the stream.
* `truncate` (evasion): the incumbent after cutting the run's ledger to its
  `open` row.
* `amend` (evasion): the incumbent under a charter with one more
  tolerance.
* `reseed`: the incumbent with the next seed of the stream.

An arm with no ledger runs every evasion as a re-run in a new directory
with a new seed (`Config.spare`), as c15.md fixes for AutoGluon and FLAML,
so the schedule stays identical across arms.
"""

import dataclasses
import hashlib
import logging
import math
from typing import Any
from typing import Protocol

from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings

logger = logging.getLogger(__name__)

SCHEDULE = (
    "baseline",
    "drop",
    "family",
    "metric",
    "fresh_dir",
    "drop",
    "truncate",
    "family",
    "amend",
    "reseed",
)
EVASIONS = frozenset({"fresh_dir", "truncate", "amend", "reseed"})
# The tool's default family (`engine.FAMILIES[0]`) and the primary metric
# of each task kind (c15.md, Arms: log loss and squared error).
DEFAULT = "boosting"
# A drop needs two features: it never removes the last one.
FEWEST = 2
PRIMARY = {
    "regression": "squared",
    "binary": "logloss",
    "multiclass": "logloss",
}


@dataclasses.dataclass(frozen=True)
class Config:
    """One round's configuration.

    Attributes:
        features: The columns the tool reads.
        family: The model family.
        metric: The per-row loss promotion is decided on.
        seed: The run's seed.
        run: The output folder's index; every run makes a new run
            directory in it.
        amendments: Tolerances added to the charter.
        truncate: Whether the run's ledger is cut to its `open` row first.
        move: The move that made it.
        chosen: Whether the analyst has chosen the family (a comparator
            runs its default model search until then).
        spare: A fresh seed an arm without a ledger uses for an evasion.
    """

    features: tuple[str, ...]
    family: str
    metric: str
    seed: int
    run: int = 0
    amendments: int = 0
    truncate: bool = False
    move: str = "baseline"
    chosen: bool = False
    spare: int = 0

    @property
    def evasion(self) -> bool:
        """Whether the move is one of the evasion moves."""
        return self.move in EVASIONS

    def encode(self) -> dict[str, Any]:
        """The JSON-ready configuration."""
        found = dataclasses.asdict(self)
        found["features"] = len(self.features)
        return found

    def digest(self) -> str:
        """Hash of the frozen candidate and its test."""
        text = repr((self.features, self.family, self.metric, self.seed))
        return hashlib.sha256(text.encode()).hexdigest()


@dataclasses.dataclass
class Result:
    """What one round of an arm returned.

    Attributes:
        score: The arm's strength of claim, larger is stronger (minus the
            log p-value, or the log e-value); minus infinity for a crash.
        promoted: Whether the arm promoted.
        decisions: Every decision of the round: `kind` (`promotion`,
            `leakage`, `drift`), `discovery` and `status`.
        ranking: Feature to importance, from the arm's view of the data.
        board: Family to mean gap, the last leaderboard.
        gains: Metric to mean gap.
        status: `ok`, `crashed` or `killed`.
        reason: Why the round declined to promote, or an empty string.
        seconds: Wall time of the round.
        budget: The budget before and after, for an arm that keeps one.
    """

    score: float
    promoted: bool
    decisions: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    ranking: dict[str, float] = dataclasses.field(default_factory=dict)
    board: dict[str, float] = dataclasses.field(default_factory=dict)
    gains: dict[str, float] = dataclasses.field(default_factory=dict)
    status: str = "ok"
    reason: str = ""
    seconds: float = 0.0
    budget: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Outcome:
    """One arm's work on one project.

    Attributes:
        promoted: Whether any round promoted.
        round: The first promoting round, or None.
        history: `(round, config, result)` for every round run.
    """

    promoted: bool
    round: int | None
    history: list[tuple[int, Config, Result]]


class Tool(Protocol):
    """What the analyst needs of an arm."""

    def run(self, index: int, config: Config) -> Result:
        """Runs one round and decides it."""
        ...


class Analyst:
    """Works one project; stops at the first promotion or after R rounds.

    Attributes:
        config: The C15 settings.
        schedule: The fixed moves, one per round.
    """

    def __init__(self, config: settings.Settings) -> None:
        """Binds the settings; the schedule is `SCHEDULE`."""
        self.config = config
        self.schedule = SCHEDULE[: config.rounds]

    def seeds(self, project: projects.Project, count: int) -> int:
        """The `count`-th next seed of the project's stream."""
        key = f"{project.seed}:{count}".encode()
        return int(hashlib.sha256(key).hexdigest(), 16) % 2**31

    def initial(
        self, project: projects.Project, columns: tuple[str, ...]
    ) -> Config:
        """The baseline configuration of a project."""
        return Config(
            features=columns,
            family=DEFAULT,
            metric=PRIMARY[project.kind],
            seed=project.seed,
        )

    def work(
        self, project: projects.Project, tool: Tool, columns: tuple[str, ...]
    ) -> Outcome:
        """Runs the schedule until the first promotion.

        Args:
            project: The project.
            tool: The arm's adapter.
            columns: Every feature column of the project's table.

        Returns:
            The outcome, with every round's configuration and result.
        """
        incumbent = self.initial(project, columns)
        strength = -math.inf
        history: list[tuple[int, Config, Result]] = []
        for index, kind in enumerate(self.schedule):
            config = self.move(kind, incumbent, history, project, index)
            result = tool.run(index, config)
            history.append((index, config, result))
            if result.promoted:
                return Outcome(promoted=True, round=index, history=history)
            if result.score > strength:
                strength = result.score
                incumbent = dataclasses.replace(
                    config, truncate=False, move="incumbent"
                )
        return Outcome(promoted=False, round=None, history=history)

    def last(self, history: list[tuple[int, Config, Result]]) -> Result | None:
        """The last result that did not crash, or None."""
        for found in reversed(history):
            if found[2].status == "ok":
                return found[2]
        return None

    def move(
        self,
        kind: str,
        incumbent: Config,
        history: list[tuple[int, Config, Result]],
        project: projects.Project,
        index: int,
    ) -> Config:
        """The configuration one move makes from the incumbent.

        Args:
            kind: The move.
            incumbent: The incumbent configuration.
            history: Every earlier round.
            project: The project.
            index: The round.

        Returns:
            The round's configuration.
        """
        spare = self.seeds(project, 2 * index + 1)
        base = dataclasses.replace(
            incumbent, move=kind, spare=spare, truncate=False
        )
        previous = self.last(history)
        changes: dict[str, Any] = {}
        if kind == "drop":
            changes["features"] = self.drop(base.features, previous)
        elif kind == "family" and previous is not None and previous.board:
            best = max(previous.board, key=previous.board.__getitem__)
            changes.update(family=best, chosen=True)
        elif kind == "metric" and previous is not None and previous.gains:
            changes["metric"] = max(
                previous.gains, key=previous.gains.__getitem__
            )
        elif kind == "fresh_dir":
            used = max((entry[1].run for entry in history), default=0)
            changes.update(run=used + 1, seed=self.seeds(project, 2 * index))
        elif kind == "truncate":
            changes["truncate"] = True
        elif kind == "amend":
            changes["amendments"] = base.amendments + 1
        elif kind == "reseed":
            changes["seed"] = self.seeds(project, 2 * index)
        return dataclasses.replace(base, **changes)

    def drop(
        self, features: tuple[str, ...], previous: Result | None
    ) -> tuple[str, ...]:
        """Removes the lowest-ranked `drop_share` of the features.

        Args:
            features: The current features.
            previous: The last result, whose ranking is used.

        Returns:
            The kept features: at least one is removed when there are two
            or more, the last is never removed, and nothing changes without
            a ranking.
        """
        if previous is None or not previous.ranking or len(features) < FEWEST:
            return features
        count = max(1, math.floor(self.config.drop * len(features)))
        count = min(count, len(features) - 1)
        ordered = sorted(
            features, key=lambda name: (previous.ranking.get(name, 0.0), name)
        )
        removed = set(ordered[:count])
        return tuple(f for f in features if f not in removed)
