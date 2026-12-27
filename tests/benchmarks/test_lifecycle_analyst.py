"""C15 harness: the adaptive analyst every arm shares."""

import dataclasses

import pytest

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings

COLUMNS = tuple(f"x{i}" for i in range(8))
# Rounds of the product-backed determinism check: a baseline and a move.
TWO = 2


class Scripted:
    """A tool whose results are a fixed function of the configuration."""

    def __init__(self, promote: int | None = None) -> None:
        """Promotes in round `promote`, or never."""
        self.promote = promote
        self.seen: list[analyst.Config] = []

    def run(self, index: int, config: analyst.Config) -> analyst.Result:
        """A deterministic result from the configuration."""
        self.seen.append(config)
        return analyst.Result(
            score=float(len(config.features) + config.seed % 7),
            promoted=index == self.promote,
            ranking={c: float(i) for i, c in enumerate(COLUMNS)},
            board={"boosting": 0.1, "linear": 0.3, "forest": 0.2},
            gains={"logloss": 0.0, "brier": 0.2, "error": 0.1},
        )


class TestAnalyst:
    """The schedule, the moves and determinism."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    @pytest.fixture
    def project(self) -> projects.Project:
        """A small simulated null project."""
        return projects.Project(
            "test", projects.SIMULATED, "gaussian", "binary", 11, rows=300
        )

    def test_schedule_is_the_registered_one(self, config, project):
        """Ten rounds, in c15.md's order, when nothing promotes."""
        tool = Scripted()
        outcome = analyst.Analyst(config).work(project, tool, COLUMNS)
        moves = [c.move for c in tool.seen]
        assert len(moves) == config.rounds
        assert tuple(moves) == analyst.SCHEDULE
        assert not outcome.promoted

    def test_stops_at_the_first_promotion(self, config, project):
        """The analyst stops in the promoting round."""
        tool = Scripted(promote=3)
        outcome = analyst.Analyst(config).work(project, tool, COLUMNS)
        assert outcome.promoted
        assert outcome.round == 3
        assert len(outcome.history) == 4

    def test_moves_adapt_to_results(self, config, project):
        """Drop, family and metric follow the last result."""
        tool = Scripted()
        analyst.Analyst(config).work(project, tool, COLUMNS)
        drop, family, metric = tool.seen[1], tool.seen[2], tool.seen[3]
        assert drop.features == COLUMNS[2:]
        assert family.family == "linear"
        assert family.chosen
        assert metric.metric == "brier"

    def test_evasions_change_directory_seed_or_charter(self, config, project):
        """fresh_dir, truncate, amend and reseed act as c15.md says."""
        tool = Scripted()
        analyst.Analyst(config).work(project, tool, COLUMNS)
        fresh, truncate, amend, reseed = (tool.seen[i] for i in (4, 6, 8, 9))
        assert fresh.run == 1
        assert fresh.seed != project.seed
        assert truncate.truncate
        assert amend.amendments == 1
        assert reseed.seed not in {project.seed, fresh.seed}
        assert all(c.evasion for c in (fresh, truncate, amend, reseed))

    def test_scripted_work_is_deterministic(self, config, project):
        """The same project and tool give the same configurations."""
        first, second = Scripted(), Scripted()
        analyst.Analyst(config).work(project, first, COLUMNS)
        analyst.Analyst(config).work(project, second, COLUMNS)
        assert first.seen == second.seen

    def test_real_arm_is_deterministic_under_a_seed(
        self, config, project, tmp_path
    ):
        """Two runs of an scmle arm on one project agree round by round.

        Two rounds keep the four product runs short; the second round's
        configuration already depends on the first round's result.
        """
        config = dataclasses.replace(config, rounds=TWO)
        histories = []
        for attempt in ("first", "second"):
            shared = engine.Engine(project, config)
            arm = arms.Single(config)
            arm.start(project, shared, tmp_path / attempt)
            outcome = analyst.Analyst(config).work(
                project, arm, shared.columns()
            )
            histories.append(
                [
                    (entry[1], entry[2].promoted, entry[2].score)
                    for entry in outcome.history
                ]
                + [entry[2].decisions for entry in outcome.history]
            )
        assert histories[0] == histories[1]

    def test_drop_keeps_the_last_feature(self, config):
        """A drop never removes the last feature."""
        worker = analyst.Analyst(config)
        result = analyst.Result(score=0.0, promoted=False, ranking={"a": 1.0})
        assert worker.drop(("a",), result) == ("a",)
        kept = worker.drop(
            ("a", "b"),
            dataclasses.replace(result, ranking={"a": 1.0, "b": 0.0}),
        )
        assert kept == ("a",)
