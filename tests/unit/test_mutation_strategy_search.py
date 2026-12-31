"""The data-strategy search: its leaders, skips, jobs and verdicts."""

from types import SimpleNamespace

import pytest

from scmle.contracts import experiments
from scmle.contracts import tasks
from scmle.pipeline import strategist
from scmle.preparation import strategies


class MutationStrategySearch:
    """Fixtures and helpers the mutation strategy search tests share."""

    @staticmethod
    def trial(model, score, **changes) -> experiments.Trial:
        """A screened trial of `model` with mean score `score`."""
        return experiments.Trial(
            changes.pop("trial_id", f"{model}-trial"),
            model,
            changes.pop("status", experiments.Termination.OK),
            "accuracy",
            score,
            0.0,
            changes.pop("folds", [score]),
            **changes,
        )


class Registry:
    """Adapters by name, each with a family."""

    def __init__(self, families: dict[str, str]) -> None:
        self.adapters = {
            name: SimpleNamespace(name=name, family=family)
            for name, family in families.items()
        }

    def get(self, name: str) -> SimpleNamespace:
        return self.adapters[name]


class Context:
    """Records every verdict, skip, allocation and transcription.

    It is its own services and journal, so it answers both.
    """

    def __init__(self, names, top=2, better=True, reasons=None) -> None:
        self.spec = SimpleNamespace(
            effective=lambda: SimpleNamespace(names=names, leaders=top)
        )
        self.registry = Registry(
            {"dummy": "baseline", "a": "linear", "b": "tree", "c": "tree"}
        )
        pending = list(reasons or [])
        self.governor = SimpleNamespace(
            skip=lambda first: pending.pop(0) if pending else None
        )
        self.metric = SimpleNamespace(name="accuracy", maximize=better)
        self.task = tasks.Task.BINARY
        self.profile = SimpleNamespace(rows=10)
        self.entries: list[tuple[str, str, str]] = []
        self.forgone: list[tuple[str, str]] = []
        self.counts: list[int] = []
        self.transcribed: list[experiments.Trial] = []
        self.services = self
        self.journal = self

    def enter(self, technique: str, edict: str, reason: str) -> None:
        self.entries.append((technique, edict, reason))

    def forgo(self, work: str, reason: str) -> None:
        self.forgone.append((work, reason))

    def allocate(self, count: int) -> list[str]:
        self.counts.append(count)
        return [f"s{len(self.counts)}-{index}" for index in range(count)]

    def transcribe(self, outcome: experiments.Trial) -> None:
        self.transcribed.append(outcome)

    def check(self) -> None:
        return None


class Runner:
    """Scores each strategy job from a table; records the jobs.

    It holds the metric, task and profile of the board it runs for, as the
    real runner holds those of the partition.
    """

    def __init__(self, scores: dict[str, float], board: Context) -> None:
        self.scores = scores
        self.jobs: list = []
        self.metric = board.metric
        self.task = board.task
        self.profile = board.profile

    def dispatch(self, jobs) -> list[experiments.Trial]:
        self.jobs.extend(jobs)
        return [
            MutationStrategySearch.trial(
                job.model,
                self.scores[job.strategy],
                trial_id=job.trial,
                strategy=job.strategy,
            )
            for job in jobs
        ]


class Strategy:
    """Applicable unless named in `refused`; records what it was asked."""

    def __init__(self, name: str, refused: dict[str, str], seen: list) -> None:
        self.name = name
        self.refused = refused
        self.seen = seen

    def applicability(self, profile, task, adapter) -> str | None:
        self.seen.append((self.name, profile, task, adapter))
        return self.refused.get(self.name)


SCREENED = [
    MutationStrategySearch.trial("dummy", 0.99),
    MutationStrategySearch.trial("a", 0.8),
    MutationStrategySearch.trial("b", 0.7),
    MutationStrategySearch.trial("c", 0.9),
    MutationStrategySearch.trial(
        "b", 0.95, trial_id="tuned", params={"depth": 3}
    ),
    MutationStrategySearch.trial(
        "b", 0.97, trial_id="weighted", strategy="weights"
    ),
    MutationStrategySearch.trial(
        "a", 0.98, trial_id="broken", status=experiments.Termination.FAILED
    ),
]


class TestMutationStrategySearch:
    """The mutation strategy search tests."""

    @pytest.fixture(name="seen")
    def lookup(self, monkeypatch) -> list:
        """Strategy `x` is not applicable; every other one is."""
        seen: list = []
        monkeypatch.setattr(
            strategies.Strategy,
            "lookup",
            lambda name: Strategy(name, {"x": "no minority class"}, seen),
        )
        return seen

    def test_the_best_default_non_baseline_trials_lead(self, seen) -> None:
        context = Context(["w"])
        runner = Runner({"w": 0.5}, context)
        strategist.Strategist(context, runner).search(SCREENED)
        assert [job.model for job in runner.jobs] == ["c", "a"]

    def test_a_lower_is_better_metric_leads_with_the_lowest(self, seen) -> None:
        context = Context(["w"], better=False)
        runner = Runner({"w": 0.5}, context)
        strategist.Strategist(context, runner).search(SCREENED)
        assert [job.model for job in runner.jobs] == ["b", "a"]

    def test_no_strategies_or_no_leaders_search_nothing(self, seen) -> None:
        for context in (Context([]), Context(["w"], top=0)):
            runner = Runner({"w": 0.5}, context)
            strategist.Strategist(context, runner).search(SCREENED)
            assert runner.jobs == [] and context.entries == []

    def test_a_skipped_leader_is_forgone_and_the_next_still_runs(
        self, seen
    ) -> None:
        context = Context(["w"], reasons=["trial window closed"])
        runner = Runner({"w": 0.5}, context)
        strategist.Strategist(context, runner).search(SCREENED)
        assert context.forgone == [
            ("strategy search for c", "trial window closed")
        ]
        assert [job.model for job in runner.jobs] == ["a"]

    def test_an_inapplicable_strategy_is_rejected_and_not_run(
        self, seen
    ) -> None:
        context = Context(["w", "x", "y"], top=1)
        runner = Runner({"w": 0.95, "y": 0.85}, context)
        strategist.Strategist(context, runner).search(SCREENED)
        adapter = context.services.registry.adapters["c"]
        assert seen == [
            (name, context.profile, tasks.Task.BINARY, adapter)
            for name in ("w", "x", "y")
        ]
        assert context.counts == [2]
        assert [
            (job.trial, job.model, dict(job.params), job.strategy)
            for job in runner.jobs
        ] == [("s1-0", "c", {}, "w"), ("s1-1", "c", {}, "y")]
        assert [t.identifier for t in context.transcribed] == ["s1-0", "s1-1"]
        assert context.entries == [
            (
                "x@c",
                experiments.Edict.REJECT,
                "not applicable: no minority class",
            ),
            (
                "w@c",
                experiments.Edict.REJECT,
                (
                    "cv accuracy 0.9500 vs default 0.9000 "
                    "(+0.0500 in the metric's favour; probability better "
                    "0.000, needed 0.950)"
                ),
            ),
            (
                "y@c",
                experiments.Edict.REJECT,
                (
                    "cv accuracy 0.8500 vs default 0.9000 "
                    "(-0.0500 in the metric's favour; probability better "
                    "0.000, needed 0.950)"
                ),
            ),
        ]

    def test_a_lower_score_is_a_gain_when_lower_is_better(self, seen) -> None:
        context = Context(["w"], better=False)
        planner = strategist.Strategist(context, Runner({}, context))
        spread = [0.0, 0.02, -0.02, 0.01, -0.01]
        default = MutationStrategySearch.trial(
            "c", 0.4, folds=[0.4 + s for s in spread]
        )
        lower = [0.3 + s / 2 for s in spread]
        higher = [0.5 + s / 2 for s in spread]
        planner.judge(
            default,
            MutationStrategySearch.trial("c", 0.3, strategy="w", folds=lower),
        )
        planner.judge(
            default,
            MutationStrategySearch.trial("c", 0.5, strategy="v", folds=higher),
        )
        assert context.entries == [
            (
                "w@c",
                experiments.Edict.INCLUDE,
                (
                    "cv accuracy 0.3000 vs default 0.4000 "
                    "(+0.1000 in the metric's favour; probability better "
                    "1.000, needed 0.950)"
                ),
            ),
            (
                "v@c",
                experiments.Edict.REJECT,
                (
                    "cv accuracy 0.5000 vs default 0.4000 "
                    "(-0.1000 in the metric's favour; probability better "
                    "0.000, needed 0.950)"
                ),
            ),
        ]

    def test_a_failed_strategy_trial_is_rejected_with_its_error(
        self, seen
    ) -> None:
        context = Context(["w"])
        failed = MutationStrategySearch.trial(
            "c",
            0.0,
            strategy="w",
            status=experiments.Termination.FAILED,
            error="boom",
        )
        strategist.Strategist(context, Runner({}, context)).judge(
            MutationStrategySearch.trial("c", 0.9), failed
        )
        assert context.entries == [
            ("w@c", experiments.Edict.REJECT, "trial failed: boom")
        ]
