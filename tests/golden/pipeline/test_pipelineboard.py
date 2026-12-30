"""Golden tests: a planned board and what the stages compute from it.

The session fixture `prepared` runs `Orchestrator.prepare` (ingestion,
reservation, profiling and planning, with no files written) on a seeded
binary table; the tests read the board's products and call the planning,
cost, trial and search helpers on it.
"""

import hashlib

import numpy

from scmle.contracts import capabilities
from scmle.contracts import experiments
from scmle.pipeline import knowledge
from scmle.pipeline import orchestrator
from scmle.pipeline import planner
from scmle.pipeline import policies
from scmle.pipeline import recommendations
from scmle.pipeline import roster
from scmle.pipeline import rules
from scmle.pipeline import stacking
from scmle.pipeline import strategist
from scmle.pipeline import trials
from scmle.pipeline import tuning
from scmle.pipeline.kinds import rows
from scmle.pipeline.stages import admission
from scmle.pipeline.stages import cost
from scmle.pipeline.stages import planning
from scmle.pipeline.stages import profiling
from scmle.pipeline.stages import surveying
from scmle.pipeline.stages import training
from scmle.runtime import state
from tests.golden import extras

# Models evaluated by the trial tests: the fastest of the plan.
MODELS = ("dummy", "logistic_regression", "decision_tree")
# Plan and trial keys that hold environment facts: the plan identifier
# digests the decisions, which name the optional extras not installed; a
# trial's runtime names the Python and library versions.
ENVIRONMENT = ("identifier", "runtime")


class Views:
    """Stable JSON views of the board's records."""

    @staticmethod
    def plan(made):
        """A plan's record without the decisions about uninstalled extras."""
        record = made.encode()
        record["decisions"] = [
            decision
            for decision in record.get("decisions", [])
            if "missing dependency" not in str(decision.get("reason", ""))
        ]
        return record

    @staticmethod
    def manifest(split):
        """The shape of a split: its row counts, folds and a digest of each."""

        def digest(values):
            return hashlib.sha256(
                ",".join(map(str, values)).encode()
            ).hexdigest()[:16]

        record = split.manifest
        return {
            "training": [len(record.training), digest(record.training)],
            "test": [len(record.test), digest(record.test)],
            "folds": [
                [len(fit), len(check), digest(fit), digest(check)]
                for fit, check in record.folds
            ],
            "notes": list(record.notes),
            "features": list(split.features.columns),
            "target": [len(split.target), digest(split.target.tolist())],
        }


class TestPreparation:
    """What `Orchestrator.prepare` leaves on the board."""

    def test_partition(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        golden.check(
            {
                "task": partition.task,
                "metric": partition.metric.name,
                "split": Views.manifest(partition.split),
                "frame": list(partition.frame.columns),
                "plan": partition.profile.plan,
            }
        )

    def test_blueprint(self, golden, prepared):
        board = prepared[1]
        made = board.get(planning.Blueprint)
        golden.check(
            {
                "plan": Views.plan(made.plan),
                "recommendations": made.recommendations,
                "extensions": made.extensions,
            },
            masked=ENVIRONMENT,
        )

    def test_stages(self, golden, prepared):
        project = prepared[0]
        golden.check(
            [
                [type(stage).__name__, stage.state]
                for stage in project.orchestrator.stages
            ]
        )

    def test_review(self, golden, prepared):
        board = prepared[1]
        review = policies.Review.describe(state.Progress.PLANNING, board)
        lines = [
            line
            for line in review.summary.splitlines()
            if "missing dependency" not in line
        ]
        golden.check(
            {"gate": review.gate, "summary": lines[1:]},
            masked=ENVIRONMENT,
        )


class TestPlanning:
    """The planning rules, recommendations and capability keys."""

    def test_situation(self, golden, prepared, monkeypatch):
        extras.Extras.hide(monkeypatch)
        board = prepared[1]
        partition = board.get(profiling.Partition)
        situation = rules.Situation(
            spec=board.services.spec,
            profile=partition.profile,
            task=partition.task,
        )
        registry = board.services.registry
        golden.check(
            {
                "shape": situation.shape(),
                "window": situation.window(),
                "outlasts": {
                    name: situation.outlasts(registry.get(name))
                    for name in ("hist_gradient_boosting", "random_forest")
                },
                "committee": [
                    rules.Situation.committee(r, c, k)
                    for r, c, k in ((240, 3, 2), (10_000, 50, 0), (5000, 9, 7))
                ],
                "plan": Views.plan(planner.Planner(registry).plan(situation)),
                "ruleset": [
                    type(rule).__name__ for rule in planner.Planner.ruleset()
                ],
            },
            masked=ENVIRONMENT,
        )

    def test_recommendations(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        golden.check(
            {
                "recommend": recommendations.Advisor.recommend(
                    partition.profile, board.services.spec
                ),
                "ruleset": [
                    type(rule).__name__
                    for rule in recommendations.Advisor.ruleset()
                ],
                "advise": recommendations.Advisor.recommend(
                    partition.profile, board.services.spec
                ),
                "knowledge": knowledge.Recommender.fingerprint(
                    partition.profile
                ),
            }
        )

    def test_capabilities(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        keys = {
            family: golden.attempt(
                planning.Planning().requisition, board, partition.task, family
            )
            for family in ("linear", "tree", "baseline")
        }
        record = keys["linear"]["value"].encode()
        golden.check(
            {
                "requisition": keys,
                "decode": capabilities.Coordinate.decode(record),
                "broken": golden.attempt(
                    capabilities.Coordinate.decode,
                    {**record, "task": "dreaming"},
                ),
                "fingerprint": planning.Blueprint.fingerprint(
                    roster.Roster().enrol()
                ),
            }
        )

    def test_admission(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        golden.check(
            {
                "prune": admission.Quarantine.prune(
                    partition.profile.plan, {"x1": "leaks", "absent": "gone"}
                ),
                "graft": surveying.Surveying.graft(
                    board.services.spec, partition.profile
                )
                is partition.profile,
            }
        )


class TestCost:
    """The time-reserve estimates a board implies."""

    def test_reserve(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        golden.check(
            {
                "width": cost.Schedule(board=board).width(),
                "seal": [
                    cost.Schedule(board=board).seal(built=True),
                    cost.Schedule(board=board).seal(built=False),
                ],
                "hold": cost.Schedule(board=board).hold(),
                "dimensions": [
                    cost.Schedule(board=board).dimensions(
                        partition.frame, partition.task
                    ),
                    cost.Schedule(board=board).dimensions(
                        partition.frame, None
                    ),
                ],
            }
        )


class TestTrials:
    """Cross-validated trials and the searches that read them."""

    def test_runner(self, golden, prepared):
        board = prepared[1]
        partition = board.get(profiling.Partition)
        runner = trials.Runner(board, partition)
        made = [
            runner.run(f"t{index}", name) for index, name in enumerate(MODELS)
        ]
        cheap = runner.run("t9", "logistic_regression", folds=2)
        payload = runner.payload(trials.Job(trial="t8", model="dummy"))
        tuner = tuning.Tuner(board, runner)
        golden.check(
            {
                "trials": made,
                "rung": cheap,
                "workers": runner.workers,
                "lose": payload.lose(RuntimeError("worker died")),
                "ladder": tuner.ladder(),
                "shortlist": tuner.shortlist(made),
                "members": [
                    trial.identifier
                    for trial in stacking.Stacker(board, runner).members(
                        made, 2
                    )
                ],
                "plain": [strategist.Strategist.plain(trial) for trial in made],
                "odds": [
                    strategist.Strategist.odds(made[1], made[0], 1),
                    strategist.Strategist.odds(made[2], made[1], -1),
                ],
                "starved": training.Training.starved(made),
            },
            masked=ENVIRONMENT,
        )

    def test_helpers(self, golden, prepared):
        board = prepared[1]
        registry = board.services.registry
        golden.check(
            {
                "summarise": [
                    trials.Payload.summarise(numpy.arange(5)),
                    trials.Payload.summarise(numpy.array(["b", "a"])),
                ],
                "requirements": {
                    name: sorted(
                        trials.Payload.requirements(registry.get(name))
                    )
                    for name in MODELS
                },
                "starved": [
                    training.Training.starved([]),
                    training.Training.starved(
                        [
                            experiments.Trial(
                                identifier="s",
                                model="dummy",
                                status=experiments.Termination.SKIPPED,
                                metric="roc_auc",
                                score=float("nan"),
                            )
                        ]
                    ),
                ],
            }
        )


class TestSplits:
    """Splits purged of the cohorts they share."""

    def test_purge(self, golden, prepared):
        board = prepared[1]
        split = board.get(profiling.Partition).split
        total = len(split.manifest.training) + len(split.manifest.test)
        out = {}
        for size in (1, 3, 40):
            labels = numpy.array([f"c{row // size}" for row in range(total)])
            out[size] = golden.attempt(
                lambda labels=labels: Views.manifest(
                    rows.Cohorts.purge(split, labels)
                )
            )
        out["strip"] = Views.manifest(rows.Cohorts.strip(split, ["stripped"]))
        golden.check(out)


class TestOrchestrator:
    """The orchestrator's module helpers."""

    def test_helpers(self, golden, prepared):
        project, board = prepared
        listed = orchestrator.Orchestrator.lock().splitlines()
        spec = board.services.spec
        made = board.get(planning.Blueprint).plan
        bound = orchestrator.Orchestrator.bind(spec, made)
        golden.check(
            {
                "lock": {
                    "sorted": listed == sorted(listed, key=str.lower)
                    or listed == sorted(listed),
                    "pinned": all("==" in line for line in listed),
                    "scmle": any(line.startswith("scmle==") for line in listed),
                },
                "bind": {
                    "unchanged": orchestrator.Orchestrator.bind(spec, None)
                    is spec,
                    "models": bound.models,
                    "same": bound.digest() == spec.digest(),
                },
                "recall": orchestrator.Orchestrator.recall(None, None),
                "confine": [
                    type(stage).__name__
                    for stage in orchestrator.Orchestrator.confine(
                        project.orchestrator.stages
                    )
                ],
            }
        )
