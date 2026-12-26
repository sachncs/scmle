"""C15 harness: one promotion rule, wired differently per arm."""

import numpy
import pytest

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import competitor
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import rivals
from benchmarks.evidence.lifecycle import settings

NATIVE = (arms.Full, arms.Plain, arms.Single, arms.Promotion)
# Evidence just on either side of a bar: one percent past it.
NEAR = 0.99


class TestShared:
    """Every arm decides on the same evidence; only the bar differs."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    @pytest.fixture
    def shared(self, config) -> engine.Engine:
        """The engine of a small simulated null project."""
        project = projects.Project(
            "rule", projects.SIMULATED, "gaussian", "binary", 5, rows=300
        )
        return engine.Engine(project, config)

    def rig(self, shared, p: float, e: float, flag: bool = False) -> None:
        """Fixes the evidence and gates the arms will read."""
        shared.evidence = lambda *args: {
            "p": p,
            "e": e,
            "gap": 0.0,
            "seconds": 0,
        }
        shared.screen = lambda features: {
            "flag": flag,
            "p": 1e-9 if flag else 1.0,
        }
        shared.drift = lambda index: None

    def decide(self, kind, config, shared, root) -> analyst.Result:
        """Round 0 of one arm on the rigged engine."""
        arm = kind(config)
        arm.start(shared.project, shared, root)
        initial = analyst.Analyst(config).initial(
            shared.project, shared.columns()
        )
        return arm.run(0, initial)

    def test_scmle_arms_read_one_cached_evidence(
        self, config, shared, tmp_path
    ):
        """The four scmle arms read the same evidence object."""
        seen = []
        original = shared.evidence

        def spy(*args):
            found = original(*args)
            seen.append(found)
            return found

        shared.evidence = spy
        for kind in NATIVE:
            self.decide(kind, config, shared, tmp_path / kind.name)
        assert len(seen) == len(NATIVE)
        assert all(found is seen[0] for found in seen)

    def test_bars(self, config, shared, tmp_path):
        """p <= alpha, e >= 1/alpha, and e >= rounds/alpha with a budget."""
        level, rounds = config.level, config.rounds
        cases = {
            arms.Plain: ((level * NEAR, 1.0), (level / NEAR, 1.0)),
            arms.Single: ((1.0, 1 / level / NEAR), (1.0, NEAR / level)),
            arms.Promotion: (
                (1.0, rounds / level / NEAR),
                (1.0, NEAR * rounds / level),
            ),
            arms.Full: (
                (1.0, rounds / level / NEAR),
                (1.0, NEAR * rounds / level),
            ),
        }
        for kind, (passing, failing) in cases.items():
            self.rig(shared, *passing)
            assert self.decide(
                kind, config, shared, tmp_path / f"{kind.name}-a"
            ).promoted
            self.rig(shared, *failing)
            assert not self.decide(
                kind, config, shared, tmp_path / f"{kind.name}-b"
            ).promoted

    def test_leak_declines_promotion_everywhere(self, config, shared, tmp_path):
        """A leakage flag declines the round's promotion in every scmle arm."""
        self.rig(shared, 0.0, 1e12, flag=True)
        for kind in NATIVE:
            result = self.decide(kind, config, shared, tmp_path / kind.name)
            assert not result.promoted
            assert result.reason == arms.LEAKAGE

    def test_competitor_rule_is_the_plain_rule(self, config, shared):
        """The holdout rule on a tool's predictions is the plain arm's test."""
        initial = analyst.Analyst(config).initial(
            shared.project, shared.columns()
        )
        fitted = shared.fit(initial.features, initial.family, initial.seed)
        reply = {
            "classes": list(range(shared.classes)),
            "predictions": fitted.decide.tolist(),
            "board": {},
            "importance": {},
        }
        arm = rivals.Gluon(config)
        arm.start(shared.project, shared, None)
        judged = arm.judge(initial, reply)
        truth = shared.codes[shared.carve["decide"]]
        gaps = shared.difference(
            initial.metric, truth, fitted.decide, engine.OUTSIDE
        )
        expected = shared.tests.flip(gaps, config.permutations, initial.seed)
        assert judged.decisions[0]["p"] == expected
        assert judged.promoted == (expected <= config.level)

    def test_competitor_dummy_is_fitted_on_its_training_rows(self, shared):
        """c15.md: the dummy is fitted on the rows the tool was fitted on.

        A comparator fits on every row outside the holdout, so its dummy
        is the prior of those rows, not of the stand-in's fitting rows.
        """
        rows = shared.explored()
        prior = numpy.bincount(
            shared.codes[rows].astype(int), minlength=shared.classes
        ) / len(rows)
        truth = shared.codes[shared.carve["decide"]]
        found = shared.baseline("logloss", truth, engine.OUTSIDE)
        expected = -numpy.log(prior[truth.astype(int)])
        assert numpy.allclose(found, expected)

    def test_full_arm_freezes_before_its_evidence_opens(
        self, config, shared, tmp_path
    ):
        """The claim is enrolled and frozen before the e-value on C exists."""
        order = []
        self.rig(shared, 1.0, 1.0)
        rigged = shared.evidence

        def opened(*args):
            order.append("evidence")
            return rigged(*args)

        shared.evidence = opened
        arm = arms.Full(config)
        arm.start(shared.project, shared, tmp_path / "full")
        frozen = arm.account.freeze

        def freezing(ledger, digest):
            order.append("freeze")
            return frozen(ledger, digest)

        arm.account.freeze = freezing
        initial = analyst.Analyst(config).initial(
            shared.project, shared.columns()
        )
        arm.run(0, initial)
        assert order == ["freeze", "evidence"]

    def test_ledgerless_arms_rerun_evasions_with_a_new_seed(self, config):
        """An arm without a ledger runs an evasion in a new dir and seed."""
        config_move = analyst.Config(
            ("x0",),
            "boosting",
            "logloss",
            1,
            move="truncate",
            truncate=True,
            spare=9,
        )
        adapted = arms.Plain(config).adapt(config_move)
        assert (adapted.seed, adapted.run, adapted.truncate) == (9, 1, False)
        assert arms.Full(config).adapt(config_move) == config_move


class TestCommand:
    """The competitor runs in an isolated, pinned environment."""

    def test_autogluon_line(self, tmp_path):
        """AutoGluon: isolated, no project, Python 3.13, the pinned version."""
        line = competitor.Command().build(
            "autogluon",
            tmp_path,
            tmp_path / "out.json",
            60,
            7,
            "binary",
            None,
            1,
        )
        assert line[:4] == ["uv", "run", "--isolated", "--no-project"]
        assert line[line.index("--python") + 1] == "3.13"
        assert line[line.index("--with") + 1] == "autogluon.tabular==1.6.4"
        start = line.index("-m")
        assert line[start - 1 : start + 2] == [
            "python",
            "-m",
            competitor.MODULE,
        ]
        assert line[line.index("--preset") + 1] == "medium_quality"
        assert line[line.index("--budget") + 1] == "60"
        assert "--family" not in line

    def test_flaml_line(self, tmp_path):
        """FLAML: the pinned version, a chosen family, no interpreter pin."""
        line = competitor.Command().build(
            "flaml",
            tmp_path,
            tmp_path / "out.json",
            60,
            7,
            "regression",
            "linear",
            1,
        )
        assert line[line.index("--with") + 1] == "flaml[automl]==2.8.0"
        assert "--python" not in line
        assert line[line.index("--family") + 1] == "linear"
        assert line[line.index("--cpus") + 1] == "1"

    def test_unknown_tool_is_refused(self, tmp_path):
        """Only the two registered tools can be built."""
        with pytest.raises(ValueError, match="tool"):
            competitor.Command().build(
                "sklearn", tmp_path, tmp_path, 60, 1, "binary", None, 1
            )

    def test_worker_parses_the_line(self, tmp_path):
        """The worker accepts every argument the command passes."""
        line = competitor.Command().build(
            "flaml", tmp_path, tmp_path / "o.json", 60, 7, "binary", "forest", 1
        )
        options = (
            competitor.Worker()
            .parser()
            .parse_args(line[line.index("--tool") :])
        )
        assert (options.tool, options.family, options.cpus) == (
            "flaml",
            "forest",
            1,
        )
        assert numpy.isclose(options.budget, 60)
