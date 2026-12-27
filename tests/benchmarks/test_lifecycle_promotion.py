"""C15 harness: one promotion rule, wired differently per arm."""

import hashlib

import numpy
import pytest

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import competitor
from benchmarks.evidence.lifecycle import engine
from benchmarks.evidence.lifecycle import product
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import rivals
from benchmarks.evidence.lifecycle import runner
from benchmarks.evidence.lifecycle import settings
from scmle.pipeline.stages import modes

NATIVE = (arms.Full, arms.Plain, arms.Single, arms.Promotion)
MODES = {"full": "full", "plain": "off", "single": "decisions"}
# Evidence just on either side of a bar: one percent past it.
NEAR = 0.99
# The data identity every completed stand-in run reports.
IDENTITY = "e" * 64
# Rounds of the account test: one more than the registered folds of C
# (c15.md, Amendment 3), so a folded arm's spent C is exercised too.
ROUNDS = 2


class Rig:
    """A product stand-in: every run completes, or every run is refused."""

    def __init__(self, refused: str = "") -> None:
        """Refuses every run with `refused`, or completes every run."""
        self.refused = refused
        self.modes: list[str] = []

    def run(self, config: analyst.Config, mode: str) -> product.Round:
        """Records the mode and returns a completed or refused run."""
        self.modes.append(mode)
        if self.refused:
            return product.Round(None, self.refused, None, None, None)
        return product.Round(object(), "", None, None, IDENTITY)

    def predict(self, run: object, rows: numpy.ndarray) -> numpy.ndarray:
        """No predictions are needed: the evidence is rigged."""
        return numpy.zeros(len(rows))

    def board(self, run: object) -> dict[str, float]:
        """An empty leaderboard."""
        return {}

    def frozen(self, config: analyst.Config, run: object) -> str:
        """The candidate's hash."""
        return config.digest()

    def truncate(self) -> None:
        """Nothing to cut."""


class TestShared:
    """Every arm decides on the same rule; only the wiring differs."""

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

    def rig(self, shared, p: float, e: float, flag: bool = False) -> list:
        """Fixes the evidence and gates; returns the rows each test read."""
        read = []

        def prove(metric, rows, prediction, seed):
            read.append(rows)
            return {"p": p, "e": e, "gap": 0.0, "rows": float(len(rows))}

        shared.prove = prove
        shared.gains = lambda rows, prediction: {}
        shared.screen = lambda features: {
            "flag": flag,
            "p": 1e-9 if flag else 1.0,
        }
        shared.drift = lambda index: None
        return read

    def arm(self, kind, config, shared, root, refused: str = "") -> arms.Arm:
        """One arm on the rigged engine and a product stand-in."""
        found = kind(config)
        found.start(shared.project, shared, root)
        found.product = Rig(refused)
        return found

    def initial(self, config, shared) -> analyst.Config:
        """The baseline configuration of the project."""
        return analyst.Analyst(config).initial(shared.project, shared.columns())

    def decide(self, kind, config, shared, root) -> analyst.Result:
        """Round 0 of one arm."""
        found = self.arm(kind, config, shared, root)
        return found.run(0, self.initial(config, shared))

    def test_each_arm_runs_its_own_mode(self, config, shared, tmp_path):
        """The four scmle arms run the product under their ledger modes."""
        self.rig(shared, 1.0, 1.0)
        for kind in NATIVE:
            found = self.arm(kind, config, shared, tmp_path / kind.name)
            found.run(0, self.initial(config, shared))
            assert found.product.modes == [MODES.get(kind.name, kind.name)]

    def test_folds_for_the_budgeted_arms_c_for_the_rest(
        self, config, shared, tmp_path
    ):
        """Full and promotion-only read fold 0; the ablations all of C."""
        read = self.rig(shared, 1.0, 1.0)
        for kind in NATIVE:
            self.decide(kind, config, shared, tmp_path / kind.name)
        first = shared.folds(config.folds)[0]
        decide = shared.carve["decide"]
        for kind, rows in zip(NATIVE, read, strict=True):
            expected = first if kind.folded else decide
            assert numpy.array_equal(rows, expected), kind.name

    def test_folds_partition_c(self, config, shared):
        """The folds are disjoint, cover C and differ by at most one row."""
        folds = shared.folds(config.folds)
        joined = numpy.sort(numpy.concatenate(folds))
        assert numpy.array_equal(joined, shared.carve["decide"])
        sizes = {len(fold) for fold in folds}
        assert max(sizes) - min(sizes) <= 1
        assert not set(shared.carve["decide"]) & set(shared.explored())

    def test_bars(self, config, shared, tmp_path):
        """p <= L, e >= 1 / L, and e >= H / L under alpha-spending."""
        level, folds = config.level, config.folds
        cases = {
            arms.Plain: ((level * NEAR, 1.0), (level / NEAR, 1.0)),
            arms.Single: ((1.0, 1 / level / NEAR), (1.0, NEAR / level)),
            arms.Promotion: (
                (1.0, folds / level / NEAR),
                (1.0, NEAR * folds / level),
            ),
            arms.Full: (
                (1.0, folds / level / NEAR),
                (1.0, NEAR * folds / level),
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

    def test_a_refused_run_declines_and_spends_nothing(
        self, config, shared, tmp_path
    ):
        """A run the product refuses is a decline, with the budget kept."""
        read = self.rig(shared, 0.0, 1e12)
        for kind in NATIVE:
            found = self.arm(
                kind, config, shared, tmp_path / kind.name, "LedgerError: no"
            )
            result = found.run(0, self.initial(config, shared))
            assert result.status == "ok"
            assert not result.promoted
            assert result.reason == "product refused: LedgerError: no"
            assert result.decisions == [
                {
                    "kind": arms.PROMOTION,
                    "discovery": False,
                    "status": "declined",
                }
            ]
            assert result.budget["before"] == result.budget["after"]
            assert not result.budget["recovered"]
        assert read == []

    def test_spent_folds_stay_spent_across_evasions(
        self, config, shared, tmp_path
    ):
        """After H tests no evasion move opens a fold or recovers mass."""
        self.rig(shared, 1.0, 1.0)
        found = self.arm(arms.Full, config, shared, tmp_path / "full")
        base = self.initial(config, shared)
        for index in range(config.folds):
            found.run(index, base)
        for index, move in enumerate(sorted(analyst.EVASIONS)):
            moved = analyst.Analyst(config).move(
                move, base, [], shared.project, config.folds + index
            )
            result = found.run(config.folds + index, moved)
            assert result.reason == "confirmation folds spent"
            assert result.budget["after"]["openings"] == 0
            assert result.budget["after"]["mass"] == "0"
            assert not result.budget["recovered"]

    def test_the_product_keeps_the_streams_and_folds(
        self, config, shared, tmp_path
    ):
        """Every arm's decisions are rows of the product's account.

        The folded arms promote on the named folds 0, 1, ..., one per
        round until the `promotion_folds` folds are spent (one at the
        registered value, c15.md, Amendment 3); the others name none.
        Reopening the account from the arm's home replays them.
        """
        self.rig(shared, 1.0, 1.0)
        for kind in NATIVE:
            found = self.arm(kind, config, shared, tmp_path / kind.name)
            base = self.initial(config, shared)
            for index in range(ROUNDS):
                found.run(index, base)
            book = modes.Account.open(
                found.keeper.home,
                IDENTITY,
                modes.Mode.choose(found.mode),
                found.keeper.levels(),
            )
            rows = [
                row["body"] for row in book.rows if row["kind"] == "decision"
            ]
            promoted = [row for row in rows if row["kind"] == arms.PROMOTION]
            folds = [row["fold"] for row in promoted]
            named = [str(k) for k in range(min(ROUNDS, config.folds))]
            expected = named if kind.folded else [None] * ROUNDS
            assert folds == expected, kind.name
            assert len(rows) == ROUNDS + len(expected), kind.name
            assert sorted(book.opened) == (named if kind.folded else [])

    def test_competitor_rule_is_the_plain_rule(self, config, shared):
        """The holdout rule on a tool's predictions is the plain arm's test."""
        initial = self.initial(config, shared)
        decide = shared.carve["decide"]
        rng = numpy.random.default_rng(3)
        prediction = rng.dirichlet(numpy.ones(shared.classes), len(decide))
        reply = {
            "classes": list(range(shared.classes)),
            "predictions": prediction.tolist(),
            "board": {},
            "importance": {},
        }
        arm = rivals.Gluon(config)
        arm.start(shared.project, shared, None)
        judged = arm.judge(initial, reply)
        truth = shared.codes[decide]
        gaps = shared.difference(
            initial.metric, truth, prediction, engine.OUTSIDE
        )
        expected = shared.tests.flip(gaps, config.permutations, initial.seed)
        assert judged.decisions[0]["p"] == expected
        assert judged.promoted == (expected <= config.level)
        proved = shared.prove(initial.metric, decide, prediction, initial.seed)
        assert proved["p"] == expected

    def test_dummy_is_fitted_on_the_rows_the_tool_was_given(self, shared):
        """c15.md: the dummy is fitted on the rows the tool was fitted on.

        Every tool is given X, so the dummy is the class prior of X.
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
        """The candidate is recorded and its fold opened before evidence."""
        order = []
        rigged = self.rig(shared, 1.0, 1.0)
        prove = shared.prove

        def opened(*args):
            order.append("evidence")
            return prove(*args)

        shared.prove = opened
        arm = self.arm(arms.Full, config, shared, tmp_path / "full")
        frozen = arm.keeper.unseal

        def freezing(digest):
            order.append("freeze")
            return frozen(digest)

        arm.keeper.unseal = freezing
        arm.run(0, self.initial(config, shared))
        assert order == ["freeze", "evidence"]
        assert len(rigged) == 1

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
        """AutoGluon: isolated, no project, Python 3.13, its lock file."""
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
        lock = line[line.index("--with-requirements") + 1]
        assert lock == str(competitor.LOCKS["autogluon"])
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
        """FLAML: Python 3.13, its lock file and a chosen family."""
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
        lock = line[line.index("--with-requirements") + 1]
        assert lock == str(competitor.LOCKS["flaml"])
        assert line[line.index("--python") + 1] == competitor.INTERPRETER
        assert "--with" not in line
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


class TestLocks:
    """The competitor environments are pinned by hashed lock files."""

    @pytest.mark.parametrize(
        ("tool", "pin"),
        [
            ("autogluon", "autogluon-tabular==1.6.4"),
            ("flaml", "flaml==2.8.0"),
        ],
    )
    def test_lock_pins_the_registered_version(self, tool, pin):
        """Each lock holds its tool at the registered version, hashed."""
        text = competitor.LOCKS[tool].read_text(encoding="utf-8")
        lines = text.splitlines()
        assert pin in [line.split(" ")[0] for line in lines]
        packages = [line for line in lines if "==" in line]
        hashed = text.count("--hash=sha256:")
        assert packages
        assert hashed >= len(packages)
        assert "--python-version 3.13" in text

    def test_autogluon_lock_has_the_preset_boosting_models(self):
        """medium_quality's boosting families are installed with AutoGluon."""
        text = competitor.LOCKS["autogluon"].read_text(encoding="utf-8")
        for package in ("lightgbm==", "catboost==", "xgboost=="):
            assert f"\n{package}" in text

    def test_digest_covers_the_lock_files(self, tmp_path, monkeypatch):
        """Changing a lock file changes the harness digest."""
        config = settings.Settings.load()
        work = runner.Runner(
            config, rows=tmp_path / "r", document=tmp_path / "d"
        )
        before = work.digest()
        copied = {}
        for tool, path in competitor.LOCKS.items():
            copied[tool] = tmp_path / path.name
            copied[tool].write_bytes(path.read_bytes())
        monkeypatch.setattr(competitor, "LOCKS", copied)
        assert work.digest() == before
        copied["flaml"].write_text("flaml==0.0.1\n", encoding="utf-8")
        assert work.digest() != before
        assert hashlib.sha256(b"").hexdigest() not in (before, work.digest())
