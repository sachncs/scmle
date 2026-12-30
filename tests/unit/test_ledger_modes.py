"""The ledger modes build the right `online_fdr` streams and ledger.

Each mode of `scmle.pipeline.stages.modes` is checked for the rule of each
decision stream, how the stream spends its level across decisions, the
exploration rule it hands to the claim ledger and whether that ledger is
anchored; the setting is followed from `Project` through `Config` to the
`governed.Explored.scout` call of `Exploration.explore`.
"""

from fractions import Fraction
import pathlib
import types
from typing import Any

import pandas
import pytest

from scmle.api import project
from scmle.assurance.ledger import governed
from scmle.assurance.ledger import online_fdr
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.pipeline.stages import modes
from scmle.pipeline.stages import profiling

ALPHA = Fraction(1, 20)
FOLDER = pathlib.Path("/ledgers")
# An e-value just above the per-decision bar 1 / alpha = 20.
STRONG = 21.0
DISCOVERY = "discovery"
PROMOTION = "promotion"
LEAKAGE = "leakage"
# Rejections taken before a level is read again: enough that any rule that
# spent or earned per decision would have moved.
REPEATS = 100


class TestOff:
    """`off`: unadjusted p-value tests, in the streams and the exploration."""

    def test_every_stream_is_unadjusted(self) -> None:
        """Both streams test the p-value at alpha, with no e-value."""
        book = modes.Off().book(modes.Budget(discovery=ALPHA, promotion=ALPHA))
        assert all(
            isinstance(r, online_fdr.Unadjusted) for r in book.rules.values()
        )
        verdict = book.decide(PROMOTION, online_fdr.Evidence(p=0.04))
        assert verdict.stream == PROMOTION
        assert verdict.status == "rejected"
        assert verdict.step.e_value is None
        assert verdict.step.level == ALPHA

    def test_nothing_is_spent(self) -> None:
        """Many rejections leave every later level at alpha."""
        book = modes.Off().book(modes.Budget(discovery=ALPHA, promotion=ALPHA))
        for index in range(REPEATS):
            book.decide(LEAKAGE, online_fdr.Evidence(p=index / 1e9))
        step = book.decide(LEAKAGE, online_fdr.Evidence(p=0.06)).step
        assert step.level == ALPHA
        assert not step.rejected
        assert book.remaining() == {DISCOVERY: ALPHA, PROMOTION: ALPHA}

    def test_an_e_value_alone_is_refused(self) -> None:
        """Without e-values the gate needs a p-value."""
        book = modes.Off().book(modes.Budget(discovery=ALPHA, promotion=ALPHA))
        with pytest.raises(errors.InputError, match="needs a p-value"):
            book.decide(PROMOTION, online_fdr.Evidence(e=STRONG))

    def test_the_exploration_is_unadjusted_and_not_anchored(self) -> None:
        """Every requested rule becomes the unadjusted test; no anchor."""
        mode = modes.Off()
        for requested in online_fdr.RULE_NAMES:
            assert mode.rule(requested) == online_fdr.UNADJUSTED
        assert mode.registry(FOLDER) is None


class TestDecisions:
    """`decisions`: an e-value per decision, nothing shared."""

    def test_every_stream_is_a_per_decision_e_value_test(self) -> None:
        """Each stream tests every decision alone, whatever the horizon."""
        book = modes.Decisions().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=5, promotions=5
            )
        )
        for rule in book.rules.values():
            assert isinstance(rule, online_fdr.Separate)

    def test_each_decision_gets_the_whole_level(self) -> None:
        """No decision spends another's level: each is tested at alpha."""
        book = modes.Decisions().book(
            modes.Budget(discovery=ALPHA, promotion=ALPHA)
        )
        verdicts = [
            book.decide(PROMOTION, online_fdr.Evidence(e=STRONG))
            for index in range(REPEATS)
        ]
        assert all(v.status == "rejected" for v in verdicts)
        assert {v.step.level for v in verdicts} == {ALPHA}
        assert book.remaining() == {DISCOVERY: ALPHA, PROMOTION: ALPHA}

    def test_the_bar_is_one_over_alpha(self) -> None:
        """An e-value below 1 / alpha is retained."""
        book = modes.Decisions().book(
            modes.Budget(discovery=ALPHA, promotion=ALPHA)
        )
        verdict = book.decide(LEAKAGE, online_fdr.Evidence(e=19.0))
        assert verdict.stream == DISCOVERY
        assert verdict.status == "retained"

    def test_the_exploration_tests_each_e_value_alone(self) -> None:
        """Every requested rule becomes the per-decision e-value test."""
        mode = modes.Decisions()
        for requested in online_fdr.RULE_NAMES:
            assert mode.rule(requested) == online_fdr.SEPARATE
        assert mode.registry(FOLDER) is None


class TestPromotion:
    """`promotion`: a spending budget over promotions, gates elsewhere."""

    def test_the_streams(self) -> None:
        """Promotion is spending over the declared promotions; the rest
        is unadjusted."""
        book = modes.Promotion().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=None, promotions=4
            )
        )
        assert isinstance(book.rules[DISCOVERY], online_fdr.Unadjusted)
        promotion = book.rules[PROMOTION]
        assert isinstance(promotion, online_fdr.Spending)
        assert promotion.discount.horizon == 4

    def test_the_promotion_budget_is_shared_and_runs_out(self) -> None:
        """Each promotion gets alpha / H; the fifth of four is refused."""
        book = modes.Promotion().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=None, promotions=4
            )
        )
        verdicts = [
            book.decide(PROMOTION, online_fdr.Evidence(e=1e6))
            for index in range(5)
        ]
        assert [v.step.level for v in verdicts[:4]] == [ALPHA / 4] * 4
        assert verdicts[-1].status == "exhausted"
        assert book.remaining()[PROMOTION] == 0

    def test_other_decisions_do_not_touch_the_promotion_budget(self) -> None:
        """Discoveries are gated at alpha and spend no promotion level."""
        book = modes.Promotion().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=None, promotions=4
            )
        )
        for index in range(REPEATS):
            book.decide(LEAKAGE, online_fdr.Evidence(p=index / 1e9))
        assert book.remaining()[PROMOTION] == ALPHA

    def test_the_exploration_is_unadjusted_and_not_anchored(self) -> None:
        """No e-values outside promotion; the ledger is not anchored."""
        mode = modes.Promotion()
        assert mode.rule(online_fdr.ELOND) == online_fdr.UNADJUSTED
        assert mode.registry(FOLDER) is None


class TestFull:
    """`full`: the shared lifecycle budget."""

    def test_the_streams_are_the_allocation(self) -> None:
        """e-LOND over discoveries, alpha-spending over promotions."""
        book = modes.Full().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=10, promotions=3
            )
        )
        assert isinstance(book, online_fdr.Allocation)
        assert isinstance(book.rules[DISCOVERY], online_fdr.Lond)
        assert isinstance(book.rules[PROMOTION], online_fdr.Spending)
        assert book.rules[DISCOVERY].discount.horizon == 10
        assert book.rules[PROMOTION].discount.horizon == 3

    def test_a_discovery_does_not_loosen_promotion(self) -> None:
        """A rejected leakage test raises no promotion level."""
        book = modes.Full().book(
            modes.Budget(
                discovery=ALPHA, promotion=ALPHA, decisions=10, promotions=3
            )
        )
        book.decide(LEAKAGE, online_fdr.Evidence(e=1e6))
        verdict = book.decide(PROMOTION, online_fdr.Evidence(e=1e6))
        assert verdict.step.level == ALPHA / 3

    def test_the_exploration_is_anchored(self) -> None:
        """The e-value rule stays and the head is anchored in the home."""
        mode = modes.Full()
        assert mode.rule(online_fdr.ELOND) == online_fdr.ELOND
        assert mode.registry(FOLDER) == FOLDER


class TestSetting:
    """The setting: its names, its default and the configuration hash."""

    def test_choose_builds_each_mode(self) -> None:
        """Every setting value names its mode."""
        for name in ("off", "decisions", "promotion", "full"):
            assert modes.Mode.choose(name).name == name

    def test_an_unknown_mode_is_refused(self) -> None:
        """A name outside the four is a configuration error."""
        with pytest.raises(errors.ConfigError, match="ledger mode"):
            modes.Mode.choose("partial")

    def test_the_default_is_full(self) -> None:
        """A configuration that names no mode keeps the full ledger."""
        config = tasks.Config(data={"uri": "x.csv", "target": "y"})
        assert config.mode == modes.DEFAULT == "full"

    def test_the_default_keeps_the_version_one_hash(self) -> None:
        """`full` is left out of the hashed layout; another mode is not."""
        config = tasks.Config(data={"uri": "x.csv", "target": "y"})
        off = config.model_copy(update={"mode": "off"})
        assert off.digest() != config.digest()

    def test_the_project_passes_it_to_the_configuration(self) -> None:
        """`Project(mode=...)` sets `Config.mode`."""
        frame = pandas.DataFrame({"a": [0.0, 1.0], "y": [0, 1]})
        definition = project.Definition(frame, "y", mode="promotion")
        assert project.configure(definition, frame).mode == "promotion"


class TestExploration:
    """`Exploration.explore` hands the mode's rule and anchor to `scout`."""

    def scouted(self, mode: str, rules: Any = None) -> dict[str, Any]:
        """Runs `explore` with `governed.Explored.scout` replaced by a recorder.

        Args:
            mode: The run's ledger mode.
            rules: The charter's pre-registered rules, or None.

        Returns:
            The keyword arguments `governed.Explored.scout` was called with.
        """
        seen: dict[str, Any] = {}

        def scout(**arguments: Any) -> None:
            """Records the arguments."""
            seen.update(arguments)

        view = types.SimpleNamespace(
            features=pandas.DataFrame({"a": [0.0, 1.0]}),
            target=pandas.Series([0.0, 1.0]),
        )
        outcome = types.SimpleNamespace(
            view=view,
            manifest=types.SimpleNamespace(
                digests=types.SimpleNamespace(data="data")
            ),
        )
        services = types.SimpleNamespace(
            store=types.SimpleNamespace(directory=pathlib.Path("/runs/first")),
            spec=types.SimpleNamespace(
                data=types.SimpleNamespace(group=None, time=None, target="y"),
                ledger="e-lond",
                failure="unconfirmed",
                mode=mode,
                home=str(FOLDER),
            ),
        )
        board = types.SimpleNamespace(
            services=services,
            get=lambda part: types.SimpleNamespace(outcome=outcome),
        )
        charter = types.SimpleNamespace(rules=rules)
        found = types.SimpleNamespace(quarantined=(), checks=())
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(governed.Explored, "scout", scout)
            profiling.Profiling().explore(
                board, tasks.Task.REGRESSION, charter, ((), found, None)
            )
        return seen

    @pytest.mark.parametrize(
        ("mode", "rule", "registry"),
        [
            ("off", online_fdr.UNADJUSTED, None),
            ("decisions", online_fdr.SEPARATE, None),
            ("promotion", online_fdr.UNADJUSTED, None),
            ("full", online_fdr.ELOND, FOLDER),
        ],
    )
    def test_each_mode_reaches_scout(
        self, mode: str, rule: str, registry: pathlib.Path | None
    ) -> None:
        """The rule and the anchor folder follow the mode."""
        seen = self.scouted(mode)
        assert seen["rule"] == rule
        assert seen["registry"] == registry

    def test_a_charter_rule_contradicting_the_mode_is_refused(self) -> None:
        """A charter that fixes e-LOND cannot run without e-values."""
        rules = types.SimpleNamespace(ledger="e-lond", failure="unconfirmed")
        with pytest.raises(errors.ConfigError, match="charter fixes"):
            self.scouted("off", rules)
