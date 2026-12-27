"""Rule names, evidence, state and the base class of every online rule."""

import abc
import dataclasses
from fractions import Fraction
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

P_FLOOR = 1e-300
DEFAULT_KAPPA = 0.5
DEFAULT_LAMBDA = Fraction(1, 2)
ELOND = "e-lond"
LORD_PLUS_PLUS = "lord++"
SAFFRON = "saffron"
EBH = "e-bh"
SPENDING = "alpha-spending"
RULE_NAMES = (ELOND, LORD_PLUS_PLUS, SAFFRON, EBH, SPENDING)
EVALUE_RULES = (ELOND, EBH, SPENDING)
# The rules that control no error rate across decisions, each decision on its
# own (the ledger modes `off` and `decisions`, `scmle.pipeline.stages.modes`).
# They are kept out of `RULE_NAMES`, the online FDR rules a charter may fix.
UNADJUSTED = "unadjusted"
SEPARATE = "e-value"
DECISION_RULES = (UNADJUSTED, SEPARATE)
# Relative tolerance between a stored e-value and the calibrated p-value it
# must equal. The writer computes it with the same calibrator and JSON keeps
# a float's exact value (shortest repr round-trips), so the two agree to the
# last bit unless the platforms' `pow` differ, by at most a few units in the
# last place (about 2e-16 each). 1e-12 is some 4,500 of those units, wide
# enough for any correctly rounded `pow`, and far below any change to an
# e-value that could move a decision.
TOLERANCE = 1e-12


class InvariantError(RuntimeError):
    """Raised if a rule's own bookkeeping would break (a bug, never data)."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Guarantee:
    """What a rule promises and under which assumptions.

    Attributes:
        statement: The guarantee in one sentence.
        assumptions: Conditions the guarantee needs.
        citation: Where the statement was verified.
        verified: Whether the statement was read in the primary source.
        dependence: `arbitrary` or `independent`.
    """

    statement: str
    assumptions: tuple[str, ...]
    citation: str
    verified: bool
    dependence: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Discount:
    """Discount sequence `gamma_j`, nonincreasing, positive up to the horizon.

    Derivation of ``gamma`` from the declared decision horizon. Every rule
    here needs ``sum_j gamma_j <= 1``. If a project declares that it will
    take at most ``H`` decisions of a stream, then for any such sequence
    ``min_{j <= H} gamma_j <= (1 / H) sum_{j <= H} gamma_j <= 1 / H``, so no
    sequence gives every one of those ``H`` decisions a larger share than
    ``1 / H``, and ``gamma_j = 1 / H`` attains it: it is the maximin choice
    over the declared horizon, and it gives the ``H``-th decision ``H + 1``
    times the open-ended ``gamma_H = 1 / (H (H + 1))``. The cost is that
    decision ``H + 1`` and later get ``gamma = 0``: the budget is exhausted
    and those decisions are refused (see `Step.exhausted`), never silently
    retained.
    The horizon is a configurable variable; it is stored with the rule
    settings (`Settings.encode`), which the ledger writes in its `open`
    row, so every later entry is read against the horizon that was declared.

    Attributes:
        horizon: With None, ``gamma_j = 1 / (j (j + 1))`` (sums to one, never
            runs out, but decays like ``j ** -2``). With an integer ``H``,
            ``gamma_j = 1 / H`` for ``j <= H`` and zero afterwards, the
            maximin choice derived above when the number of decisions is
            declared in advance.
    """

    horizon: int | None = None

    def __post_init__(self) -> None:
        """Validates the horizon.

        A horizon that is not an integer of at least 1 is refused with a
        `ValueError` by `qualification.Field.count`.
        """
        if self.horizon is not None:
            qualification.Field(name="horizon").count(self.horizon, minimum=1)

    def weight(self, index: int) -> Fraction:
        """Computes `gamma_index` for ``index >= 1``.

        Args:
            index: Position in the sequence, at least 1.

        Returns:
            The weight ``gamma_index``: ``1 / (index (index + 1))`` without a
            horizon, otherwise ``1 / H`` up to the horizon ``H`` and zero
            after it.

        Raises:
            ValueError: If `index` is below 1.
        """
        if index < 1:
            raise errors.InputError("index must be at least 1")
        if self.horizon is None:
            return Fraction(1, index * (index + 1))
        return (
            Fraction(1, self.horizon) if index <= self.horizon else Fraction(0)
        )

    def cumulative(self, count: int) -> Fraction:
        """Computes ``sum_{j <= count} gamma_j`` in closed form.

        Args:
            count: Number of terms; a negative or non-integer count is
                refused with a `ValueError` by `qualification.Field.count`.

        Returns:
            The partial sum of the first `count` weights.
        """
        qualification.Field(name="count").count(count)
        if self.horizon is None:
            return Fraction(count, count + 1)
        return Fraction(min(count, self.horizon), self.horizon)

    def describe(self) -> dict[str, Any]:
        """Builds the metadata that records how ``gamma`` was derived.

        Returns:
            A JSON-ready mapping with the declared ``horizon`` (None for the
            open-ended sequence), the first weight ``gamma_1`` as a ``"p/q"``
            string and the name of the derivation.
        """
        return {
            "horizon": self.horizon,
            "gamma_1": str(self.weight(1)),
            "derivation": (
                "open-ended 1/(j(j+1))"
                if self.horizon is None
                else "maximin 1/H over the declared horizon"
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Evidence:
    """What one test yields: a p-value, an e-value, or both.

    Attributes:
        p: A super-uniform p-value in [0, 1], or None.
        e: An e-value (nonnegative, ``E[e] <= 1`` under the null), or None.
    """

    p: float | None = None
    e: float | None = None

    def __post_init__(self) -> None:
        """Validates the values.

        Raises:
            ValueError: If neither a p-value nor an e-value is given, or the
                e-value is negative. A p-value outside [0, 1] or a
                non-finite e-value is refused with a `ValueError` by the
                `qualification` checks.
        """
        if self.p is None and self.e is None:
            raise errors.InputError("evidence needs a p-value or an e-value")
        if self.p is not None:
            qualification.Field(name="p").probability(self.p)
        if self.e is not None:
            value = qualification.Field(name="e").finite(self.e)
            if value < 0.0:
                raise errors.InputError("e must be non-negative")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class State:
    """Everything a rule remembers.

    Attributes:
        tests: Hypotheses tested so far.
        rejections: 1-based times of the rejections.
        candidates: 1-based times of the SAFFRON candidates (rejections are
            candidates too); empty for the other rules.
        spent: Level spent so far, as the rule defines it.
        evidence: The exact e-values seen so far, in order; only online
            e-BH keeps them (its rejection set at time ``t`` is a function of
            every e-value up to ``t``), the other rules leave it empty.
    """

    tests: int = 0
    rejections: tuple[int, ...] = ()
    candidates: tuple[int, ...] = ()
    spent: Fraction = Fraction(0)
    evidence: tuple[Fraction, ...] = ()

    def encode(self) -> dict[str, Any]:
        """Builds the JSON-ready record, fractions as ``"p/q"`` strings.

        Returns:
            Every field; `decode` rebuilds the same state exactly.
        """
        return {
            "tests": self.tests,
            "rejections": list(self.rejections),
            "candidates": list(self.candidates),
            "spent": str(self.spent),
            "evidence": [str(value) for value in self.evidence],
        }

    @classmethod
    def decode(cls, record: Any) -> "State":
        """Rebuilds a state from `encode`.

        Args:
            record: A mapping as written by `encode`.

        Returns:
            The state.

        Raises:
            ValueError: If the record has unexpected or missing fields, or a
                field does not parse.
        """
        names = {"tests", "rejections", "candidates", "spent", "evidence"}
        if not isinstance(record, dict) or set(record) != names:
            raise errors.InputError("unexpected or missing state fields")
        return cls(
            tests=qualification.Field(name="tests").count(record["tests"]),
            rejections=tuple(int(time) for time in record["rejections"]),
            candidates=tuple(int(time) for time in record["candidates"]),
            spent=budget.Amount(name="spent").parse(record["spent"]),
            evidence=tuple(
                budget.Amount(name="evidence").parse(value)
                for value in record["evidence"]
            ),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """The outcome of one test.

    Attributes:
        level: Test level `alpha_t` the rule assigned.
        rejected: Whether the hypothesis was rejected.
        candidate: Whether it was a SAFFRON candidate (False otherwise).
        e_value: The e-value used by e-LOND (None for the p-value rules).
        wealth_before: Wealth before the test.
        wealth_after: Wealth after the test.
        state: The state after the test.
        exhausted: Whether the rule had no level left for this hypothesis
            (``level == 0``): it was refused with "budget exhausted", which
            is logged, rather than tested and retained.
        added: Earlier hypotheses rejected at this step. Only online e-BH,
            which may reject an earlier hypothesis later, fills it.
    """

    level: Fraction
    rejected: bool
    candidate: bool
    e_value: float | None
    wealth_before: Fraction
    wealth_after: Fraction
    state: State
    exhausted: bool = False
    added: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Calibrator:
    """The p-to-e calibrator ``f_kappa(p) = kappa * p ** (kappa - 1)``.

    Attributes:
        kappa: Calibrator parameter, strictly between 0 and 1.
    """

    kappa: float = DEFAULT_KAPPA

    def __post_init__(self) -> None:
        """Validates the parameter.

        Raises:
            ValueError: If `kappa` is not strictly between 0 and 1. A
                non-finite value is refused with a `ValueError` by
                `qualification.Field.finite`.
        """
        level = qualification.Field(name="kappa").finite(self.kappa)
        if not 0.0 < level < 1.0:
            logger.debug("kappa %s is outside (0, 1)", level)
            raise errors.InputError("kappa must be strictly between 0 and 1")

    def calibrate(self, p: float) -> float:
        """Turns a p-value into an e-value with ``kappa * p ** (kappa - 1)``.

        Args:
            p: A super-uniform p-value in [0, 1]. Values below 1e-300 are
                raised to 1e-300, which only weakens the evidence.

        Returns:
            A finite e-value. ``kappa = 0.5`` uses only an exactly rounded
            square root, so the result is identical on every platform.

        Raises:
            ValueError: If `p` is outside [0, 1].
        """
        qualification.Field(name="p").probability(p)
        floored = max(p, P_FLOOR)
        if self.kappa == DEFAULT_KAPPA:
            return 0.5 / math.sqrt(floored)
        result: float = self.kappa * floored ** (self.kappa - 1.0)
        return result

    def agrees(self, p: float, e: float) -> bool:
        """Checks that a stored e-value is the calibrated p-value.

        Args:
            p: The stored p-value.
            e: The stored e-value.

        Returns:
            Whether `e` is within ``TOLERANCE * max(1, f(p))`` of ``f(p)``.
        """
        expected = self.calibrate(p)
        return abs(e - expected) <= TOLERANCE * max(1.0, expected)


class Tester(abc.ABC):
    """Base class: a level function plus a decision and wealth bookkeeping.

    Every concrete rule (one that sets its own `name`) registers itself in
    `kinds` when its class is defined, so `settings.Settings` builds any
    rule by name without a branch per rule.

    Attributes:
        kinds: Every concrete rule class, by name, in definition order.
        name: The rule's name.
        guarantee: What the rule promises and under which assumptions.
        alpha: Target FDR level, as an exact fraction.
        discount: The discount sequence.
    """

    kinds: ClassVar[dict[str, type["Tester"]]] = {}
    name: ClassVar[str]
    guarantee: ClassVar[Guarantee]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a concrete rule under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Tester.kinds[cls.name] = cls

    def __init__(self, alpha: Any, discount: Discount | None = None) -> None:
        """Creates the rule.

        Args:
            alpha: Target FDR level in [0, 1].
            discount: The discount sequence (default ``1 / (j (j + 1))``).
        """
        self.alpha = self.rational(alpha, "alpha")
        self.discount = discount if discount is not None else Discount()

    @classmethod
    @abc.abstractmethod
    def configure(cls, settings: Any, discount: Discount) -> Self:
        """Builds the rule from its settings (`settings.Settings`).

        Args:
            settings: The rule's settings.
            discount: The discount sequence derived from their horizon.

        Returns:
            The rule.
        """

    @staticmethod
    def rational(value: Any, name: str) -> Fraction:
        """Reads a level in [0, 1] as an exact fraction.

        Args:
            value: An int, float or `Fraction`; a float is read as its
                shortest decimal (not its binary value) and a bool is
                refused.
            name: Field name used in the error message.

        Returns:
            The exact value.

        Raises:
            ValueError: If the value is outside [0, 1]. A value that is not
                a finite number is refused by `budget.Amount.exact`.
        """
        amount = budget.Amount(name=name).exact(value)
        if not 0 <= amount <= 1:
            logger.debug("%s %s is outside [0, 1]", name, amount)
            raise errors.InputError(f"{name} must be within [0, 1]")
        return amount

    def agrees(self, evidence: Evidence) -> bool:  # noqa: ARG002 -- a rule without a calibrator stores no e-value to check; `Calibrated` overrides it
        """Checks that stored evidence is consistent with this rule.

        Args:
            evidence: The stored p-value and e-value of one hypothesis.

        Returns:
            True in the base class; the e-value rules check that a stored
            e-value is the calibrated p-value.
        """
        return True

    @abc.abstractmethod
    def level(self, state: State) -> Fraction:
        """Computes the level of the next hypothesis from the past only.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            The test level ``alpha_t`` of the next hypothesis.
        """

    @abc.abstractmethod
    def wealth(self, state: State) -> Fraction:
        """Computes the wealth in a state.

        Args:
            state: The state to measure.

        Returns:
            The wealth, as the rule defines it.
        """

    @abc.abstractmethod
    def decide(
        self, level: Fraction, evidence: Evidence
    ) -> tuple[bool, bool, float | None]:
        """Decides one test.

        Args:
            level: The level assigned to the hypothesis.
            evidence: Its p-value or e-value.

        Returns:
            Whether it is rejected, whether it is a candidate, and the
            e-value used (None for the p-value rules).
        """

    def expend(
        self,
        state: State,
        level: Fraction,
        candidate: bool,  # noqa: ARG002 -- the default charges every level; subclasses that discount candidates override it with this signature
    ) -> Fraction:
        """Computes the level spent after a test.

        The default charges every level.

        Args:
            state: The state before the test.
            level: The level the test was given.
            candidate: Whether the test was a candidate.

        Returns:
            The total level spent after the test.
        """
        return state.spent + level

    def remaining(self, state: State) -> Fraction:
        """Gives the budget not yet used, the quantity a caller may query.

        Args:
            state: The state to measure.

        Returns:
            The wealth of `state` as the rule defines it (for the e-value
            rules, the share of ``alpha`` not yet assigned to a decision).
        """
        return self.wealth(state)

    def exhausted(self, state: State) -> bool:
        """Checks whether the next hypothesis would be refused.

        Args:
            state: The state after the previous hypothesis.

        Returns:
            True when the rule assigns the next hypothesis a level of zero.
        """
        return self.level(state) == 0

    def refuse(self, time: int) -> None:
        """Logs the explicit "budget exhausted" refusal of one hypothesis.

        Args:
            time: The 1-based index of the refused hypothesis.
        """
        logger.warning(
            "%s budget exhausted: hypothesis %d is refused, not tested "
            "(alpha %s, horizon %s)",
            self.name,
            time,
            self.alpha,
            self.discount.horizon,
        )

    def step(self, state: State, evidence: Evidence) -> Step:
        """Tests the next hypothesis.

        Args:
            state: State after the previous hypothesis.
            evidence: The p-value or e-value of the next hypothesis.

        Returns:
            The level, the decision, the wealth and the new state. A
            hypothesis given a level of zero is marked `exhausted` and the
            refusal is logged. A rule that needs a kind of evidence the item
            lacks refuses it with a `ValueError` (see `decide`).

        Raises:
            InvariantError: If the wealth would turn negative.
        """
        level = self.level(state)
        rejected, candidate, e_value = self.decide(level, evidence)
        time = state.tests + 1
        if level == 0:
            self.refuse(time)
        moved = State(
            tests=time,
            rejections=(*state.rejections, time)
            if rejected
            else state.rejections,
            candidates=(*state.candidates, time)
            if candidate
            else state.candidates,
            spent=self.expend(state, level, candidate),
        )
        after = self.wealth(moved)
        if after < 0:
            raise InvariantError(f"wealth would be negative at test {time}")
        return Step(
            level=level,
            rejected=rejected,
            candidate=candidate,
            e_value=e_value,
            wealth_before=self.wealth(state),
            wealth_after=after,
            state=moved,
            exhausted=level == 0,
        )

    def credit(self, state: State) -> Fraction:  # noqa: ARG002 -- the default earns no credit; LORD++ and SAFFRON override it with this signature
        """Computes the credit earned, used by LORD++ and SAFFRON.

        Args:
            state: The state to measure.

        Returns:
            Zero in the base class; the p-value rules return the initial
            wealth plus a reward per rejection.
        """
        return Fraction(0)
