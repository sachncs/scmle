"""The estimate record and the interface every identification strategy has."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.charter import causal
from scmle.causal.identification import battery
from scmle.causal.identification import select

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Est:
    """A point estimate with its standard error and interval.

    Attributes:
        estimate: The point estimate.
        se: Its standard error (NaN when the strategy gives none).
        low: Lower interval limit.
        high: Upper interval limit.
        n: Rows used.
        detail: Strategy-specific extras for the report.
        df: Degrees of freedom of the t reference of the interval; infinite
            when it is normal. A Wald test of the estimate uses the same
            reference.
    """

    estimate: float
    se: float
    low: float
    high: float
    n: int
    detail: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    df: float = math.inf

    def conclusive(self) -> bool:
        """Tests whether the interval excludes zero.

        Returns:
            True when the lower limit is above zero or the upper limit is
            below it.
        """
        return self.low > 0 or self.high < 0

    def waldify(self, name: str, kind: str) -> battery.Test | None:
        """Builds a Wald test of this estimate as a placebo.

        Args:
            name: Name of the test.
            kind: Kind of the test.

        Returns:
            The test, or None when the standard error is not finite and
            positive.
        """
        if not numpy.isfinite(self.se) or self.se <= 0:
            logger.debug("placebo %s has no usable standard error", name)
            return None
        return battery.Test.wald(name, kind, self.estimate, self.se, self.df)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Gates:
    """The certified gates a strategy's tier relies on (`tier.Inputs`).

    Attributes:
        interval: Gate of the primary interval's coverage (or size).
        battery: Gate of the falsification battery.
        design: Gates of the design diagnostics, if any.
        sensitivity: Gate of the sensitivity analysis, or None when the
            strategy has none.
    """

    interval: str
    battery: str
    design: tuple[str, ...] = ()
    sensitivity: str | None = None


class Estimator:
    """What a strategy needs: design check, estimator, controls, extras.

    A strategy's subclass names its strategy in its class statement
    (`class Backdoor(Estimator, strategy="backdoor_aipw")`), which sets
    `name` and registers it in `strategies`, and implements the hooks.
    `prepare` runs on `X` only; every later method reads `C`.

    Attributes:
        name: Registry name of the strategy (`select.STRATEGIES`).
        strategies: Every registered strategy's class, by name.
        gates: The certified gates the strategy's tier relies on; each
            registered strategy sets its own.
        spec: The charter's causal block.
        x: Exploration rows.
        seed: Seed of the learners.
        learner: `linear` or `boosted` nuisance learners.
        falsify: Familywise level of the falsification battery.
        design: Design diagnostics for the report.
        refusal: Why the claim must be refused, or None.
        weak: Whether the instrument was found weak.
        unit: Whether there is a single treated unit (nothing to hold
            out).
        notes: Remarks for the report.
    """

    name: ClassVar[str] = ""
    strategies: ClassVar[dict[str, type["Estimator"]]] = {}
    gates: ClassVar[Gates]

    def __init_subclass__(
        cls, strategy: str | None = None, **kwargs: object
    ) -> None:
        """Registers a strategy's class under the name it declares.

        A subclass that declares no strategy (a test double) sets `name`
        itself and is not registered.

        Args:
            strategy: Registry name of the strategy, or None.
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if strategy is not None:
            cls.name = strategy
            Estimator.strategies[strategy] = cls

    def __init__(
        self,
        spec: causal.Question,
        x: pandas.DataFrame,
        seed: int,
        learner: str,
        falsify: float,
    ) -> None:
        """Stores the settings of the strategy.

        Args:
            spec: The charter's causal block.
            x: Exploration rows.
            seed: Seed of the learners.
            learner: `linear` or `boosted` nuisance learners.
            falsify: Familywise level of the falsification battery.
        """
        self.spec = spec
        self.x = x
        self.seed = seed
        self.learner = learner
        self.falsify = falsify
        self.design: dict[str, Any] = {}
        self.refusal: str | None = None
        self.weak = False
        self.unit = False
        self.notes: list[str] = []

    def prepare(self) -> None:
        """Runs the design diagnostics and freezes quantities, from `X` only.

        The base class does nothing; subclasses fill `design` and may set
        `refusal`.
        """

    def estimate(self, c: pandas.DataFrame, level: float) -> Est:
        """Computes the primary estimate on `C`.

        Args:
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The estimate with its standard error and interval.

        Raises:
            NotImplementedError: Always, in the base class; subclasses
                override it.
        """
        raise NotImplementedError

    def reckon(
        self, c: pandas.DataFrame, level: float, outcome: str | None = None
    ) -> Est:
        """Computes the same estimate on `C` with another outcome column.

        Args:
            c: The confirmation rows.
            level: Confidence level.
            outcome: The outcome column to use, or None for the charter's
                outcome.

        Returns:
            The estimate with its standard error and interval.

        Raises:
            NotImplementedError: Always, in the base class; subclasses
                override it.
        """
        raise NotImplementedError

    def caveats(self, controls: Sequence[causal.Control]) -> list[str]:
        """Notes the declared controls this strategy cannot run.

        Args:
            controls: The charter's negative controls.

        Returns:
            Each control's `caveat` for this strategy, in charter order.
        """
        notes = (control.caveat(self) for control in controls)
        return [note for note in notes if note is not None]

    def unsupported(self, control: causal.Exposure) -> str | None:
        """Notes that the strategy cannot run a negative-control exposure.

        Args:
            control: The declared exposure.

        Returns:
            The note: only an adjustment strategy estimates the effect of
            another treatment.
        """
        return (
            f"negative-control exposure {control.variable} is only "
            "supported for backdoor_aipw and was not run"
        )

    def negatives(
        self, c: pandas.DataFrame, level: float
    ) -> list[battery.Test]:
        """Runs each declared negative control through its kind's hook on `C`.

        Args:
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The usable test of each control, in charter order.
        """
        found = (
            control.falsify(self, c, level) for control in self.spec.controls
        )
        return [test for test in found if test is not None]

    def outcome(
        self, control: causal.Outcome, c: pandas.DataFrame, level: float
    ) -> battery.Test | None:
        """Tests a negative-control outcome: the estimate on it must be 0.

        Args:
            control: The declared outcome.
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The Wald test of the strategy's estimate with the control as the
            outcome, or None when it has no usable standard error.
        """
        est = self.reckon(c, level, control.variable)
        return est.waldify(
            f"negative_outcome:{control.variable}", "negative_outcome"
        )

    def exposure(
        self, control: causal.Exposure, c: pandas.DataFrame, level: float
    ) -> battery.Test | None:
        """Tests a negative-control exposure, where the strategy can.

        Args:
            control: The declared exposure.
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            None in the base class: the strategy cannot estimate the effect
            of another treatment, and `unsupported` notes it.
        """
        del control, c, level
        return None

    def checked(self, plan: select.Plan) -> bool:
        """Decides whether the adjustment the strategy relies on is checked.

        Args:
            plan: The selector's plan.

        Returns:
            True: a strategy that adjusts for no measured confounders has
            no adjustment set to check.
        """
        del plan
        return True

    def controls(self, c: pandas.DataFrame, level: float) -> list[battery.Test]:  # noqa: ARG002 -- base-class hook; overriding strategies use these arguments
        """Runs the falsification tests on `C` (negative controls and placebos).

        Args:
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The tests; the base class has none.
        """
        return []

    def sensitivity(self, c: pandas.DataFrame, level: float) -> dict[str, Any]:  # noqa: ARG002 -- base-class hook; overriding strategies use these arguments
        """Assesses sensitivity to unmeasured confounding.

        Args:
            c: The confirmation rows.
            level: Confidence level.

        Returns:
            The sensitivity document; the base class returns `holds` as None
            with a note that the strategy has no sensitivity analysis.
        """
        return {
            "holds": None,
            "note": "no sensitivity analysis for this strategy",
        }
