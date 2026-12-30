"""Minimum functionality on templated cases with known outcomes (B3).

A `Template` declares a capability the model must have: some columns
pinned to values (`fixed`) and the outcome every such case must get (an
`Expectation`: a class `Label`, or a value inside a `Band`). Its cases are
evaluation rows drawn at random with the pinned columns overwritten, so
the other columns keep a realistic spread. `Functionality` scores every
template's cases and holds each pass rate's Clopper-Pearson interval to the
template's capability floor (plan/research/ml_testing.md section 2.2, B3).
"""

import abc
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import invariance
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Expectation(abc.ABC):
    """The outcome every case of a template must get."""

    @abc.abstractmethod
    def met(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Which cases came out right.

        Args:
            predictions: The model's prediction for each case.

        Returns:
            A boolean per case.
        """


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Label(Expectation):
    """A classifier must predict this class.

    Attributes:
        value: The expected class.
    """

    value: Any

    def met(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Cases predicted as the expected class.

        Args:
            predictions: Predicted classes.

        Returns:
            True where the prediction equals `value`.
        """
        return numpy.asarray(predictions == self.value, dtype=bool)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Band(Expectation):
    """A regressor must predict a value inside a closed range.

    Attributes:
        low: Least acceptable value.
        high: Greatest acceptable value.
    """

    low: float
    high: float

    def met(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Cases predicted inside the range.

        Args:
            predictions: Predicted values.

        Returns:
            True where `low <= prediction <= high`.
        """
        values = numpy.asarray(predictions, dtype=float)
        return (values >= self.low) & (values <= self.high)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Template:
    """One declared capability: pinned columns and the outcome they force.

    Attributes:
        name: The capability's name (its key in a verdict's detail).
        fixed: Column to the value every case pins it to.
        expectation: The outcome every case must get.
        capability: Floor on the pass rate; None takes the probe's.
        cases: Cases drawn; None takes the probe's.
    """

    name: str
    fixed: Mapping[str, Any]
    expectation: Expectation
    capability: float | None = None
    cases: int | None = None

    def draw(
        self,
        features: pandas.DataFrame,
        rng: numpy.random.Generator,
        cases: int,
    ) -> pandas.DataFrame:
        """Builds the template's cases.

        Args:
            features: The evaluation rows the cases start from.
            rng: Source of randomness.
            cases: How many to draw (with replacement).

        Returns:
            The drawn rows with the `fixed` columns overwritten.
        """
        picked = rng.integers(0, len(features), cases)
        frame = features.iloc[picked].reset_index(drop=True)
        for column, value in self.fixed.items():
            frame[column] = value
        return frame


class Functionality(invariance.Tally):
    """B3: templated capability cases must come out right.

    Catalogue id B3 of plan/research/ml_testing.md section 2.2, after
    CheckList's minimum functionality tests [5]. Each template's pass rate
    gets a Clopper-Pearson interval at a Bonferroni level over the
    templates (one minus 0.05 over their number), held to its floor as the
    research reads it: a model fails a template whose upper bound is below
    the floor, passes one whose lower bound reaches it, and the zone
    between is unassessable, never a pass (`Tally.judge`). The verdict is
    the worst template's: any fail fails, else any unassessable template
    makes the whole unassessable.

    Attributes:
        capability: Default floor on a template's pass rate, 0.90: a
            capability holds when nine in ten of its cases come out right.
            At the default 100 cases a model passes with at most 4 wrong
            cases (lower bound 0.901) and fails with 17 or more (upper
            bound below 0.90), at the level of a single template.
        cases: Default cases per template, 100: a perfect model's lower
            bound is then 0.964, clear of the floor, and the cost is one
            prediction over 100 rows per template.
        templates: The declared templates.
    """

    name = "functionality"
    ids = ("B3",)
    axis = verdict.Axis.BEHAVIOUR
    cost = verdict.Cost.CHEAP
    citations = ("[5]",)
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    passes = 1.0
    capability: ClassVar[float] = 0.90
    cases: ClassVar[int] = 100

    def __init__(self, templates: Sequence[Template] = ()) -> None:
        """Stores the declared templates.

        Args:
            templates: The capabilities to test.
        """
        self.templates = tuple(templates)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Scores every template's cases and judges each pass rate.

        Args:
            inputs: The fitted model and evaluation rows.

        Returns:
            The worst template's verdict, with every template's counts in
            `detail`; unassessable without templates or rows, or with a
            pinned column the rows lack; truncated when the deadline cuts
            the templates short.
        """
        if not self.templates:
            return self.refuse("no capability templates declared")
        if inputs.features.empty:
            return self.refuse("no evaluation rows to draw cases from")
        missing = sorted(
            {
                column
                for template in self.templates
                for column in template.fixed
                if column not in inputs.features
            }
        )
        if missing:
            return self.refuse(f"templates pin absent columns: {missing}")
        rng = numpy.random.default_rng(inputs.seed)
        level = 1.0 - (1.0 - probe.LEVEL) / len(self.templates)
        found: dict[str, Mapping[str, object]] = {}
        judged: list[verdict.Verdict] = []
        for done, template in enumerate(self.templates):
            cut = self.cutoff(
                inputs,
                done=done,
                planned=len(self.templates),
                detail={"templates": found},
            )
            if cut is not None:
                return cut
            cases = self.cases if template.cases is None else template.cases
            frame = template.draw(inputs.features, rng, cases)
            met = template.expectation.met(inputs.estimator.predict(frame))
            floor = (
                self.capability
                if template.capability is None
                else template.capability
            )
            single = self.judge(
                int(met.sum()),
                cases,
                verdict.Floor(name="capability", value=floor),
                {},
                level,
            )
            judged.append(single)
            found[template.name] = {
                "passed": int(met.sum()),
                "cases": cases,
                "low": single.low,
                "high": single.high,
                "status": single.status.value,
            }
        worst = min(
            judged,
            key=lambda single: (single.status.rank, single.statistic or 0.0),
        )
        logger.info("functionality: worst template %s", worst.status)
        return dataclasses.replace(
            worst, detail={"templates": found, "level": level}
        )
