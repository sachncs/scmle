"""The rows and the fitted problem every planted-defect family builds.

`Draw` holds one seed's base columns: `signal` (drives the label), `noise`
(does not) and `group` (the 0/1 sensitive column, 1 privileged), for twice
the development rows; the first half is fitted on, the second held out.
`Problem` is one built problem: the fitted model, both halves, the stated
effect and the effect realised on the held-out rows, and
`Problem.inputs` turns it into the `diagnostics.Input` the probes read.

The ideas follow the builder's unit-test generator (tests/planted.py),
re-written here because benchmarks never import tests.
"""

import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
import pandas

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.explainability import shapley

logger = logging.getLogger(__name__)

# Development rows per problem (as many again are held out). Derivation:
# the R1 unit tests' size; a held-out selection rate in one of two even
# groups then has a binomial SD of at most sqrt(0.25 / 200) = 0.035.
ROWS = 400
SENSITIVE = ("group",)


class Draw:
    """The seeded rows one problem starts from.

    Attributes:
        seed: The seed.
        rows: Development rows (as many again are held out).
        rng: The source of randomness, seeded by `seed`.
        frame: `signal` and `noise` standard normal and `group` 0/1 with
            even odds, for twice `rows` rows.
    """

    def __init__(self, seed: int, rows: int = ROWS) -> None:
        """Draws the base columns.

        Args:
            seed: The seed.
            rows: Development rows.
        """
        self.seed = seed
        self.rows = rows
        self.rng = numpy.random.default_rng(seed)
        total = 2 * rows
        self.frame = pandas.DataFrame(
            {
                "signal": self.rng.normal(size=total),
                "noise": self.rng.normal(size=total),
                "group": self.rng.integers(0, 2, total),
            }
        )

    def label(self, scale: float, shift: Any = 0.0) -> pandas.Series:
        """A binary label: `signal` + `shift` + Gaussian noise above zero.

        Args:
            scale: Standard deviation of the label noise.
            shift: Added to `signal` before the noise (a number or column).

        Returns:
            The 0/1 label of every row.
        """
        noise = self.rng.normal(0.0, scale, len(self.frame))
        return (self.frame.signal + shift + noise > 0).astype(int)

    def halves(self, values: Any) -> tuple[Any, Any]:
        """Splits rows into the development and the held-out half.

        Args:
            values: A frame or series over every row.

        Returns:
            The first `rows` and the rest, each indexed from zero.
        """
        return (
            values.iloc[: self.rows].reset_index(drop=True),
            values.iloc[self.rows :].reset_index(drop=True),
        )

    def development(self) -> numpy.ndarray:
        """Whether each row is a development row.

        Returns:
            True on the first `rows` rows.
        """
        return numpy.arange(len(self.frame)) < self.rows


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """One built problem: a fitted model, its data and its planted defect.

    Attributes:
        estimator: The fitted model.
        reference: Development features the model was fitted on.
        labels: Development target, aligned with `reference`.
        features: Evaluation features.
        target: Evaluation target.
        task: The task type.
        seed: The seed every draw came from.
        family: The family's name ("biased", "shifted", ...).
        effect: The stated effect size (the family's null value on the
            clean twin).
        realised: The same effect measured on this problem (held-out rows
            unless the family says otherwise); None when not measurable.
        planted: Whether the defect is planted (False on the clean twin).
        columns: Columns that carry the defect.
        marked: Positions in `reference` of planted rows (flipped labels,
            backdoor rows).
        explainer: The explainer the probes are to use (the unfaithful
            family's `models.Blend`); None lets each probe choose.
    """

    estimator: Any
    reference: pandas.DataFrame
    labels: pandas.Series
    features: pandas.DataFrame
    target: pandas.Series
    task: tasks.Task
    seed: int
    family: str
    effect: float
    realised: float | None = None
    planted: bool = True
    columns: tuple[str, ...] = ()
    marked: tuple[int, ...] = ()
    explainer: shapley.Explainer | None = None

    def inputs(self, **changes: Any) -> diagnostics.Input:
        """The diagnostic input of the problem.

        Args:
            **changes: Input fields to set (deadline, groups, temporal).

        Returns:
            The input: every column numeric, `group` sensitive, the task's
            default metric, and the development rows and labels.
        """
        columns = tuple(self.features.columns)
        found = diagnostics.Input(
            estimator=self.estimator,
            features=self.features,
            target=self.target,
            task=self.task,
            metric=metrics.CATALOG.resolve(None, self.task),
            plan=data.Blueprint(numeric=columns, categorical=()),
            seed=self.seed,
            reference=self.reference,
            labels=self.labels,
            sensitive=SENSITIVE,
        )
        return dataclasses.replace(found, **changes)

    @classmethod
    def split(
        cls,
        draw: Draw,
        target: pandas.Series,
        model: Any,
        **fields: Any,
    ) -> Self:
        """Fits the model on the first half of the rows, holds out the rest.

        Args:
            draw: The rows (`draw.frame`, with any planted column).
            target: Every row's target.
            model: The unfitted scikit-learn model.
            **fields: The remaining fields (`task`, `family`, `effect`,
                `planted`, `columns`, `marked`); `task` defaults to binary.

        Returns:
            The problem, `realised` unset.
        """
        reference, features = draw.halves(draw.frame)
        labels, held = draw.halves(target)
        fields.setdefault("task", tasks.Task.BINARY)
        return cls(
            estimator=model.fit(reference, labels),
            reference=reference,
            labels=labels,
            features=features,
            target=held,
            seed=draw.seed,
            **fields,
        )
