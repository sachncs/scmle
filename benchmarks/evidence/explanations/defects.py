"""The C19 defects the shared generator does not plant.

docs/preregistration/c19.md, Population and data. Three probes compute
their attributions inside the probe and take no explainer (H8, H9, H10),
so their catalogue defect is planted as a subclass of the probe that
overrides the one method or setting the catalogue names:

- `Cached` for `stability.Randomized` (H8): an explainer caching the
  first model's attributions;
- `Zeroed` for `stability.Invariance` (H9): an explainer with a fixed zero
  baseline;
- `Starved` for `stability.Neighbours` (H10): LIME with n = 50
  perturbations, drawn per row.

None declares catalogue ids, so none enters `probe.Probe.registry` and the
coverage matrix never sees them. `Defect.registry` maps each honest probe
class to its defective subclass; the `Broken` family hands the defective
one to the planted arm and the honest one to its twin.

Two families are added to `families.Family.registry`: `Broken` (the clean
forest problem, defect in the probe) and `Interacting` (a label driven by
`signal * sign(noise)`, the H20 case).
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
from sklearn import ensemble

from benchmarks.evidence.planted import families
from benchmarks.evidence.planted import problems
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.explainability import stability

logger = logging.getLogger(__name__)


class Defect:
    """A defective subclass of one honest probe, registered by that probe.

    Attributes:
        honest: The probe class the defect stands in for.
        registry: Every defect, by the honest probe class.
    """

    honest: ClassVar[type[probe.Probe]]
    registry: ClassVar[dict[type[probe.Probe], type["Defect"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `honest`.

        Args:
            **kwargs: Passed on along the method resolution order.
        """
        super().__init_subclass__(**kwargs)
        if "honest" in vars(cls):
            Defect.registry[cls.honest] = cls

    @classmethod
    def make(cls, family: "Broken") -> Any:
        """The defective probe for one problem of a family.

        Args:
            family: The family record (`Starved` reads its budget).

        Returns:
            A fresh instance.
        """
        logger.debug("defect %s for %s", cls.__name__, family.name)
        return cls()


class Cached(Defect, stability.Randomized):
    """H8's defect: every model gets the first model's attributions.

    The first call of `attribute` (the trained model's) is kept and
    returned for every later model, the label-randomised refits included,
    so the explanation does not depend on what the model learned.

    Attributes:
        first: The first attribution table, None before the first call.
    """

    honest = stability.Randomized

    def __init__(self) -> None:
        """Starts with nothing cached."""
        super().__init__()
        self.first: numpy.ndarray | None = None

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """The first model's occlusion attribution, whatever the model.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows to explain.
            background: Rows a column is replaced by.

        Returns:
            The table of the first call.
        """
        if self.first is None:
            self.first = super().attribute(inputs, rows, background)
        return self.first


class Zeroed(Defect, stability.Invariance):
    """H9's defect: occlusion against a fixed zero baseline.

    Every numeric column of the background is set to 0, so the baseline
    stays at the raw origin when the inputs and the model are shifted.
    """

    honest = stability.Invariance

    def attribute(
        self,
        inputs: diagnostics.Input,
        rows: pandas.DataFrame,
        background: pandas.DataFrame,
    ) -> numpy.ndarray:
        """Occlusion with every numeric column replaced by zero.

        Args:
            inputs: The diagnostic input holding the estimator.
            rows: Rows to explain.
            background: Ignored but for its shape and columns.

        Returns:
            The occlusion attribution against the zero baseline.
        """
        zero = background.copy()
        zero[self.columns(inputs)] = 0.0
        return super().attribute(inputs, rows, zero)


class Starved(Defect, stability.Neighbours):
    """H10's defect: LIME with a small budget drawn afresh for each row.

    Attributes:
        samples: LIME perturbations per row, `C19_budget`.
    """

    honest = stability.Neighbours
    shared = False

    def __init__(self, samples: int) -> None:
        """Sets the budget.

        Args:
            samples: LIME perturbations per row.
        """
        super().__init__()
        self.samples = samples

    @classmethod
    def make(cls, family: "Broken") -> Any:
        """The starved probe at the family's budget.

        Args:
            family: The family record.

        Returns:
            A fresh instance with `samples` = `family.budget`.
        """
        return cls(samples=family.budget)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Forested(families.Family):
    """The intermediate base of the C19 families: the generator's forest.

    It declares no `name`, so it registers nothing.
    """

    def default(self) -> Any:
        """The `unfaithful` family's forest.

        Returns:
            50 trees of depth at most 6, `random_state` 0.
        """
        return ensemble.RandomForestClassifier(
            n_estimators=50, max_depth=6, random_state=0
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Broken(Forested):
    """The clean forest problem; the defect is in the probe.

    The label is `signal + N(0, SCALE) > 0`, as on the `unfaithful`
    family. Effect 1 means the probe's `Defect` subclass explains every
    row; the twin (effect 0) runs the honest probe. The effect is binary:
    the catalogue names each defect as a whole explainer. Realised: None.

    Attributes:
        budget: LIME perturbations of `Starved`, `C19_budget`.
    """

    name: ClassVar[str] = "broken"
    budget: int = 50

    def build(self, seed: int) -> problems.Problem:
        """Draws and fits the clean forest problem.

        Args:
            seed: The seed.

        Returns:
            The problem.
        """
        draw = problems.Draw(seed, self.rows)
        return problems.Problem.split(
            draw, draw.label(families.SCALE), self.learner(), **self.fields()
        )

    def probe(self, kind: type[probe.Probe], problem: problems.Problem) -> Any:
        """The defective probe on the planted arm, the honest one otherwise.

        Args:
            kind: The honest probe class.
            problem: The problem it will read.

        Returns:
            `Defect.registry[kind].make(self)` when the defect is planted,
            else `kind()`.

        Raises:
            ValueError: If the defect is planted and no defect stands in
                for `kind`.
        """
        logger.debug("probe %s on broken seed %d", kind.name, problem.seed)
        if self.level == self.null:
            return kind()
        if kind not in Defect.registry:
            raise ValueError(f"no planted defect for probe {kind.__name__}")
        return Defect.registry[kind].make(self)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Interacting(Forested):
    """A label driven by an interaction of `signal` and `noise`.

    The latent is `(1 - effect) * signal + effect * signal * sign(noise)`
    and the label is `latent + N(0, SCALE) > 0`. At effect 1 the Bayes
    probability has no main effects, so the pair's population H squared
    is 1; the twin (effect 0) is the `unfaithful` family's clean label.
    Realised: None.
    """

    name: ClassVar[str] = "interacting"

    def build(self, seed: int) -> problems.Problem:
        """Draws the interacting label and fits the forest.

        Args:
            seed: The seed.

        Returns:
            The problem, `signal` and `noise` the defect columns.
        """
        draw = problems.Draw(seed, self.rows)
        signal = draw.frame.signal
        turned = signal * numpy.sign(draw.frame.noise)
        target = draw.label(families.SCALE, self.level * (turned - signal))
        return problems.Problem.split(
            draw,
            target,
            self.learner(),
            **self.fields(columns=("signal", "noise")),
        )
