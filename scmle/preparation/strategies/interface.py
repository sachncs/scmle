"""The strategy interface, its thresholds and the default strategy."""

import abc
from collections.abc import Mapping
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.preparation import preprocessing

logger = logging.getLogger(__name__)

MIN_IMBALANCE_RATIO = 3.0


TARGET_SKEW_THRESHOLD = 1.0


SKEW_THRESHOLD = 1.0


MIN_INTERACTION_FEATURES = 2


MAX_INTERACTION_FEATURES = 12


MIN_SELECTION_FEATURES = 6


MIN_MISSING_RATE = 0.01


MAX_ITERATIVE_FEATURES = 50


CALIBRATION_FOLDS = 3


class Strategy(abc.ABC):
    """One way of preparing and wrapping a candidate pipeline.

    Every subclass that sets its own `name` registers itself, in definition
    order, so `Strategy.lookup` finds it from the name a trial records.

    Attributes:
        name: Registry name recorded on trials.
        description: Why one would try it.
        optional: Whether the strategy runs only when requested by name,
            never among the defaults.
        registry: Every registered strategy class, keyed by name.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    optional: ClassVar[bool] = False
    registry: ClassVar[dict[str, type["Strategy"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that names itself.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            Strategy.registry[cls.name] = cls

    @classmethod
    def lookup(cls, name: str) -> "Strategy":
        """Looks up a registered data strategy.

        Args:
            name: The strategy name, as recorded on trials.

        Returns:
            A fresh instance of the registered strategy.

        Raises:
            ConfigError: If the name is unknown.
        """
        if name not in Strategy.registry:
            logger.debug("refused unknown strategy %r", name)
            raise errors.ConfigError(
                f"unknown strategy '{name}'; available: "
                f"{sorted(Strategy.registry)}"
            )
        return Strategy.registry[name]()

    @classmethod
    def experimental(cls) -> tuple[str, ...]:
        """Names every registered strategy other than the default one.

        Returns:
            The names, in registration order.
        """
        return tuple(
            name
            for name in Strategy.registry
            if name != experiments.DEFAULT_STRATEGY
        )

    @classmethod
    def optionals(cls) -> frozenset[str]:
        """Names the strategies that run only when requested by name.

        Returns:
            The opt-in names.
        """
        return frozenset(
            name
            for name, strategy in Strategy.registry.items()
            if strategy.optional
        )

    @classmethod
    def defaults(cls) -> tuple[str, ...]:
        """Names the experimental strategies tried without being requested.

        Returns:
            The names, in registration order.
        """
        return tuple(
            name
            for name in cls.experimental()
            if not Strategy.registry[name].optional
        )

    def applicability(
        self,
        profile: data.Portrait,  # noqa: ARG002 -- subclasses override with it
        task: tasks.Task,  # noqa: ARG002 -- subclasses override with it
        adapter: models.Model,
    ) -> str | None:
        """Explains why the strategy does not apply, if it does not.

        Args:
            profile: Dataset profile.
            task: Resolved task type.
            adapter: Model the strategy would be combined with.

        Returns:
            A reason, or None when the strategy is applicable.
        """
        if adapter.family == "baseline":
            return "the baseline model is never transformed"
        return None

    @abc.abstractmethod
    def build(
        self,
        plan: data.Blueprint,
        adapter: models.Model,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
        featurise: preprocessing.Featuriser | None = None,
    ) -> models.Estimator:
        """Builds the complete, unfitted candidate.

        Args:
            plan: Feature columns by kind.
            adapter: Model family.
            task: Resolved task type.
            seed: Random seed.
            params: Hyperparameter overrides.
            featurise: Builds the featuriser of the plan: the data kind's
                (`kinds.Kind.featurise`).

        Returns:
            The candidate estimator (preprocessing included).
        """


class Default(Strategy):
    """Standard preprocessing; the reference every other strategy must beat."""

    name = experiments.DEFAULT_STRATEGY
    description = "standard preprocessing"

    def applicability(
        self,
        profile: data.Portrait,  # noqa: ARG002 -- Strategy interface
        task: tasks.Task,  # noqa: ARG002 -- Strategy interface
        adapter: models.Model,  # noqa: ARG002 -- Strategy interface
    ) -> str | None:
        """Always applicable.

        Args:
            profile: Dataset profile.
            task: Resolved task type.
            adapter: Model the strategy would be combined with.

        Returns:
            A reason the strategy does not apply, or None when it applies.
        """
        return None

    def build(
        self,
        plan: data.Blueprint,
        adapter: models.Model,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
        featurise: preprocessing.Featuriser | None = None,
    ) -> models.Estimator:
        """Builds the standard pipeline.

        Args:
            plan: Feature columns by kind.
            adapter: Model family.
            task: Resolved task type.
            seed: Random seed.
            params: Hyperparameter overrides.
            featurise: Builds the featuriser of the plan: the data kind's
                (`kinds.Kind.featurise`).

        Returns:
            The unfitted candidate estimator, preprocessing included.
        """
        pipeline: models.Estimator = preprocessing.Candidate(
            plan=plan
        ).instantiate(adapter, task, seed, params, featurise=featurise)
        return pipeline
