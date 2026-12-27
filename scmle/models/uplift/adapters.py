"""Uplift model adapters."""

from collections.abc import Mapping
import inspect
import logging
from typing import Any

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.models.uplift import estimators

logger = logging.getLogger(__name__)

UPLIFT = frozenset({tasks.Task.UPLIFT})


class Uplift(models.Model):
    """A meta-learner built from outcome models of one family.

    Configure it with keyword arguments, or subclass it and declare the same
    names as class attributes. An argument left out keeps the class-level
    value, so both styles work.

    Attributes:
        learner: The estimator class.
        kind: Outcome-model family the learner fits, a key of
            `estimators.Family.kinds`.
    """

    learner: type = estimators.Pair
    kind = "boosting"
    family = "causal"

    def __init__(
        self,
        *,
        name: str | None = None,
        family: str | None = None,
        capabilities: models.Capabilities | None = None,
        learner: type | None = None,
        kind: str | None = None,
    ) -> None:
        """Sets the declared data on this instance.

        Args:
            name: Unique registry name.
            family: Coarse family used for reporting.
            capabilities: Declared capabilities.
            learner: Estimator class the adapter builds.
            kind: Outcome-model family, a key of `estimators.Family.kinds`.
        """
        given: dict[str, Any] = {
            "name": name,
            "family": family,
            "capabilities": capabilities,
            "learner": learner,
            "kind": kind,
        }
        for attribute, value in given.items():
            if value is not None:
                setattr(self, attribute, value)

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Builds the learner; the outcome kind is set by the wrapper.

        Args:
            task: Resolved task type.
            seed: Random seed of the outcome models.
            params: Only the `classify` entry is read (default True, a 0/1
                outcome); other entries are ignored.

        Returns:
            An unfitted uplift learner of the adapter's `learner` class,
            given the adapter's `kind` when its constructor takes one.

        Raises:
            ConfigError: If the adapter names a non-default `kind` for a
                learner class that cannot take it.
        """
        settings = dict(params or {})
        options: dict[str, bool | int | str] = {
            "classify": settings.pop("classify", True),
            "random_state": seed,
        }
        if "kind" in inspect.signature(self.learner).parameters:
            options["kind"] = self.kind
        elif self.kind != Uplift.kind:
            logger.debug(
                "%s: %s takes no outcome kind",
                self.name,
                self.learner.__name__,
            )
            raise errors.ConfigError(
                f"{self.name}: {self.learner.__name__} takes no outcome kind"
            )
        learner: models.Estimator = self.learner(**options)
        return learner


T_LEARNER = Uplift(
    name="uplift_t_learner",
    capabilities=models.Capabilities(
        tasks=UPLIFT, missing=True, cost=3, factor=4.0
    ),
    learner=estimators.Pair,
)

S_LEARNER = Uplift(
    name="uplift_s_learner",
    capabilities=models.Capabilities(
        tasks=UPLIFT, missing=True, cost=3, factor=3.0
    ),
    learner=estimators.Pool,
)

X_LEARNER = Uplift(
    name="uplift_x_learner",
    capabilities=models.Capabilities(
        tasks=UPLIFT, missing=True, cost=4, factor=5.0
    ),
    learner=estimators.Cross,
)

LINEAR = Uplift(
    name="uplift_linear_t_learner",
    family="linear",
    capabilities=models.Capabilities(tasks=UPLIFT, scaling=True, cost=1),
    learner=estimators.Pair,
    kind="linear",
)
"""T-learner on logistic or ridge outcome models: the linear family."""

UPLIFT_ADAPTERS: tuple[models.Model, ...] = (
    T_LEARNER,
    S_LEARNER,
    X_LEARNER,
    LINEAR,
)
