"""Survival model adapters."""

from collections.abc import Mapping
import logging
from typing import Any

from scmle.contracts import models
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.models.survival import estimators

logger = logging.getLogger(__name__)

SURVIVAL = frozenset({tasks.Task.SURVIVAL})


class Cox(models.Model):
    """Penalised Cox proportional hazards."""

    name = "cox_ph"
    family = "linear"
    capabilities = models.Capabilities(tasks=SURVIVAL, scaling=True, cost=2)
    space = search.Space(
        parameters=(
            search.Real(name="penalty", low=1e-3, high=100.0, log=True),
        )
    )

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,  # noqa: ARG002 -- required by Model.build
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Returns an unfitted Cox model.

        Args:
            task: Resolved task type.
            seed: Random seed.
            params: Search-space overrides passed to the model constructor.

        Returns:
            An unfitted penalised Cox regressor; `seed` is not used.
        """
        return estimators.Hazards(**dict(params or {}))


class Hazard(models.Model):
    """Boosted trees on a discrete-time hazard."""

    name = "discrete_time_boosting"
    family = "boosting"
    capabilities = models.Capabilities(
        tasks=SURVIVAL, missing=False, cost=4, factor=4.0
    )
    space = search.Space(
        parameters=(
            search.Real(name="learning_rate", low=0.02, high=0.3, log=True),
            search.Integer(name="max_leaf_nodes", low=4, high=32),
        )
    )

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Returns an unfitted discrete-time boosted hazard model.

        Args:
            task: Resolved task type.
            seed: Random seed.
            params: Search-space overrides passed to the model constructor.

        Returns:
            An unfitted discrete-time boosting hazard model.
        """
        return estimators.Boosting(random_state=seed, **dict(params or {}))


ADAPTERS: tuple[type[models.Model], ...] = (
    Cox,
    Hazard,
)
"""Survival adapter classes, in registration order."""
