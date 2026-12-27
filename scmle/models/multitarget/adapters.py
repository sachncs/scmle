"""Adapters for multi-label and multi-output tasks."""

from collections.abc import Mapping
import logging
from typing import Any

from sklearn import ensemble
from sklearn import linear_model

from scmle.contracts import models
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.models.multitarget import estimators

logger = logging.getLogger(__name__)

MULTI = frozenset(
    {
        tasks.Task.MULTILABEL,
        tasks.Task.MULTIOUTPUT,
        tasks.Task.FORECAST,
    }
)
QUANTITIES = frozenset({tasks.Task.MULTIOUTPUT, tasks.Task.FORECAST})
"""Tasks whose targets are quantities, fitted by regressors."""


class Multitarget(models.Model):
    """Base: one estimator class per kind of target, fitted per column.

    A subclass declares `classifier` and `regressor` as class attributes.

    Attributes:
        classifier: Class fitted to each label (multi-label).
        regressor: Class fitted to each quantity (multi-output).
    """

    classifier: type | None = None
    regressor: type | None = None

    def build(
        self,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Wraps the per-target estimator for the task.

        Args:
            task: Resolved task type; multi-label builds the classifier class,
                any other task the regressor class.
            seed: Random seed, passed as `random_state` when the class takes it.
            params: Constructor overrides for the per-target estimator.

        Returns:
            An unfitted estimator that fits one clone per target column.
        """
        classify = task is tasks.Task.MULTILABEL
        kind = self.classifier if classify else self.regressor
        assert kind is not None  # noqa: S101 -- capability guard, unreachable  # nosec B101
        settings = dict(params or {})
        try:
            inner = kind(random_state=seed, **settings)
        except TypeError:
            # handled: documented: random_state passed only when class takes it
            logger.debug("%s takes no random_state; built unseeded", kind)
            inner = kind(**settings)
        return estimators.Panel(inner, classify=classify)


class Logistic(Multitarget):
    """Logistic regression for every label."""

    name = "multilabel_logistic"
    family = "linear"
    capabilities = models.Capabilities(
        tasks=frozenset({tasks.Task.MULTILABEL}), scaling=True, cost=2
    )
    space = search.Space(
        parameters=(search.Real(name="C", low=1e-3, high=100.0, log=True),)
    )

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """One regularised logistic regression per label.

        Args:
            task: Resolved task type.
            seed: Random seed.
            params: Search-space overrides.

        Returns:
            An unfitted estimator with one logistic regression per label.
        """
        return estimators.Panel(
            linear_model.LogisticRegression(
                max_iter=1000, random_state=seed, **dict(params or {})
            ),
            classify=True,
        )


class Ridge(Multitarget):
    """Ridge regression for every quantity."""

    name = "multioutput_ridge"
    family = "linear"
    capabilities = models.Capabilities(tasks=QUANTITIES, scaling=True, cost=1)
    space = search.Space(
        parameters=(search.Real(name="alpha", low=1e-3, high=100.0, log=True),)
    )

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,  # noqa: ARG002 -- required by Model.build
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """One ridge regression per quantity.

        Args:
            task: Resolved task type.
            seed: Random seed.
            params: Search-space overrides.

        Returns:
            An unfitted estimator with one ridge regression per quantity.
        """
        return estimators.Panel(
            linear_model.Ridge(**dict(params or {})), classify=False
        )


class Boosting(Multitarget):
    """Histogram gradient boosting for every label or quantity."""

    name = "multi_hist_gradient_boosting"
    family = "boosting"
    capabilities = models.Capabilities(
        tasks=MULTI, missing=True, cost=3, factor=3.0
    )
    classifier = ensemble.HistGradientBoostingClassifier
    regressor = ensemble.HistGradientBoostingRegressor
    space = search.Space(
        parameters=(
            search.Real(name="learning_rate", low=0.02, high=0.3, log=True),
            search.Integer(name="max_leaf_nodes", low=8, high=64),
        )
    )


class Forest(models.Model):
    """One random forest over all targets jointly."""

    name = "multi_random_forest"
    family = "tree"
    capabilities = models.Capabilities(tasks=MULTI, cost=3, factor=6.0)

    def build(
        self,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,  # noqa: ARG002 -- required by Model.build
    ) -> models.Estimator:
        """The forest for the task's kind of target.

        Args:
            task: Resolved task type; multi-label builds a classifier forest,
                any other task a regressor forest.
            seed: Random seed.
            params: Ignored.

        Returns:
            An unfitted forest that models all targets jointly.
        """
        return estimators.Ensemble.forest(task is tasks.Task.MULTILABEL, seed)


ADAPTERS: tuple[models.Model, ...] = (
    Logistic(),
    Ridge(),
    Boosting(),
    Forest(),
)
"""Multi-target adapter instances, in registration order."""
