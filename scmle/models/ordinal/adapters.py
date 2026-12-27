"""Ordinal model adapters: regressors wrapped with learned thresholds."""

from collections.abc import Mapping
import logging
import types
from typing import Any
from typing import cast

from sklearn import base
from sklearn import ensemble
from sklearn import linear_model

from scmle.contracts import models
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.models.ordinal import estimators
from scmle.models.sklearn import classical

logger = logging.getLogger(__name__)
ORDINAL = frozenset({tasks.Task.ORDINAL})
LEVELS = "levels"


class Ordinal(classical.Learner):
    """Wraps a scikit-learn regressor as an ordinal classifier.

    The pipeline passes the number of levels as the `levels` parameter, so a
    training fold missing the top level still yields a full probability row.
    """

    params: Mapping[str, Any] | None = types.MappingProxyType({LEVELS: 3})

    def build(
        self,
        task: tasks.Task,  # noqa: ARG002 -- required by Model.build
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Builds the thresholded regressor around the configured class.

        Args:
            task: Resolved task type; the inner regressor is always built as a
                regression.
            seed: Random seed.
            params: Search-space overrides for the regressor, plus the optional
                `levels` entry giving the number of ordered levels.

        Returns:
            An unfitted ordinal estimator wrapping the regressor.
        """
        settings = dict(params or {})
        levels = settings.pop(LEVELS, None)
        inner = super().build(tasks.Task.REGRESSION, seed, settings)
        return estimators.Threshold(
            cast("base.BaseEstimator", inner), levels, seed
        )


ORDINAL_RIDGE = Ordinal(
    name="ordinal_ridge",
    family="linear",
    capabilities=models.Capabilities(
        tasks=ORDINAL, scaling=True, cost=2, probabilities=True
    ),
    regressor=linear_model.Ridge,
    space=search.Space(
        parameters=(search.Real(name="alpha", low=1e-3, high=100.0, log=True),)
    ),
)

ORDINAL_FOREST = Ordinal(
    name="ordinal_random_forest",
    family="tree",
    capabilities=models.Capabilities(
        tasks=ORDINAL, cost=3, factor=6.0, probabilities=True
    ),
    regressor=ensemble.RandomForestRegressor,
    space=search.Space(
        parameters=(
            search.Integer(name="n_estimators", low=50, high=300),
            search.Integer(name="min_samples_leaf", low=1, high=20, log=True),
        )
    ),
)

ORDINAL_BOOSTING = Ordinal(
    name="ordinal_hist_gradient_boosting",
    family="boosting",
    capabilities=models.Capabilities(
        tasks=ORDINAL,
        missing=True,
        cost=3,
        factor=3.0,
        probabilities=True,
    ),
    regressor=ensemble.HistGradientBoostingRegressor,
    space=search.Space(
        parameters=(
            search.Real(name="learning_rate", low=0.02, high=0.3, log=True),
            search.Integer(name="max_leaf_nodes", low=8, high=64),
        )
    ),
)

ORDINAL_ADAPTERS: tuple[models.Model, ...] = (
    ORDINAL_RIDGE,
    ORDINAL_FOREST,
    ORDINAL_BOOSTING,
)
"""Ordinal adapter instances, in registration order."""
