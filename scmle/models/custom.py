"""Register any scikit-learn-compatible estimator as a model family.

`Registration.register` builds an adapter around estimator classes, runs
the shared conformance suite on it, and adds it to the models every later
project considers; `plugins.REGISTRY.withdraw` removes it again. The classes
must be importable by reference (defined at module level), because trial
processes receive the adapter by pickle.
"""

import dataclasses
import logging
from typing import Any

from sklearn import base

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.models import conformance
from scmle.models.sklearn import classical
from scmle.runtime import plugins

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Registration:
    """Everything needed to rebuild a registered estimator's adapter.

    Attributes:
        name: Registry name.
        classifier: Classifier class (unfitted, default-constructible), if
            the model does classification.
        regressor: Regressor class, if the model does regression.
        space: Tunable hyperparameters, if any.
        family: Coarse family for reports.
        scaling: Benefits from standardized inputs.
        missing: Handles missing values natively.
        sparse: Accepts sparse matrices.
        cost: Relative training cost from 1 (cheap) to 5.
    """

    name: str
    classifier: type[base.BaseEstimator] | None = None
    regressor: type[base.BaseEstimator] | None = None
    space: search.Space | None = None
    family: str = "custom"
    scaling: bool = False
    missing: bool = False
    sparse: bool = False
    cost: int = 3

    def adapter(self) -> models.Model:
        """Creates the adapter for this registration (also how it unpickles).

        Returns:
            A new adapter whose capabilities follow this registration:
            classification tasks if a classifier class is given, regression
            if a regressor class is given, and probabilities if the
            classifier has `predict_proba`.
        """
        supported: frozenset[tasks.Task] = frozenset()
        if self.classifier is not None:
            supported |= classical.CLASSIFICATION
        if self.regressor is not None:
            supported |= classical.REGRESSION_ONLY
        probabilities = self.classifier is not None and hasattr(
            self.classifier, "predict_proba"
        )
        members: dict[str, Any] = {
            "name": self.name,
            "family": self.family,
            "classifier": self.classifier,
            "regressor": self.regressor,
            "space": self.space,
            "capabilities": models.Capabilities(
                tasks=supported,
                probabilities=probabilities,
                scaling=self.scaling,
                missing=self.missing,
                sparse=self.sparse,
                cost=self.cost,
            ),
            "spec": self,
            "__reduce__": lambda learner: (
                Registration.adapter,
                (learner.spec,),
            ),
        }
        kind = type("Custom", (classical.Learner,), members)
        learner: models.Model = kind()
        return learner

    def register(self, replace: bool = False) -> models.Model:
        """Makes the estimator a candidate in every later project.

        Args:
            replace: Allow re-registering a name you registered before.

        Returns:
            The registered adapter.

        Raises:
            ConfigError: If neither class is given, the name belongs to a
                built-in model or an earlier registration, or the adapter
                fails the conformance suite (the message names the failed
                check).
        """
        from scmle.models import registry  # noqa: PLC0415 -- circular: registry imports this module

        if self.classifier is None and self.regressor is None:
            logger.debug("model %s names no estimator class", self.name)
            raise errors.ConfigError(
                f"{self.name}: give a classifier class, a regressor class, "
                "or both"
            )
        if self.name in registry.Catalog.inventory():
            logger.debug("model %s takes a built-in name", self.name)
            raise errors.ConfigError(f"'{self.name}' is a built-in model name")
        shelf = plugins.REGISTRY.entries(plugins.Kind.ESTIMATORS)
        if self.name in shelf and not replace:
            logger.debug("model %s is already registered", self.name)
            raise errors.ConfigError(
                f"model '{self.name}' is already registered"
            )
        adapter = self.adapter()
        conformance.Audit(adapter).comply()
        plugins.REGISTRY.enrol(  # Authoritative, atomic check.
            plugins.Kind.ESTIMATORS, adapter.name, adapter, replace
        )
        logger.info("registered model %s", adapter.name)
        return adapter
