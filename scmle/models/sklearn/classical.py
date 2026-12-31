"""Built-in scikit-learn model adapters.

Pattern: classes carry behaviour, instances carry data. `Learner` holds the
construction logic once and takes everything that merely describes a model
(name, family, capabilities, estimator classes, fixed parameters, search
space) as keyword arguments, so a model that only declares data is one
configured instance, such as `adapters.RIDGE`, not a subclass. A model
that really behaves differently stays a subclass that overrides a method
(`Svm` overrides `build`, `Histogram` overrides `nominals`) and is
configured the same way. Instances (`adapters`) are registered like any
adapter and must be treated as immutable. Adapters written as subclasses
that declare class attributes, including user adapters registered through
`custom.Registration.register`, keep working: `Learner` only sets an
attribute when it is given, so class-level declarations are left alone.
"""

from collections.abc import Mapping
import inspect
import logging
import math
import types
from typing import Any
from typing import ClassVar

import numpy
from sklearn import base
from sklearn import dummy
from sklearn import ensemble
from sklearn import svm

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.data.splitting import inner_cv
import scmle.models.multitarget.estimators
import scmle.models.ordinal.estimators
import scmle.models.ranking.estimators
import scmle.models.survival.estimators
import scmle.models.uplift.estimators
from scmle.runtime import budget

logger = logging.getLogger(__name__)
CLASSIFICATION = frozenset({tasks.Task.BINARY, tasks.Task.MULTICLASS})
REGRESSION_ONLY = frozenset({tasks.Task.REGRESSION})
ALL_TASKS = CLASSIFICATION | REGRESSION_ONLY
CALIBRATION_FOLDS = 3
NO_PARAMS: Mapping[str, Any] = types.MappingProxyType({})
# Boosting stops on a held-out tenth of the training rows (scikit-learn's own
# `validation_fraction`) after `PATIENCE` rounds without improvement, at most
# `ROUNDS` rounds. Patience 20 at learning rate 0.1 tolerates a plateau of
# two shrinkage-weighted trees' worth of loss; `ROUNDS` = 500 lets a 0.05
# rate reach the 100 rounds scikit-learn runs at 0.1, five times over.
ROUNDS = 500
PATIENCE = 20
HOLDOUT = 0.1
# The untuned learning rate. Smaller shrinkage generalises better when
# enough rounds are allowed (Friedman 2001, "Greedy function approximation",
# section 5); early stopping bounds the cost, and at 0.05 a fit needs about
# twice the 100 rounds scikit-learn's 0.1 runs, inside `ROUNDS`. The search
# still ranges over 0.02 to 0.3.
SHRINKAGE = 0.05
# A plain dict: trials receive the adapter pickled, and a mappingproxy is not.
STOPPING: Mapping[str, Any] = {
    "learning_rate": SHRINKAGE,
    "max_iter": ROUNDS,
    "early_stopping": True,
    "validation_fraction": HOLDOUT,
    "n_iter_no_change": PATIENCE,
}
# A stratified stopping split puts one row of each class on both sides, so
# the rarest class needs two rows; scikit-learn's stratified holdout also
# needs at least one row per class on each side in total, which `Boosted.admits`
# checks against `ceil(validation_fraction * rows)`.
STRATIFIED = 2
# The boosted classifier averages `MEMBERS` fits whose seeds, and so whose
# held-out stopping tenths, differ. With members' predictions of variance
# s^2 and correlation r, the average's variance is s^2 (r + (1 - r) / k):
# k = 4 removes 75 percent of the seed-dependent part, k = 8 only 12.5
# points more at twice the cost. Measured on the five binary validation
# tasks of `benchmarks.evidence.quality` (never the acceptance ones): one
# fit's test ROC AUC moves with the seed by sd 0.002 to 0.012, and the
# average of four beats the mean single fit on all five, by 0.001 to 0.016.
# Log loss is convex in the probabilities, so the average's log loss is never
# above its members' mean (Jensen's inequality).
MEMBERS = 4
# Only tables of at most `COMMITTEE_ROWS` training rows get a committee. The
# stopping tenth then holds at most 1,000 rows; the standard error of its
# mean loss shrinks as 1 / sqrt(rows), so above that the stopping point, and
# with it the seed's effect, is already settled to within about 3 percent
# of the per-row loss spread, while the `MEMBERS - 1` extra fits would
# cost time linear in the rows out of a fixed budget.
COMMITTEE_ROWS = 10_000
# Nor do tables whose fits are long. The extra fits cost time in proportion
# to rows x columns x class factor, not rows alone: on Bioresponse (about
# 2,000 fold rows x 1,776 columns) a committee of four made the default
# boosted trial four times a single fit. The `MEMBERS - 1` extra fits of
# the `budget.FOLDS` folds of one default trial, priced at the upper-bound
# rate `budget.Shape.grow`, may take at most `COMMITTEE_SECONDS`: a tenth
# of C4's 60 s budget, the share `budget` gives each elastic part (bootstrap,
# explanations, refit). That is 0.4 s per extra fit, 100,000 rows x
# columns x class factor; the four narrow binary validation tables the
# committee was measured on hold 12,000 to 30,000 per fold fit and keep it.
COMMITTEE_SECONDS = 6.0
# Seeds are drawn from NumPy's 32-bit seed range.
SEEDS = 2**32
# A committee's raw score is the log of its mean probabilities, each first
# raised to `FLOOR`, the smallest positive normal double: a probability that
# underflowed to zero then scores about -708 rather than minus infinity, and
# every probability a double can represent normally keeps its exact log.
FLOOR = float(numpy.finfo(numpy.float64).tiny)

# A binary problem has two class columns in predict_proba; its decision
# function is the single log-odds column, not one column per class.
BINARY = 2


class Learner(models.Model):
    """Adapter whose estimators are scikit-learn classes.

    Configure it with keyword arguments, or subclass it and declare the same
    names as class attributes. An argument left out keeps the class-level
    value, so both styles work.

    Attributes:
        classifier: Estimator class used for classification tasks.
        regressor: Estimator class used for regression tasks.
        fixed: Constructor parameters applied to every build.
    """

    classifier: type | None = None
    regressor: type | None = None
    fixed: Mapping[str, Any] = NO_PARAMS

    def __init__(
        self,
        *,
        name: str | None = None,
        family: str | None = None,
        capabilities: models.Capabilities | None = None,
        classifier: type | None = None,
        regressor: type | None = None,
        fixed: Mapping[str, Any] | None = None,
        space: search.Space | None = None,
        param: str | None = None,
    ) -> None:
        """Sets the declared data on this instance.

        Args:
            name: Unique registry name.
            family: Coarse family used for reporting.
            capabilities: Declared capabilities.
            classifier: Estimator class used for classification tasks.
            regressor: Estimator class used for regression tasks.
            fixed: Constructor parameters applied to every build.
            space: Tunable hyperparameters.
            param: Name of the estimator parameter that takes one monotonic
                sign per input column.
        """
        given: dict[str, Any] = {
            "name": name,
            "family": family,
            "capabilities": capabilities,
            "classifier": classifier,
            "regressor": regressor,
            "fixed": fixed,
            "space": space,
            "param": param,
        }
        for attribute, value in given.items():
            if value is not None:
                setattr(self, attribute, value)

    def build(
        self,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Instantiates the class matching `task`, seeding it if supported.

        Args:
            task: Resolved task type.
            seed: Random seed.
            params: Search-space overrides applied over `fixed`.

        Returns:
            An unfitted estimator.

        Raises:
            ConfigError: If the adapter declares no class for the task.
        """
        kind = self.classifier if task.classification else self.regressor
        if kind is None:
            logger.debug("%s declares no class for %s", self.name, task.value)
            raise errors.ConfigError(
                f"{self.name}: no estimator class for {task.value}"
            )
        kwargs: dict[str, Any] = {**self.fixed, **(params or {})}
        if "random_state" in inspect.signature(kind).parameters:
            kwargs["random_state"] = seed
        built: models.Estimator = kind(**kwargs)
        return built


class Baseline:
    """The baseline estimator of one task: a prior classifier or mean regressor.

    Tasks that need another baseline have a subclass that declares them in
    `served` and overrides `build`; each subclass registers itself under its
    tasks, so `Baseline.of` finds it.

    Attributes:
        served: The tasks a subclass builds the baseline for.
        registry: Every registered baseline class, keyed by task.
        task: The resolved task.
    """

    served: ClassVar[frozenset[tasks.Task]] = frozenset()
    registry: ClassVar[dict[tasks.Task, type["Baseline"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass under each task it serves.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for task in cls.served:
            Baseline.registry[task] = cls

    def __init__(self, task: tasks.Task) -> None:
        """Initializes the baseline.

        Args:
            task: The resolved task.
        """
        self.task = task

    @classmethod
    def of(cls, task: tasks.Task) -> "Baseline":
        """The baseline registered for `task`, else the prior or mean one.

        Args:
            task: The resolved task.

        Returns:
            The baseline for the task.
        """
        return cls.registry.get(task, Baseline)(task)

    def build(
        self,
        seed: int,  # noqa: ARG002 -- the ordinal baseline reads it
        params: Mapping[str, Any],  # noqa: ARG002 -- the ordinal baseline reads it
    ) -> models.Estimator:
        """A prior classifier or a mean regressor.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted baseline estimator.
        """
        baseline: models.Estimator = (
            dummy.DummyClassifier(strategy="prior")
            if self.task.classification
            else dummy.DummyRegressor(strategy="mean")
        )
        return baseline


class Lifetime(Baseline):
    """The survival baseline: the marginal survival curve."""

    served = frozenset({tasks.Task.SURVIVAL})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:  # noqa: ARG002 -- the ordinal baseline reads them
        """The marginal survival curve.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted marginal survival estimator.
        """
        return scmle.models.survival.estimators.Marginal()


class Effect(Baseline):
    """The uplift baseline: zero treatment effect."""

    served = frozenset({tasks.Task.UPLIFT})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:  # noqa: ARG002 -- the ordinal baseline reads them
        """A model of zero treatment effect.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted inert uplift estimator.
        """
        return scmle.models.uplift.estimators.Inert()


class Labels(Baseline):
    """The multilabel baseline: one prior classifier per label."""

    served = frozenset({tasks.Task.MULTILABEL})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:  # noqa: ARG002 -- the ordinal baseline reads them
        """A panel of prior classifiers.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted panel of one prior classifier per label.
        """
        return scmle.models.multitarget.estimators.Panel(
            dummy.DummyClassifier(strategy="prior"), classify=True
        )


class Targets(Baseline):
    """The multioutput and forecast baseline: one mean per target."""

    served = frozenset({tasks.Task.MULTIOUTPUT, tasks.Task.FORECAST})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:  # noqa: ARG002 -- the ordinal baseline reads them
        """A panel of mean regressors.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted panel of one mean regressor per target.
        """
        return scmle.models.multitarget.estimators.Panel(
            dummy.DummyRegressor(strategy="mean"), classify=False
        )


class Ranking(Baseline):
    """The ranking baseline: one constant score."""

    served = frozenset({tasks.Task.RANKING})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:  # noqa: ARG002 -- the ordinal baseline reads them
        """A constant ranking score.

        Args:
            seed: Random seed.
            params: Search-space parameters of the dummy adapter.

        Returns:
            An unfitted constant ranker.
        """
        return scmle.models.ranking.estimators.Constant()


class Levels(Baseline):
    """The ordinal baseline: a median regressor behind thresholds."""

    served = frozenset({tasks.Task.ORDINAL})

    def build(self, seed: int, params: Mapping[str, Any]) -> models.Estimator:
        """A median regressor behind learned thresholds.

        Args:
            seed: Seed of the cross-fitting that places the thresholds.
            params: Search-space parameters; only `levels`, the number of
                ordered levels, is read.

        Returns:
            An unfitted ordinal estimator.
        """
        return scmle.models.ordinal.estimators.Threshold(
            dummy.DummyRegressor(strategy="median"), params.get("levels"), seed
        )


class Dummy(models.Model):
    """Prior / mean predictor used as the mandatory baseline."""

    name = "dummy"
    family = "baseline"
    capabilities = models.Capabilities(
        tasks=ALL_TASKS | frozenset(Baseline.registry),
        sparse=True,
        missing=True,
    )

    def build(
        self,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Returns the `Baseline` of `task`.

        A prior classifier or a mean regressor, or the task's own baseline:
        a marginal curve for survival, zero effect for uplift, a constant
        score for ranking, per-target priors or means for multi-target tasks,
        and a median regressor behind thresholds for ordinal.

        Args:
            task: Resolved task type, which selects the baseline.
            seed: Random seed (used by the ordinal baseline).
            params: Only the `levels` entry is read, for ordinal tasks.

        Returns:
            An unfitted baseline estimator for the task.
        """
        return Baseline.of(task).build(seed, params or {})


class Boosted(ensemble.HistGradientBoostingClassifier):  # type: ignore[misc]  # scikit-learn ships no type information, so its base class is Any
    """Boosted classifier whose early stopping follows the rarest class.

    scikit-learn draws the stopping rows stratified and refuses a class with
    a single training row, or a holdout (or a remainder) with fewer rows
    than there are classes, which a small fold or learning-curve slice of a
    real table can hold: 30 rows of 4 classes hold out `ceil(0.1 * 30) = 3`.
    Such a fit runs all `max_iter` rounds instead (`admits`); the
    configured `early_stopping` is left as it was, and whether this fit
    was allowed to stop on held-out rows is recorded as `stopped_`.

    A fit that stops on held-out rows of a table of at most `COMMITTEE_ROWS`
    rows also fits `MEMBERS - 1` copies with other seeds, which hold out
    other rows, and predicts the mean of all of them (`MEMBERS`), when
    those extra fits are short (`convene`). Its raw score
    (`decision_function`) is the log of that mean, as log odds for two
    classes, so a scorer or calibrator that prefers raw scores ranks rows
    exactly as the shipped probabilities do.

    scikit-learn's fitted attributes (`n_iter_`, `train_score_`,
    `validation_score_`, `is_categorical_`) are the first fit's; each
    member's rounds are `rounds()`. Histogram boosting has no
    `feature_importances_`: the product's importances are permutation
    importances of the shipped predictions, so they are the committee's.

    Attributes:
        classes_: The class labels, in the order of the probabilities.
        stopped_: Whether the last fit was allowed to stop early.
        members_: The other fits of the committee; empty for a single fit.
    """

    classes_: numpy.ndarray
    stopped_: bool
    members_: list["Boosted"]

    def fit(  # pyright: ignore[reportIncompatibleMethodOverride]  # the base names these parameters X and y; scikit-learn passes them positionally
        self,
        features: Any,
        labels: Any,
        sample_weight: Any = None,
        **params: Any,
    ) -> "Boosted":
        """Fits this model and, on a small table, the rest of its committee.

        Args:
            features: Training features.
            labels: Training labels.
            sample_weight: Optional row weights.
            **params: Passed to scikit-learn's `fit`.

        Returns:
            This fitted classifier.
        """
        self.grow(features, labels, sample_weight, **params)
        self.members_ = []
        rows, columns = numpy.shape(features)[:2]
        size = self.convene(rows, columns, len(self.classes_))
        if not self.stopped_ or size == 1:
            return self
        for offset in range(1, size):
            member = base.clone(self)
            if not isinstance(member, Boosted):
                logger.error("a clone of a boosted fit is another class")
                raise errors.ScmleError("a committee member is not Boosted")
            seed = self.shift(self.random_state, offset)
            member.set_params(random_state=seed)
            member.grow(features, labels, sample_weight, **params)
            member.members_ = []
            self.members_.append(member)
        return self

    def committee(self) -> list["Boosted"]:
        """This fit and its other members.

        Returns:
            The fits whose predictions are averaged; a model pickled before
            committees existed is a committee of one.
        """
        return [self, *getattr(self, "members_", [])]

    def rounds(self) -> list[int]:
        """The boosting rounds each fit of the committee ran.

        Returns:
            `n_iter_` of each member, this fit's first.
        """
        return [int(m.n_iter_) for m in self.committee()]

    def estimate(self, features: Any) -> numpy.ndarray:
        """This fit's own class probabilities, without the other members.

        Args:
            features: Rows to predict.

        Returns:
            Array of shape (rows, classes) in `classes_` order.
        """
        return numpy.asarray(super().predict_proba(features))

    def predict_proba(self, features: Any) -> numpy.ndarray:  # pyright: ignore[reportIncompatibleMethodOverride]  # the base names this parameter X
        """The committee's mean class probabilities.

        Args:
            features: Rows to predict.

        Returns:
            Array of shape (rows, classes) in `classes_` order.
        """
        return numpy.mean([m.estimate(features) for m in self.committee()], 0)

    def predict(self, features: Any) -> numpy.ndarray:  # pyright: ignore[reportIncompatibleMethodOverride]  # the base names this parameter X
        """The class the committee finds most probable.

        Args:
            features: Rows to predict.

        Returns:
            One class label per row.
        """
        return numpy.asarray(
            self.classes_[self.predict_proba(features).argmax(axis=1)]
        )

    def decision_function(self, features: Any) -> numpy.ndarray:  # pyright: ignore[reportIncompatibleMethodOverride]  # the base names this parameter X
        """The committee's raw score, consistent with `predict_proba`.

        scikit-learn's ROC AUC and average precision scorers, and sigmoid
        calibration, read this score before the probabilities. A single fit
        keeps scikit-learn's own score.

        Args:
            features: Rows to score.

        Returns:
            For two classes, the log odds of the second class, one per row;
            otherwise the log of each class's mean probability, of shape
            (rows, classes), whose softmax is `predict_proba`.
        """
        if not getattr(self, "members_", []):
            return numpy.asarray(super().decision_function(features))
        logs = numpy.log(numpy.maximum(self.predict_proba(features), FLOOR))
        if logs.shape[1] == BINARY:
            return numpy.asarray(logs[:, 1] - logs[:, 0])
        return numpy.asarray(logs)

    def grow(
        self,
        features: Any,
        labels: Any,
        sample_weight: Any = None,
        **params: Any,
    ) -> None:
        """Fits one model, stopping early only when `admits` allows it.

        Args:
            features: Training features.
            labels: Training labels.
            sample_weight: Optional row weights.
            **params: Passed to scikit-learn's `fit`.
        """
        configured: Any = self.get_params()["early_stopping"]
        self.stopped_ = bool(configured) and self.admits(labels)
        if bool(configured) and not self.stopped_:
            logger.info(
                "boosting without early stopping: %d rows of %d classes "
                "cannot be split stratified at validation_fraction %s",
                len(labels),
                len(numpy.unique(numpy.asarray(labels))),
                self.validation_fraction,
            )
        if not self.stopped_:
            self.early_stopping = False
        try:
            super().fit(features, labels, sample_weight, **params)
        finally:
            self.early_stopping = configured

    def admits(self, labels: Any) -> bool:
        """Whether scikit-learn can draw a stratified stopping holdout.

        `train_test_split` holds out `ceil(validation_fraction * rows)` rows
        for a fractional size (the count itself for an integer), stratified
        by class, and refuses a holdout or a remainder smaller than the
        number of classes, or a class of fewer than `STRATIFIED` rows. With
        `validation_fraction` None scikit-learn stops on the training loss
        and draws no holdout, so only the class counts are checked.

        Args:
            labels: Training labels.

        Returns:
            True when the rarest class has at least `STRATIFIED` rows and
            both sides of the holdout have at least one row per class.
        """
        counts = numpy.unique(numpy.asarray(labels), return_counts=True)[1]
        classes = int(counts.size)
        rows = int(counts.sum())
        if int(numpy.min(counts)) < STRATIFIED:
            return False
        fraction = self.validation_fraction
        if fraction is None:
            return True
        if isinstance(fraction, float):
            held = math.ceil(fraction * rows)
        else:
            held = int(fraction)
        return held >= classes and rows - held >= classes

    @staticmethod
    def convene(rows: float, columns: int, classes: int) -> int:
        """The fits a default boosted classifier averages.

        Args:
            rows: The fit's training rows.
            columns: Feature columns.
            classes: Target classes.

        Returns:
            `MEMBERS` when the rows are at most `COMMITTEE_ROWS` and the extra
            fits of one trial (`MEMBERS - 1` per fold of `budget.FOLDS`, each
            `budget.Shape.grow`) take at most `COMMITTEE_SECONDS`; else 1.
        """
        shape = budget.Shape(rows=rows, columns=columns, classes=classes)
        extra = (MEMBERS - 1) * budget.FOLDS * shape.grow()
        if rows <= COMMITTEE_ROWS and extra <= COMMITTEE_SECONDS:
            return MEMBERS
        return 1

    @staticmethod
    def shift(state: Any, offset: int) -> Any:
        """The seed of a committee member.

        Args:
            state: The first fit's `random_state`: None, an integer or a NumPy
                `RandomState`.
            offset: The member's position in the committee, from 1.

        Returns:
            None for None (fresh randomness, as the first fit has); otherwise
            an integer seed, `offset` past an integer seed, modulo `SEEDS`.
        """
        if state is None:
            return None
        if isinstance(state, numpy.random.RandomState):
            return int(state.randint(SEEDS))
        return (int(state) + offset) % SEEDS


class Histogram(Learner):
    """Histogram-based gradient boosting, which takes native categoricals."""

    def nominals(self, indices: list[int]) -> dict[str, Any]:
        """Marks the integer-coded columns as categorical.

        Args:
            indices: Positions of the integer-coded categorical columns.

        Returns:
            Constructor parameters naming those columns, as
            `{"categorical_features": [...]}`.
        """
        return {"categorical_features": list(indices)}


class Svm(Learner):
    """Support vector machine with sigmoid-calibrated probabilities.

    scikit-learn deprecated `SVC(probability=True)` in 1.9; the supported
    equivalent is a cross-fitted `CalibratedClassifierCV(SVC(),
    ensemble=False)`, which is also considerably faster. `inner_cv.Calibrated`
    is that calibrator with its folds lowered for a rare class.
    """

    def build(
        self,
        task: tasks.Task,
        seed: int,
        params: Mapping[str, Any] | None = None,
    ) -> models.Estimator:
        """Builds an SVR, or a calibrated SVC for classification.

        Args:
            task: Resolved task type.
            seed: Random seed of the classifier.
            params: Search-space overrides for the SVC or SVR.

        Returns:
            An unfitted SVR for regression, or a sigmoid-calibrated SVC with
            cross-fitted calibration for classification.
        """
        kwargs: dict[str, Any] = dict(params or {})
        support: models.Estimator
        if not task.classification:
            support = svm.SVR(**kwargs)
        else:
            support = inner_cv.Calibrated(
                svm.SVC(random_state=seed, **kwargs),
                method="sigmoid",
                ensemble=False,  # pyright: ignore[reportArgumentType]  # sklearn infers str from its "auto" default; it also accepts a bool
                cv=CALIBRATION_FOLDS,
            )
        return support
