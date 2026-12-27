"""Early stopping for boosting libraries, with an internal holdout.

Boosting adds trees until told to stop; without a stopping rule it keeps
fitting noise (over-training). The libraries stop on a validation set they
are handed at fit time, which a scikit-learn pipeline cannot route, so this
wrapper carves the holdout out of the training rows it receives and wires
the right stopping arguments for each library.
"""

import inspect
import logging
from typing import Any
from typing import cast
from typing import ClassVar
from typing import Self

import numpy
from sklearn import base
from sklearn import model_selection
from sklearn import preprocessing

from scmle.contracts import errors

logger = logging.getLogger(__name__)

DEFAULT_ROUNDS = 25
DEFAULT_FRACTION = 0.15
MIN_ROWS = 60
# A classifier's holdout is stratified by hand: each class gives its own
# share of rows, `fraction` of its count rounded to the nearest row, and at
# most all but one of them. Rounding keeps the holdout at `fraction` of the
# rows to within half a row per class; the cap leaves every class at least
# one training row, so the booster learns every class the cross-validation
# scorer expects whatever the fraction (a one-row class gives none, and
# sklearn's stratified split, which needs at least as many held rows as
# classes, cannot fail on a table of many small classes).


class Stopper:
    """Wires one library's early-stopping arguments into its `fit`.

    The base class serves CatBoost and any library that takes
    `early_stopping_rounds` as a parameter and a bare `(features, target)`
    evaluation set; each subclass names its package and overrides `arm`.

    Attributes:
        kinds: Subclass per top-level package, filled at class creation.
        package: Top-level package the subclass serves.
        rounds: Rounds without improvement before stopping.
    """

    kinds: ClassVar[dict[str, type["Stopper"]]] = {}
    package: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass under its package.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Stopper.kinds[cls.package] = cls

    def __init__(self, rounds: int) -> None:
        """Stores the stopping patience.

        Args:
            rounds: Rounds without improvement before stopping.
        """
        self.rounds = rounds

    @classmethod
    def of(cls, package: str, rounds: int) -> "Stopper":
        """Picks the stopper of a library.

        Args:
            package: Top-level package of the estimator.
            rounds: Rounds without improvement before stopping.

        Returns:
            The stopper registered for `package`, or the base stopper when
            none is registered.
        """
        return cls.kinds.get(package, Stopper)(rounds)

    def arm(
        self, estimator: Any, validation: tuple[Any, Any]
    ) -> dict[str, Any]:
        """Sets the patience on the estimator and builds its `fit` arguments.

        Args:
            estimator: Cloned estimator about to be fitted.
            validation: Held-out features and target.

        Returns:
            Keyword arguments for the library's `fit`.
        """
        estimator.set_params(early_stopping_rounds=self.rounds)
        return {"eval_set": validation}


class Lightgbm(Stopper):
    """LightGBM, which stops through a callback."""

    package = "lightgbm"

    def arm(
        self, estimator: Any, validation: tuple[Any, Any]
    ) -> dict[str, Any]:
        """Builds the evaluation set and the stopping callback.

        Args:
            estimator: Cloned estimator about to be fitted.
            validation: Held-out features and target.

        Returns:
            Keyword arguments for `fit`: the evaluation set, as `eval_X` and
            `eval_y` where the installed version takes them and as
            `eval_set` otherwise, plus the stopping callback.
        """
        import lightgbm  # noqa: PLC0415 -- optional dependency  # pyright: ignore[reportMissingImports]  # optional extra, imported lazily and guarded; not installed in the type-check environment

        stopper = [lightgbm.early_stopping(self.rounds, verbose=False)]
        if "eval_X" in inspect.signature(estimator.fit).parameters:
            return {
                "eval_X": validation[0],
                "eval_y": validation[1],
                "callbacks": stopper,
            }
        return {"eval_set": [validation], "callbacks": stopper}


class Xgboost(Stopper):
    """XGBoost, which takes the patience as a parameter."""

    package = "xgboost"

    def arm(
        self, estimator: Any, validation: tuple[Any, Any]
    ) -> dict[str, Any]:
        """Sets the patience and builds a quiet evaluation set.

        Args:
            estimator: Cloned estimator about to be fitted.
            validation: Held-out features and target.

        Returns:
            Keyword arguments for `fit`: the evaluation set and
            `verbose=False`.
        """
        estimator.set_params(early_stopping_rounds=self.rounds)
        return {"eval_set": [validation], "verbose": False}


class Holdout(base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """Stops boosting when a held-out slice stops improving.

    Attributes:
        estimator: Unfitted LightGBM, XGBoost or CatBoost estimator.
        rounds: Rounds without improvement before stopping.
        fraction: Share of the training rows held out for stopping.
        random_state: Seed of the holdout split.
        best_iteration_: Boosting rounds kept, set by fit. None when the
            data was too small to hold anything out (fewer than `MIN_ROWS`
            rows) or the library does not report it.
    """

    def __init__(
        self,
        estimator: base.BaseEstimator,
        rounds: int = DEFAULT_ROUNDS,
        fraction: float = DEFAULT_FRACTION,
        random_state: int = 0,
    ) -> None:
        """Stores the wrapped estimator and the stopping rule.

        Args:
            estimator: Unfitted LightGBM, XGBoost or CatBoost estimator.
            rounds: Rounds without improvement before stopping.
            fraction: Share of the training rows held out for stopping.
            random_state: Seed of the holdout split.
        """
        self.estimator = estimator
        self.rounds = rounds
        self.fraction = fraction
        self.random_state = random_state

    @property
    def library(self) -> str:
        """Top-level package of the wrapped estimator."""
        return type(self.estimator).__module__.split(".")[0]

    @classmethod
    def wrap(
        cls,
        estimator: base.BaseEstimator,
        rounds: int = DEFAULT_ROUNDS,
        seed: int = 0,
    ) -> "Holdout":
        """Wraps an estimator in the early-stopping wrapper of its kind.

        Args:
            estimator: Unfitted boosting classifier or regressor.
            rounds: Rounds without improvement before stopping.
            seed: Seed of the holdout split.

        Returns:
            A classifier or regressor wrapper, so scikit-learn scorers treat
            it as the right kind of estimator.
        """
        kind = Classifier if base.is_classifier(estimator) else Regressor
        return kind(estimator, rounds, random_state=seed)

    def fit(self, features: Any, target: Any, **fit_params: Any) -> Self:
        """Fits with early stopping on an internal holdout.

        Args:
            features: Training matrix.
            target: Training labels or values.
            **fit_params: Extra arguments for the wrapped `fit`.

        Returns:
            The fitted wrapper.
        """
        self.estimator_ = cast("Any", base.clone(self.estimator))
        self.best_iteration_: int | None = None
        target = self.encode(target)
        if len(target) < MIN_ROWS:
            logger.debug(
                "early stopping skipped: %d rows, below %d",
                len(target),
                MIN_ROWS,
            )
            self.estimator_.fit(features, target, **fit_params)
            return self
        train, held = self.carve(numpy.asarray(target))
        if not len(held):
            logger.debug("early stopping skipped: no class can spare a row")
            self.estimator_.fit(features, target, **fit_params)
            return self
        validation = (self.take(features, held), numpy.asarray(target)[held])
        arguments = Stopper.of(self.library, self.rounds).arm(
            self.estimator_, validation
        )
        self.estimator_.fit(
            self.take(features, train),
            numpy.asarray(target)[train],
            **arguments,
            **fit_params,
        )
        self.best_iteration_ = self.recall()
        return self

    def encode(self, target: Any) -> Any:
        """Returns the target the wrapped estimator is fitted on.

        Args:
            target: Training labels or values.

        Returns:
            The target unchanged; a classifier overrides this to encode its
            labels.
        """
        return target

    def carve(
        self, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Splits the rows into training and the stopping holdout.

        Args:
            target: Encoded training labels or values.

        Returns:
            Integer positions of the training rows and of the held-out rows.

        Raises:
            InputError: If `fraction` is not strictly between 0 and 1.
        """
        if not 0 < self.fraction < 1:
            logger.debug("refused holdout fraction %s", self.fraction)
            raise errors.InputError(
                "the early-stopping holdout fraction must lie in (0, 1)",
                {"fraction": self.fraction},
            )
        return self.draw(target)

    def draw(
        self, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Draws a random holdout of `fraction` of the rows.

        Args:
            target: Training values.

        Returns:
            Integer positions of the training rows and of the held-out rows.
        """
        return cast(
            "tuple[numpy.ndarray, numpy.ndarray]",
            model_selection.train_test_split(
                numpy.arange(len(target)),
                test_size=self.fraction,
                random_state=self.random_state,
            ),
        )

    @staticmethod
    def take(features: Any, rows: numpy.ndarray) -> Any:
        """Selects rows of a sparse or dense matrix or a frame.

        Args:
            features: Sparse matrix, dense matrix or pandas frame.
            rows: Integer positions of the rows to keep.

        Returns:
            The selected rows, as a sparse matrix or frame when `features` is
            one and as a numpy array otherwise.
        """
        if hasattr(features, "tocsr"):
            return features[rows]
        if hasattr(features, "iloc"):
            return features.iloc[rows]
        return numpy.asarray(features)[rows]

    def recall(self) -> int | None:
        """Rounds the library kept, if it reports them.

        Returns:
            The best iteration read from `best_iteration_`, `best_iteration`
            or `get_best_iteration()` of the fitted estimator, or None when
            none of them is available.
        """
        for name in ("best_iteration_", "best_iteration"):
            value = getattr(self.estimator_, name, None)
            if isinstance(value, int | numpy.integer):
                return int(value)
        getter = getattr(self.estimator_, "get_best_iteration", None)
        return int(cast("int", getter())) if callable(getter) else None

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts with the stopped model.

        Args:
            features: Matrix to predict for.

        Returns:
            One prediction per row.
        """
        return numpy.asarray(self.estimator_.predict(features))


class Classifier(base.ClassifierMixin, Holdout):  # type: ignore[misc]  # scikit-learn ships no type information
    """Early-stopped boosting classifier.

    Attributes:
        encoder_: Label encoder fitted by `fit`, mapping the original labels
            to 0..K-1 for the library.
    """

    @property
    def classes_(self) -> numpy.ndarray:
        """Class labels of the fitted model."""
        return numpy.asarray(self.encoder_.classes_)

    def encode(self, target: Any) -> Any:
        """Fits the label encoder and encodes the labels.

        Args:
            target: Training labels.

        Returns:
            The labels as integers 0..K-1.
        """
        self.encoder_ = preprocessing.LabelEncoder().fit(target)
        return self.encoder_.transform(target)

    def draw(
        self, target: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Draws a holdout stratified on the classes.

        Each class gives `fraction` of its rows, rounded to the nearest row,
        and never its last row, so no class is lost to the holdout.

        Args:
            target: Encoded training labels.

        Returns:
            Integer positions of the training rows and of the held-out rows;
            no held-out rows when every class is too small to give one.
        """
        rows = numpy.arange(len(target))
        generator = numpy.random.default_rng(self.random_state)
        members, counts = numpy.unique(
            target, return_inverse=True, return_counts=True
        )[1:]
        quotas = numpy.minimum(
            numpy.floor(counts * self.fraction + 0.5).astype(int), counts - 1
        )
        order = numpy.lexsort((generator.random(len(target)), members))
        starts = numpy.concatenate([[0], numpy.cumsum(counts)[:-1]])
        rank = numpy.empty(len(target), dtype=int)
        rank[order] = rows - starts[members[order]]
        chosen = rank < quotas[members]
        return rows[~chosen], rows[chosen]

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts with the stopped model, in the original labels.

        Args:
            features: Matrix to predict for.

        Returns:
            One class label per row, in the original labels.
        """
        decoded: numpy.ndarray = self.encoder_.inverse_transform(
            super().predict(features).astype(int)
        )
        return decoded

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Class probabilities of the stopped model.

        Args:
            features: Matrix to predict for.

        Returns:
            Array of shape `(n_rows, n_classes)`, columns in `classes_` order.
        """
        return numpy.asarray(self.estimator_.predict_proba(features))


class Regressor(base.RegressorMixin, Holdout):  # type: ignore[misc]  # scikit-learn ships no type information
    """Early-stopped boosting regressor."""
