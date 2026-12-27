"""Would more data help? A learning curve for the selected candidate.

The candidate is fitted on growing fractions of one cross-validation fold's
training rows and scored on that fold's held-out rows. If the score is still
climbing when the data runs out, collecting more rows is likely to pay; if it
has flattened, effort is better spent on features or on a different model.

On a classification table a short slice can miss classes the held-out rows
contain, and the held-out rows can miss classes the slice saw. Every point is
therefore scored against the full class set of the fold: the model's
probability columns are padded to that set and probability scorers are given
it as `labels`, so the scores of all points share one support.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import inspect
from typing import Any
from typing import cast
from typing import ClassVar
from typing import TYPE_CHECKING

import numpy
import pandas
from sklearn import base
from sklearn import metrics

from scmle.contracts import errors
from scmle.contracts import records

if TYPE_CHECKING:
    from scmle.contracts import models

FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
MIN_POINTS = 3
MAX_CLASSES = 20
MIN_TRAIN_ROWS = 100
CLIMBING_SHARE = 0.25
FLAT_TOLERANCE = 0.002


@dataclasses.dataclass(frozen=True)
class Curve:
    """Scores at growing training sizes.

    Attributes:
        sizes: Training rows used at each point.
        scores: Held-out score at each point, in the metric's own units
            (so lower is better when the metric is).
        verdict: `more data likely helps`, `plateau` or `unclear`.
        last_gain: Change in score over the last step, in the metric's own
            units (negative when a lower-is-better metric improved).
        total_gain: Change in score from the first point to the last, in the
            same units.
        migrations: The written layout's version steps, oldest first;
            version 2 writes the two gains as `gains.{last, total}`.
    """

    migrations: ClassVar[tuple[records.Migration, ...]] = (
        records.Nested(
            {}, groups={"gains": {"last_gain": "last", "total_gain": "total"}}
        ),
    )

    sizes: tuple[int, ...]
    scores: tuple[float, ...]
    verdict: str
    last_gain: float
    total_gain: float

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A mapping of every field of the curve, in the current layout.
        """
        record = dataclasses.asdict(self)
        record["sizes"] = list(self.sizes)
        record["scores"] = list(self.scores)
        return records.History(self.migrations).upgrade(record, records.ORIGIN)


class Padded(base.ClassifierMixin, base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information
    """A fitted classifier answering for a wider class set than it saw.

    Attributes:
        estimator: The fitted classifier.
        classes: Sorted full class set; a superset of `estimator.classes_`.
    """

    def __init__(self, estimator: Any, classes: numpy.ndarray) -> None:
        """Stores the fitted classifier and the full class set.

        Args:
            estimator: The fitted classifier.
            classes: Sorted full class set.
        """
        self.estimator = estimator
        self.classes = classes

    @property
    def classes_(self) -> numpy.ndarray:
        """The full class set, the order of the probability columns."""
        return numpy.asarray(self.classes)

    def predict(self, features: Any) -> numpy.ndarray:
        """Predicts with the wrapped classifier.

        Args:
            features: Matrix to predict for.

        Returns:
            One class label per row.
        """
        return numpy.asarray(self.estimator.predict(features))

    def predict_proba(self, features: Any) -> numpy.ndarray:
        """Class probabilities over the full class set.

        Args:
            features: Matrix to predict for.

        Returns:
            Array of shape `(n_rows, len(classes))`; a class the classifier
            never saw has probability zero.

        Raises:
            InputError: If the classifier knows a class outside `classes`.
        """
        known = numpy.asarray(self.estimator.classes_)
        full = self.classes_
        columns = numpy.searchsorted(full, known).clip(0, len(full) - 1)
        if not numpy.array_equal(full[columns], known):
            raise errors.InputError(
                "the classifier knows classes outside the full class set",
                {"classes": [str(c) for c in numpy.setdiff1d(known, full)]},
            )
        partial = numpy.asarray(self.estimator.predict_proba(features))
        padded = numpy.zeros((len(partial), len(full)))
        padded[:, columns] = partial
        return padded


def relabel(scorer: Any, classes: numpy.ndarray) -> Any:
    """Binds a probability scorer to the full class set.

    Label scorers (`predict`) are returned unchanged: their metrics need no
    column alignment, and binding `labels` would change how a macro average
    counts classes absent from both the truth and the predictions.

    Args:
        scorer: scikit-learn scorer, or any callable scorer.
        classes: Sorted full class set.

    Returns:
        A scorer passing `labels=classes` to its metric when the metric reads
        probability or decision columns and takes `labels`; otherwise the
        scorer itself.
    """
    function = getattr(scorer, "_score_func", None)
    method = getattr(scorer, "_response_method", "predict")
    if function is None or method == "predict":
        return scorer
    if "labels" not in inspect.signature(function).parameters:
        return scorer
    return metrics.make_scorer(
        function,
        greater_is_better=getattr(scorer, "_sign", 1) > 0,
        response_method=method,
        **{**getattr(scorer, "_kwargs", {}), "labels": list(classes)},
    )


def reads(scorer: Any) -> tuple[str, ...]:
    """Returns the estimator methods a scorer reads, in preference order.

    Args:
        scorer: scikit-learn scorer, or any callable scorer.

    Returns:
        The scorer's response methods; `("predict_proba", "predict")` for a
        callable that does not name them, which a padded model answers.
    """
    method = getattr(scorer, "_response_method", None)
    if method is None:
        return ("predict_proba", "predict")
    return (method,) if isinstance(method, str) else tuple(method)


def adapt(fitted: Any, classes: numpy.ndarray, scorer: Any) -> Any:
    """Fits a fitted classifier to what a scorer reads over a class set.

    Args:
        fitted: Fitted classifier.
        classes: Sorted full class set.
        scorer: The scorer that will read the classifier.

    Returns:
        The classifier itself when it knows every class or the scorer reads
        labels; a `Padded` wrapper when the scorer reads probabilities; None
        when the scorer reads decision scores only, which have no neutral
        value for a class the classifier never saw.
    """
    known = getattr(fitted, "classes_", classes)
    if numpy.array_equal(numpy.asarray(known), classes):
        return fitted
    methods = reads(scorer)
    if "predict_proba" in methods and hasattr(fitted, "predict_proba"):
        return Padded(fitted, classes)
    if "predict" in methods:
        return fitted
    return None


def judge(scores: Sequence[float]) -> tuple[str, float, float]:
    """Classifies a curve from its scores (larger is better).

    The curve is climbing when the last step still earns a meaningful share
    of what the whole curve earned per step (and is positive). The verdict is
    unclear when the whole curve lost more than `FLAT_TOLERANCE`, and a
    plateau when it moved by no more than that or when the last step earned
    too little.

    Args:
        scores: Held-out scores at increasing training sizes, at least two,
            larger is better.

    Returns:
        The verdict (`more data likely helps`, `plateau` or `unclear`), the
        gain of the last step and the gain of the whole curve.
    """
    total = float(scores[-1] - scores[0])
    last = float(scores[-1] - scores[-2])
    if total < -FLAT_TOLERANCE:
        return "unclear", last, total
    if total <= FLAT_TOLERANCE:
        return "plateau", last, total
    average_step = total / (len(scores) - 1)
    if last > CLIMBING_SHARE * average_step and last > 0:
        return "more data likely helps", last, total
    return "plateau", last, total


def compute(
    candidate: Any,
    features: pandas.DataFrame,
    target: pandas.Series,
    fit_positions: Sequence[int],
    evaluate_positions: Sequence[int],
    scorer: Callable[..., float],
    greater_is_better: bool,
    should_stop: Callable[[], bool] = lambda: False,
) -> Curve | None:
    """Fits the candidate on growing slices of one fold's training rows.

    Args:
        candidate: Unfitted candidate pipeline.
        features: Development features.
        target: Development labels.
        fit_positions: Training positions of one fold.
        evaluate_positions: Held-out positions of that fold.
        scorer: scikit-learn scorer (sign-adjusted, larger is better).
        greater_is_better: The metric's orientation, to report natural units.
        should_stop: Called before each fit; True abandons the curve.

    Returns:
        The curve, with scores in the metric's own units; None when fewer
        than `MIN_TRAIN_ROWS` training rows are given, `should_stop` returned
        True, or fewer than `MIN_POINTS` fractions yielded a fit (a prefix
        that misses classes is skipped, and so is a point whose score is not
        finite, such as a one-vs-rest AUC over a class the held-out rows
        lack). A classifier is scored against the
        class set of the fold's training and held-out rows together; a fit
        that missed some of those classes has its probabilities padded, and
        is skipped when the scorer reads decision scores only.
    """
    fit = numpy.asarray(fit_positions)
    if len(fit) < MIN_TRAIN_ROWS:
        return None
    held = numpy.asarray(evaluate_positions)
    sizes, scores = [], []
    classes = None
    if base.is_classifier(candidate):
        classes = numpy.unique(
            target.iloc[numpy.concatenate([fit, held])].to_numpy()
        )
        scorer = relabel(scorer, classes)
    distinct = target.iloc[fit].nunique()
    needed = distinct if distinct <= MAX_CLASSES else 2
    for fraction in FRACTIONS:
        if should_stop():
            return None
        used = fit[: max(int(len(fit) * fraction), 2)]
        if target.iloc[used].nunique() < needed:
            continue  # An ordered prefix can miss classes.
        fitted: Any = cast("models.Estimator", base.clone(candidate)).fit(
            features.iloc[used], target.iloc[used]
        )
        if classes is not None:
            fitted = adapt(fitted, classes, scorer)
        if fitted is None:
            continue  # Undefined: decision scores of a class never seen.
        score = float(scorer(fitted, features.iloc[held], target.iloc[held]))
        if not numpy.isfinite(score):
            continue  # Undefined, e.g. one-vs-rest AUC of an absent class.
        scores.append(score)
        sizes.append(len(used))
    if len(scores) < MIN_POINTS:
        return None
    verdict, last, total = judge(scores)
    sign = 1.0 if greater_is_better else -1.0
    return Curve(
        tuple(sizes),
        tuple(sign * s for s in scores),
        verdict,
        sign * last,
        sign * total,
    )
