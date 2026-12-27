"""Self-training on unlabeled rows, kept only when it measurably helps.

A model fitted on the labeled rows labels the unlabeled rows it is confident
about; those rows join the next fit. Self-training can reinforce a model's own
mistakes, so the technique is judged the way every other strategy is: inside
each cross-validation fold, the augmented fit is scored on held-out labeled
rows against the plain fit, and it is used only when it wins on average.
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

import numpy
import pandas
from sklearn import base

if TYPE_CHECKING:
    from scmle.contracts import models

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE = 0.9
MIN_PSEUDO_ROWS = 20


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Labeller:
    """Labels the confident rows of an unlabeled pool with a fitted model.

    Attributes:
        unlabeled: Rows without a label.
        confidence: Smallest top-class probability that is trusted.
    """

    unlabeled: pandas.DataFrame
    confidence: float = DEFAULT_CONFIDENCE

    def assured(self, fitted: Any) -> tuple[pandas.DataFrame, pandas.Series]:
        """Selects the unlabeled rows the classifier labels confidently.

        Args:
            fitted: Fitted classifier with `predict_proba` and `classes_`.

        Returns:
            The trusted rows and the labels the model gave them.
        """
        unlabeled = self.unlabeled
        if unlabeled.empty:
            return unlabeled, pandas.Series(dtype=object)
        probabilities = numpy.asarray(fitted.predict_proba(unlabeled))
        top = probabilities.argmax(axis=1)
        keep = probabilities.max(axis=1) >= self.confidence
        classes = numpy.asarray(fitted.classes_)
        return unlabeled[keep], pandas.Series(
            classes[top[keep]], index=unlabeled.index[keep]
        )

    def selftrain(
        self, plain: Any, features: pandas.DataFrame, target: pandas.Series
    ) -> tuple[Any, int]:
        """Labels confident rows with a fitted model, then refits on both.

        Args:
            plain: Classifier already fitted on `features` and `target`.
            features: Labeled training features.
            target: Their labels.

        Returns:
            A fresh fit on labeled plus pseudo-labeled rows and the number of
            pseudo-labeled rows (`plain` itself when too few qualified).
        """
        rows, labels = self.assured(plain)
        if len(rows) < MIN_PSEUDO_ROWS:
            logger.debug(
                "self-training skipped: %d confident rows, %d needed",
                len(rows),
                MIN_PSEUDO_ROWS,
            )
            return plain, 0
        both = pandas.concat([features, rows], ignore_index=True)
        labelled = pandas.concat(
            [target.reset_index(drop=True), labels.reset_index(drop=True)],
            ignore_index=True,
        )
        refit = cast("models.Estimator", base.clone(plain)).fit(both, labelled)
        return refit, len(rows)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """What cross-validation said about self-training.

    Attributes:
        gain: Mean held-out score change from adding pseudo-labels, in the
            scorer's larger-is-better orientation.
        folds: Number of folds judged.
        pseudo: Average pseudo-labeled rows added per fold.
        accepted: Whether self-training will be used.
    """

    gain: float
    folds: int
    pseudo: float
    accepted: bool

    def encode(self) -> dict[str, Any]:
        """Converts the outcome to a JSON-ready record.

        Returns:
            A dictionary with one entry per attribute.
        """
        return dataclasses.asdict(self)

    @classmethod
    def judge(
        cls,
        template: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
        folds: Sequence[tuple[Sequence[int], Sequence[int]]],
        labeller: Labeller,
        scorer: Callable[..., float],
        stop: Callable[[], bool] = lambda: False,
    ) -> "Outcome | None":
        """Compares plain and self-trained fits on held-out labeled rows.

        Args:
            template: Unfitted classifier, cloned for every fit.
            features: Labeled features.
            target: Labels of `features`.
            folds: (fit positions, held-out positions) pairs into `features`.
            labeller: The unlabeled rows and the trusted confidence.
            scorer: Called as `scorer(fitted, features, target)`; larger is
                better.
            stop: Polled before each fold; True abandons the judgement.

        Returns:
            The outcome, or None when time ran out or no fold had enough
            confident rows to add.
        """
        gains: list[float] = []
        added: list[int] = []
        for fitting, evaluating in folds:
            if stop():
                logger.info("self-training judgement abandoned: time ran out")
                return None
            fit = numpy.asarray(fitting)
            held = numpy.asarray(evaluating)
            plain = cast("models.Estimator", base.clone(template)).fit(
                features.iloc[fit], target.iloc[fit]
            )
            augmented, count = labeller.selftrain(
                plain, features.iloc[fit], target.iloc[fit]
            )
            if count == 0:
                continue
            gains.append(
                float(scorer(augmented, features.iloc[held], target.iloc[held]))
                - float(scorer(plain, features.iloc[held], target.iloc[held]))
            )
            added.append(count)
        if not gains:
            logger.info("self-training not judged: no fold had enough rows")
            return None
        gain = float(numpy.mean(gains))
        outcome = cls(
            gain=gain,
            folds=len(gains),
            pseudo=float(numpy.mean(added)),
            accepted=gain > 0,
        )
        logger.info(
            "self-training %s: mean gain %.4f over %d folds",
            "accepted" if outcome.accepted else "rejected",
            gain,
            outcome.folds,
        )
        return outcome
