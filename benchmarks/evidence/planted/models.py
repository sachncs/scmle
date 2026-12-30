"""Planted defects that live in a model or an explainer, not in the data.

`Sharpened` makes a fitted classifier overconfident by a stated factor on
its log-odds; `Blend` is an explainer that mixes a stated share of
model-independent attribution into TreeSHAP's, so a randomized twin of
the model keeps (part of) the same attributions. Both keep everything else
of what they wrap, so the clean twin is the same object at the null value.
"""

import dataclasses
import logging
from typing import Any

import numpy
import pandas
from scipy import special

from scmle.contracts import tasks
from scmle.explainability import shapley

logger = logging.getLogger(__name__)

# Probabilities are clipped this far from 0 and 1 before the log-odds, so a
# base model that is certain stays finite after sharpening.
CLIP = 1e-9


class Sharpened:
    """A fitted binary classifier whose log-odds are multiplied by `power`.

    The scores rank rows as the base model does (the labels are unchanged)
    but are overconfident when `power` is above 1: a planted
    miscalibration whose size `power` fixes.

    Attributes:
        base: The fitted binary classifier.
        power: Multiplier on the log-odds; 1 leaves the model as it is.
        classes_: The base model's classes.
    """

    def __init__(self, base: Any, power: float) -> None:
        """Wraps a fitted binary classifier.

        Args:
            base: The fitted classifier.
            power: Multiplier on its log-odds.
        """
        self.base = base
        self.power = power
        self.classes_ = base.classes_

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The sharpened class probabilities.

        Args:
            features: Rows to score.

        Returns:
            One row per input row, columns in `classes_` order.
        """
        positive = self.base.predict_proba(features)[:, 1]
        sharp = Sharpened.sharpen(positive, self.power)
        return numpy.column_stack([1 - sharp, sharp])

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The base model's labels (sharpening keeps the order).

        Args:
            features: Rows to score.

        Returns:
            The predicted class of each row.
        """
        return self.base.predict(features)

    @staticmethod
    def sharpen(positive: numpy.ndarray, power: float) -> numpy.ndarray:
        """Multiplies the log-odds of some probabilities.

        Args:
            positive: Probabilities of the positive class.
            power: Multiplier on the log-odds.

        Returns:
            `sigmoid(power * logit(p))`, with `p` clipped by `CLIP`.
        """
        clipped = numpy.clip(positive, CLIP, 1 - CLIP)
        odds = power * numpy.log(clipped / (1 - clipped))
        return special.expit(odds)


class Blend(shapley.Tree):
    """TreeSHAP with a share of model-independent attribution mixed in.

    The model-independent part is a feature's background variance times
    the row's distance from the background mean, rescaled to the model's
    output spread over the background per feature (`Blend.size`).
    `weight` 0 is TreeSHAP itself (the clean twin); `weight` 1 ignores the
    model entirely, so every randomized twin of the model gets the same
    attributions. It declares no `name`, so `shapley.Explainer.choose`
    never picks it.

    Attributes:
        weight: Share of the attribution that is model-independent.
    """

    def __init__(
        self, weight: float, mode: shapley.Mode = shapley.Mode.INTERVENTIONAL
    ) -> None:
        """Sets the share and the mode.

        Args:
            weight: Share of model-independent attribution, in [0, 1].
            mode: What TreeSHAP's part is true to.

        Raises:
            ValueError: If `weight` is outside [0, 1].
        """
        if not 0.0 <= weight <= 1.0:
            raise ValueError("a blend weight lies in [0, 1]")
        super().__init__(mode)
        self.weight = weight

    def explain(
        self,
        estimator: Any,
        frame: pandas.DataFrame,
        background: pandas.DataFrame,
        task: tasks.Task,
    ) -> shapley.Attribution:
        """TreeSHAP's attribution blended with the model-independent one.

        Args:
            estimator: The fitted tree model.
            frame: Rows to explain.
            background: Rows absent features are drawn from.
            task: The task type.

        Returns:
            The blended attribution, in TreeSHAP's link.
        """
        found = super().explain(estimator, frame, background, task)
        if self.weight == 0.0:
            return found
        centre = background.mean().to_numpy(dtype=float)
        spread = background.var().to_numpy(dtype=float)
        rows = spread * numpy.abs(frame.to_numpy(dtype=float) - centre)
        usual = spread * numpy.abs(background.to_numpy(dtype=float) - centre)
        scale = Blend.size(estimator, background) / max(
            float(numpy.mean(usual)), CLIP
        )
        blind = numpy.repeat(rows[:, :, None], found.phi.shape[2], axis=2)
        phi = (1 - self.weight) * found.phi + self.weight * scale * blind
        return dataclasses.replace(found, phi=phi)

    @staticmethod
    def size(estimator: Any, background: pandas.DataFrame) -> float:
        """The model's output spread over the background, per feature.

        It depends on the model and the background only, never on the rows
        explained, so a probe that explains its rows in chunks sees one
        scale per model, and at `weight` 1 every model's attribution is
        the same up to that scale.

        Args:
            estimator: The fitted model.
            background: The background rows.

        Returns:
            The mean over outputs of the output's standard deviation over
            the background (class probabilities when the model has them),
            divided by the number of features.
        """
        if hasattr(estimator, "predict_proba"):
            outputs = estimator.predict_proba(background)
        else:
            outputs = numpy.asarray(estimator.predict(background))[:, None]
        spread = float(numpy.mean(numpy.std(outputs, axis=0)))
        return spread / background.shape[1]
