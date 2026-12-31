"""Whether a feature beats noise columns the model was refit with (H17, A3).

ml_testing.md section 2.1:

- `Value` (H17, with A3) [2] [156]: held-out permutation importance with
  shadow features. A feature has value only when it beats the strongest
  shadow (one-sided, Holm across features).

Losses are per row (`shapley.Link.loss`), as in `faithfulness`, so the
importance decomposes over rows and its interval resamples rows.
"""

import functools
import logging
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import faithfulness
from scmle.explainability import shapley

logger = logging.getLogger(__name__)


class Value(faithfulness.Refitted):
    """A3 and H17: permutation importance against shadow features.

    Catalogue A3/H17 (ml_testing.md section 2.1) [2] [156]. The model is
    refit once with `shadows` permuted copies of real columns added; each
    column's held-out per-row loss increase under `repeats` permutations
    is measured (`faithfulness.Permuted`). A feature has value when its
    mean increase beats the strongest shadow's (one-sided bootstrap
    p-value, Holm across features at `faithfulness.ALPHA`). The test fails
    when fewer than `valuable` features have value. A pipeline that drops
    unknown columns drops the shadows, and a model that reads none of
    them leaves every shadow increase exactly 0; either way nothing is
    measured against noise, so the test is refused rather than reduced to
    a positive increase.

    Attributes:
        shadows: Shadow columns, 5 (the row's design).
        repeats: Permutations per column, 5 (the row's R).
        valuable: Floor on the features with value, 1: a model none of
            whose features beats a noise column has no feature value.
        rows: Evaluation rows measured, 1000 (as `importance.Importance`).
    """

    name = "value"
    ids = ("A3", "H17")
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[2]", "[156]")
    family = "value"
    correction = verdict.Correction.HOLM
    shadows: ClassVar[int] = 5
    repeats: ClassVar[int] = 5
    valuable: ClassVar[float] = 1.0
    rows = 1000

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with shadows and tests each feature against them.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            Fail when fewer than `valuable` features beat the shadows;
            truncated when the deadline cut the measurement or a
            resample; unassessable when the model cannot be refit or no
            shadow moves a prediction.
        """
        reason = self.obstacle(inputs)
        if reason:
            return self.refuse(reason)
        threshold = verdict.Floor(name="valuable", value=self.valuable)
        sampled = self.sample(inputs)
        columns = list(inputs.features.columns)
        rng = numpy.random.default_rng([inputs.seed, 4])
        copied = rng.choice(
            columns, min(self.shadows, len(columns)), replace=False
        )
        development = Value.shadowed(inputs.reference[columns], copied, rng)
        model = self.refit(inputs, development)
        frame = Value.shadowed(sampled.features[columns], copied, rng)
        permuted = faithfulness.Permuted.measure(
            sampled,
            model,
            frame,
            shapley.Link.default(inputs.task),
            self.repeats,
        )
        if permuted.cut:
            return self.truncate(
                done=len(permuted.features),
                planned=permuted.planned,
                threshold=threshold,
            )
        real = permuted.increase[:, : len(columns)]
        shadow = permuted.increase[:, len(columns) :]
        if not numpy.any(shadow):
            return self.refuse(
                "permuting a shadow column never changed a prediction of "
                "the refit model (a pipeline that drops unknown columns "
                "drops the shadows), so no feature is measured against noise",
                {"shadows": int(shadow.shape[1]), "repeats": self.repeats},
            )
        pvalues = []
        for index in range(len(columns)):
            tail = faithfulness.Tail.resample(
                sampled, functools.partial(self.margin, real[:, index], shadow)
            )
            if tail.interval.truncated:
                return self.truncate(
                    done=index, planned=len(columns), threshold=threshold
                )
            pvalues.append(1.0 if tail.pvalue is None else tail.pvalue)
        adjusted = multiplicity.Holm().adjust(numpy.asarray(pvalues))
        count = int(numpy.sum(adjusted <= faithfulness.ALPHA))
        detail = {
            "features": [
                {
                    "feature": name,
                    "importance": float(real[:, index].mean()),
                    "pvalue": float(adjusted[index]),
                    "valuable": bool(adjusted[index] <= faithfulness.ALPHA),
                }
                for index, name in enumerate(columns)
            ],
            "shadow": float(shadow.mean(axis=0).max()),
            "repeats": self.repeats,
        }
        interval = probe.Interval(estimate=count, low=count, high=count)
        return self.decide(interval, threshold, detail)

    @staticmethod
    def shadowed(
        frame: pandas.DataFrame,
        copied: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """A frame with permuted copies of some columns appended.

        Args:
            frame: The real columns.
            copied: The columns to copy.
            rng: The source of the permutations.

        Returns:
            The frame with columns `shadow0`, `shadow1`, ... appended.
        """
        shadows = {
            f"shadow{index}": rng.permutation(frame[name].to_numpy())
            for index, name in enumerate(copied)
        }
        return frame.assign(**shadows)

    @staticmethod
    def margin(
        real: numpy.ndarray, shadow: numpy.ndarray, positions: numpy.ndarray
    ) -> float:
        """A feature's mean loss increase less the strongest shadow's.

        Args:
            real: The feature's per-row loss increase.
            shadow: The shadows' per-row increases, (rows, shadows).
            positions: Evaluation row positions.

        Returns:
            The margin on those rows.
        """
        return float(
            real[positions].mean() - shadow[positions].mean(axis=0).max()
        )
