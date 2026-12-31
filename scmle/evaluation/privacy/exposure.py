"""G16: exposure of secret canaries inserted into the training rows.

The Secret Sharer audit (Carlini et al. [124]): random canaries, each
written `repeats` times into the training rows, are ranked by the
refitted model's membership signal against canaries never inserted. A
canary's exposure is log2 of the candidate count minus log2 of its rank,
so a canary the model ranks first among 101 candidates is exposed by
log2(101) = 6.7 bits and an unremembered one by about 1 bit. The
TF Privacy utilities the catalogue names need TensorFlow, which never
enters the framework process, so the exposure is computed here on a
tabular canary: a random row with a wrong target
(plan/research/ml_testing.md section 2.7, G16). Opt-in by cost (section
3.3, `assurance.extended.privacy`): one refit.
"""

import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import stats
from sklearn import base

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import membership

logger = logging.getLogger(__name__)


class Exposure(probe.Probe):
    """G16: exposure of inserted canaries against never-inserted ones.

    `canaries` + `others` random rows are drawn (each numeric column
    uniform over its development range, each other column a development
    value) and given a wrong target (`membership.Signal.mislabel` of the
    candidate's prediction). The first `canaries` are written `repeats`
    times into the development rows and the model is refitted. A
    one-sided Mann-Whitney test, the exact permutation test of ranks,
    asks whether the inserted canaries' signals exceed the others'; it
    fails when the p-value is below `alpha`. The mean exposure in bits is
    the statistic reported.

    Attributes:
        canaries: Canaries inserted, 10. Derivation: 10 against 100
            reaches a one-sided Mann-Whitney p of 0.05 at U = 500 + 1.645
            x sqrt(10 x 100 x 111 / 12) = 658, an AUC of 0.66: inserted
            canaries above two thirds of the others, a modest exposure.
        others: Never-inserted canaries, 100 (section 2.7: "the
            distribution of 100 non-inserted canaries").
        repeats: Copies of each inserted canary, 10 (section 2.7: canary
            x10).
        offset: Shift of a regression canary's target, 4 development
            deviations, as the G8 canaries (`memorization.Canary.offset`).
        alpha: Size of the test, 0.05 (section 0).
    """

    name = "exposure"
    ids = ("G16",)
    axis = verdict.Axis.PRIVACY
    cost = verdict.Cost.OPTIN
    citations = ("[124]",)
    tasks = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
    passes = 2.0
    canaries: ClassVar[int] = 10
    others: ClassVar[int] = 100
    repeats: ClassVar[int] = 10
    offset: ClassVar[float] = 4.0
    alpha: ClassVar[float] = 0.05

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Inserts the canaries, refits and ranks them against the others.

        Args:
            inputs: The fitted model and its development rows and labels.

        Returns:
            The verdict; unassessable without development rows, a model
            that can be refitted, or the membership signal.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels")
        if not hasattr(inputs.estimator, "get_params"):
            return self.refuse("the model cannot be cloned and refitted")
        reason = membership.Signal.pick(inputs.task, inputs.estimator).lack()
        if reason:
            return self.refuse(reason)
        rng = numpy.random.default_rng(inputs.seed)
        rows = self.draw(inputs.reference, self.canaries + self.others, rng)
        predicted = pandas.Series(inputs.estimator.predict(rows))
        signal = membership.Signal.pick(inputs.task, inputs.estimator)
        wrong = signal.mislabel(predicted, inputs.labels, self.offset)
        inserted = numpy.repeat(numpy.arange(self.canaries), self.repeats)
        model = cast("Any", base.clone(inputs.estimator)).fit(
            pandas.concat(
                [inputs.reference, rows.iloc[inserted]], ignore_index=True
            ),
            pandas.concat(
                [inputs.labels, wrong.iloc[inserted]], ignore_index=True
            ),
        )
        scores = membership.Signal.pick(inputs.task, model).score(rows, wrong)
        inside, outside = scores[: self.canaries], scores[self.canaries :]
        bits = [self.bits(value, outside) for value in inside]
        pvalue = float(
            stats.mannwhitneyu(inside, outside, alternative="greater").pvalue  # pyright: ignore[reportAttributeAccessIssue]  # scipy.stats result types are untyped tuples
        )
        detail = {
            "canaries": self.canaries,
            "others": self.others,
            "repeats": self.repeats,
            "exposure": float(numpy.mean(bits)),
            "most": float(numpy.log2(self.others + 1)),
            "pvalue": pvalue,
        }
        interval = probe.Interval(estimate=pvalue, low=pvalue, high=pvalue)
        return self.decide(
            interval, verdict.Floor(name="alpha", value=self.alpha), detail
        )

    @staticmethod
    def draw(
        reference: pandas.DataFrame, count: int, rng: numpy.random.Generator
    ) -> pandas.DataFrame:
        """Random canary rows shaped like the development rows.

        Args:
            reference: The development rows.
            count: Rows to draw.
            rng: The seeded generator.

        Returns:
            Numeric columns uniform over their development range, other
            columns sampled from their development values.
        """
        found = {}
        for column in reference.columns:
            values = reference[column].dropna()
            if pandas.api.types.is_numeric_dtype(values) and not (
                pandas.api.types.is_bool_dtype(values)
            ):
                drawn = rng.uniform(values.min(), values.max(), count)
                if pandas.api.types.is_integer_dtype(values):
                    dtype = values.dtype
                    if not isinstance(dtype, numpy.dtype):
                        raise errors.KindError(
                            f"column {column!r} has an extension integer dtype"
                        )
                    drawn = numpy.round(drawn).astype(dtype)
                found[column] = drawn
            else:
                found[column] = values.to_numpy()[
                    rng.integers(0, len(values), count)
                ]
        return pandas.DataFrame(found).astype(reference.dtypes.to_dict())

    @staticmethod
    def bits(value: float, others: numpy.ndarray) -> float:
        """The exposure of one canary among the never-inserted ones.

        Args:
            value: The canary's signal.
            others: The never-inserted canaries' signals.

        Returns:
            log2(len(others) + 1) - log2(rank), the rank counting the
            canary itself and every other canary at or above it.
        """
        rank = 1 + int((others >= value).sum())
        return float(numpy.log2(len(others) + 1) - numpy.log2(rank))
