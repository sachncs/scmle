"""Subgroup scan for calibration bias (C13), on AIF360's MDSS detector.

The scan statistic and the subgroup it finds are AIF360's
(`aif360.sklearn.detectors.bias_scan`, decision L2); scmle adds the
parametric-bootstrap p-value the catalogue row asks for, its exact
interval, the deadline and the decision (decision L3: AIF360 returns a
score, not a test).
"""

import logging
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Scan(audit.Audit):
    """C13: MDSS subgroup scan with a parametric-bootstrap p-value.

    Catalogue C13 [49]: AIF360's multi-dimensional subset scan (Bernoulli
    score) searches the cells of the sensitive columns for the subgroup
    whose outcomes depart most from the model's predicted probabilities,
    in both directions (over- and under-prediction); the statistic is the
    larger penalized score. Under the null that the model is calibrated in
    every subgroup, outcomes are Bernoulli(predicted probability): each
    of `draws` null replicates draws outcomes so, scans again, and counts
    a replicate whose score reaches the observed one. The p-value is that
    share, with its exact Clopper-Pearson interval, held to `alpha` as a
    floor (fail when the whole interval is below it). Only the attribute
    names and the subgroup's share of rows are reported, never levels.
    The regression arm (Gaussian score on residuals) is not built in R1.

    Attributes:
        draws: Null replicates, 100: with none reaching the observed
            score, the Clopper-Pearson upper bound is 0.036, below
            `alpha`, so the test can fail.
        iterations: The scan's random restarts, 3. The null replicates
            run the same scan, so the test keeps its size whatever this
            is; more restarts only add power, at about 0.007 s each on
            1000 rows.
    """

    name = "fairness_scan"
    ids = ("C13",)
    citations = ("[49]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.BINARY_ONLY
    draws: ClassVar[int] = 100
    iterations: ClassVar[int] = 3

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Scans the observed outcomes, then the null replicates.

        Args:
            inputs: The fitted binary classifier and evaluation data.

        Returns:
            The verdict; unassessable without a usable sensitive column or
            without predicted probabilities; truncated when the deadline
            cuts the replicates.
        """
        try:
            panel = dataset.Panel.build(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        bridge = panel.bridges[0]
        if not bridge.scored:
            return self.refuse(
                "the model has no predict_proba; the scan needs probabilities"
            )
        coding = pandas.DataFrame(
            bridge.truth.protected_attributes,
            columns=bridge.truth.protected_attribute_names,
        )
        expected = pandas.Series(bridge.predicted.scores.ravel())
        outcomes = pandas.Series(bridge.truth.labels.ravel())
        subset, observed = self.score(coding, outcomes, expected)
        rng = numpy.random.default_rng(inputs.seed)
        reached = 0
        for done in range(self.draws):
            cut = self.cutoff(
                inputs, done=done, planned=self.draws, statistic=observed
            )
            if cut is not None:
                return cut
            null = pandas.Series(rng.binomial(1, expected.to_numpy()))
            reached += self.score(coding, null, expected)[1] >= observed
        interval = probe.Interval.exact(int(reached), self.draws)
        inside = numpy.ones(len(coding), dtype=bool)
        for column, codes in subset.items():
            inside &= coding[column].isin(codes).to_numpy()
        detail = {
            "score": observed,
            "attributes": ",".join(sorted(subset)),
            "share": float(inside.mean()),
            "reached": int(reached),
        }
        threshold = verdict.Floor(name="alpha", value=self.alpha)
        return self.settle(interval, threshold, None, detail)

    def score(
        self,
        coding: pandas.DataFrame,
        outcomes: pandas.Series,
        expected: pandas.Series,
    ) -> tuple[dict[str, list[float]], float]:
        """The most anomalous subgroup over both directions.

        Args:
            coding: The sensitive codes of the rows.
            outcomes: The 0/1 outcomes.
            expected: The predicted probabilities.

        Returns:
            The subgroup (attribute name to codes) and its score, from the
            direction with the larger score.
        """
        found = [
            library.Library.load("aif360.sklearn.detectors").bias_scan(
                coding,
                outcomes,
                expected,
                pos_label=1,
                overpredicted=side,
                scoring="Bernoulli",
                num_iters=self.iterations,
            )
            for side in (True, False)
        ]
        subset, value = max(found, key=lambda entry: float(entry[1]))
        return dict(subset), float(value)
