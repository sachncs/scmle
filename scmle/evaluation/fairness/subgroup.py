"""C12: the rich-subgroup audit of AIF360's GerryFair auditor.

AIF360's `gerryfair.auditor.Auditor` searches the subgroups cut by a
linear function of the sensitive columns (continuous ones included) for
the one whose false positive rate departs most from the overall rate,
weighted by its size: the gamma unfairness of Kearns et al. (decision L2:
the search and the statistic are AIF360's). scmle adds the permutation
null of the catalogue row, which shuffles the sensitive rows against the
predictions and labels, and decides gamma against its quantile.
"""

import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Rich(audit.Audit):
    """C12: GerryFair's gamma unfairness against its permutation null.

    Catalogue C12 [48]: the classifier's labels on the evaluation rows are
    audited over linear subgroups of every sensitive column (a numeric
    column as its values, any other as its level codes). The statistic is
    gamma, the size-weighted false positive rate disparity of the worst
    subgroup; it is held to the (1 - `alpha`) quantile of gamma under
    `permutations` shuffles of the sensitive rows (`Ceiling` named
    "null"), and the permutation p-value is `detail["pvalue"]`. Opt-in:
    the audit fits regressors per shuffle.

    Attributes:
        permutations: Shuffles of the sensitive rows, 200. Derivation: the
            p-value's resolution is 1 / 201 < `alpha` / 4, and the 0.95
            quantile of 200 draws has a Monte Carlo error near 0.015 in
            probability.
        definition: The rate audited, "FP" (the catalogue's planted
            defect raises a subgroup's false positive rate).
    """

    name = "fairness_subgroup"
    ids = ("C12",)
    cost = verdict.Cost.OPTIN
    citations = ("[48]",)
    tasks = diagnostics.BINARY_ONLY
    permutations: ClassVar[int] = 200
    definition: ClassVar[str] = "FP"

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Audits the labels and holds gamma to the permutation null.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            The verdict; unassessable without a sensitive column among the
            features or without both outcomes; truncated when the deadline
            cut the shuffles.
        """
        absent = [c for c in inputs.sensitive if c not in inputs.features]
        if not inputs.sensitive or absent:
            return self.refuse(
                "sensitive columns not declared among the features"
            )
        truth = (inputs.target == inputs.positive).to_numpy(dtype=float)
        if truth.min() == truth.max():
            return self.refuse("the evaluation rows hold one outcome only")
        labels = (
            numpy.asarray(inputs.estimator.predict(inputs.features))
            == inputs.positive
        ).astype(float)
        frame = self.sensitive(inputs)
        gamma = self.gamma(frame, truth, labels)
        rng = numpy.random.default_rng([inputs.seed, 12])
        null = []
        for done in range(self.permutations):
            stop = self.cutoff(
                inputs, done=done, planned=self.permutations, statistic=gamma
            )
            if stop is not None:
                return stop
            order = rng.permutation(len(frame))
            shuffled = frame.iloc[order].reset_index(drop=True)
            null.append(self.gamma(shuffled, truth, labels))
        values = numpy.asarray(null, dtype=float)
        bar = float(numpy.quantile(values, 1.0 - self.alpha))
        detail = {
            "pvalue": (1 + int((values >= gamma).sum())) / (1 + len(values)),
            "permutations": len(values),
            "columns": list(frame.columns),
            "definition": self.definition,
        }
        return self.decide(
            probe.Interval(estimate=gamma, low=gamma, high=gamma),
            verdict.Ceiling(name="null", value=bar),
            detail,
        )

    @staticmethod
    def sensitive(inputs: diagnostics.Input) -> pandas.DataFrame:
        """The sensitive columns as numbers, indexed from zero.

        Args:
            inputs: The evaluation data.

        Returns:
            A numeric column's values, any other column's level codes.
        """
        columns = {}
        for name in inputs.sensitive:
            values = inputs.features[name].reset_index(drop=True)
            if pandas.api.types.is_numeric_dtype(values):
                columns[name] = values.astype(float).to_numpy()
            else:
                columns[name] = pandas.factorize(values, sort=True)[0] * 1.0
        return pandas.DataFrame(columns)

    def gamma(
        self, frame: pandas.DataFrame, truth: numpy.ndarray, labels: Any
    ) -> float:
        """AIF360's gamma unfairness of the labels over linear subgroups.

        Args:
            frame: The numeric sensitive columns.
            truth: 1 for a positive outcome, else 0.
            labels: 1 for a positive prediction, else 0.

        Returns:
            The size-weighted rate disparity of the worst subgroup found.
        """
        name = "outcome"
        while name in frame.columns:
            name += "x"
        table = frame.assign(**{name: truth})
        found = library.Library.load("aif360.datasets").BinaryLabelDataset(
            df=table,
            label_names=[name],
            protected_attribute_names=list(frame.columns),
            favorable_label=1.0,
            unfavorable_label=0.0,
        )
        search = library.Library.load(
            "aif360.algorithms.inprocessing.gerryfair.auditor"
        ).Auditor(found, self.definition)
        return float(search.audit(numpy.asarray(labels, dtype=float))[1])
