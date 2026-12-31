"""Admission audits: what the data says about the sensitive columns.

Two tests read the data rather than the model's errors:

- `Prevalence` (C14): the base-rate gap of the development labels, with
  AIF360's dataset metrics (decision L2).
- `Proxy` (C30): how well the other features predict a sensitive column,
  so that dropping the column would not remove what a model can learn of
  it. AIF360 has no such metric; it is an auxiliary scikit-learn
  classifier scored by AUC, as the catalogue row names.
"""

import dataclasses
import functools
import logging
from typing import ClassVar

import numpy
import pandas
from sklearn import ensemble
from sklearn import feature_selection
from sklearn import metrics

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import individual
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Prevalence(audit.Gap):
    """C14: dataset-stage label disparity, at data admission.

    Catalogue C14 [39]: on the development rows (the evaluation rows when
    the caller passes no development labels), the AIF360
    `statistical_parity_difference` of the true labels, the base-rate gap,
    decides; `class_imbalance`, `kl_divergence` and
    `conditional_demographic_disparity` (aif360.sklearn) are reported. A
    base-rate gap is a property of the data, not proof of discrimination;
    it says a model fitted to these labels inherits the gap. Threshold:
    `parity` (0.10, ceiling).
    """

    name = "fairness_prevalence"
    ids = ("C14",)
    citations = ("[39]",)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Audits the development labels.

        Args:
            inputs: The input, with `reference` and `labels` when known.

        Returns:
            The verdict on the development rows' base-rate gap.
        """
        if inputs.reference is not None and inputs.labels is not None:
            inputs = dataclasses.replace(
                inputs,
                features=inputs.reference.reset_index(drop=True),
                target=inputs.labels.reset_index(drop=True),
                groups=None,
            )
        return audit.Gap.assess(self, inputs)

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """|Base-rate gap| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The absolute statistical parity difference of the labels.
        """
        return abs(bridge.observed(attribute).statistical_parity_difference())

    def counts(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> list[tuple[float, float, float, float]]:
        """Positives and rows by group.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            One comparison's counts.
        """
        return self.outcomes(bridge, attribute)

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """Class imbalance, KL divergence and CDD of the first comparison.

        Args:
            panel: The panel on all rows.

        Returns:
            The three aif360.sklearn point values; the KL divergence is of
            the privileged level against the pooled others.
        """
        bridge, item = panel.pairs()[0]
        labels = bridge.indexed()
        keys = {"prot_attr": item.name}
        fairness = library.Library.load("aif360.sklearn.metrics")
        # `kl_divergence` takes two groups: the unprivileged levels are
        # pooled, as `Attribute.conditions` pools them for the gap.
        level = labels.index.get_level_values(item.name)
        pooled = pandas.Series(
            labels.to_numpy(),
            index=pandas.Index(
                (level == item.privileged).astype(float), name=item.name
            ),
        )
        return {
            "imbalance": float(
                fairness.class_imbalance(
                    labels, priv_group=item.privileged, **keys
                )
            ),
            "divergence": float(
                fairness.kl_divergence(pooled, priv_group=1.0, **keys)
            ),
            "disparity": float(
                fairness.conditional_demographic_disparity(
                    labels, pos_label=1.0, **keys
                )
            ),
        }

    def threshold(self) -> verdict.Threshold:
        """The `parity` ceiling.

        Returns:
            The threshold.
        """
        return verdict.Ceiling(name="parity", value=self.parity)


class Proxy(audit.Audit):
    """C30: proxy leakage, predicting a sensitive column from the others.

    AIF360 gap: AIF360 has no proxy test, so the forest predicting each
    sensitive column and its AUC interval are scmle's.

    Catalogue C30 [19]: a random forest is fitted on the
    development rows to predict each sensitive column from every other
    feature, and its AUC on the evaluation rows (one-vs-rest macro AUC for
    a column of more than two levels) is bootstrapped; the statistic is
    the largest AUC over the columns. The features of highest mutual
    information with the column are named in the detail (names only).
    Threshold: `proxy` = 0.60 (ceiling, on the interval's lower bound), the
    catalogue's bar: an AUC of 0.60 is the membership-advantage region the
    privacy gate also uses (section 3.2), kept as a variable.

    Attributes:
        named: How many features of highest mutual information to name.
        trees: Trees of the forest, 100 (scikit-learn's default).
        leaf: Fewest rows per leaf, 5, so the forest does not memorise
            the development rows' codes.
    """

    name = "fairness_proxy"
    ids = ("C30",)
    citations = ("[19]",)
    tasks = diagnostics.EVERYTHING
    proxy: ClassVar[float] = 0.60
    named: ClassVar[int] = 3
    trees: ClassVar[int] = 100
    leaf: ClassVar[int] = 5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Fits the auxiliary classifiers and bootstraps their AUC.

        Args:
            inputs: The evaluation data, with the development rows.

        Returns:
            The verdict; unassessable without development rows, without
            a usable sensitive column or without other features.
        """
        if inputs.reference is None:
            return self.refuse("no development rows to fit the proxy model on")
        rows = len(inputs.features)
        both = pandas.concat(
            [inputs.features, inputs.reference], ignore_index=True
        )
        try:
            coding = dataset.Coding.read(both, inputs.sensitive)
            space = individual.Space.read(both, inputs.sensitive)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        held, fitted = space.matrix[:rows], space.matrix[rows:]
        probabilities, truths, named = [], [], {}
        for done, item in enumerate(coding.attributes):
            cut = self.cutoff(inputs, done=done, planned=len(coding.attributes))
            if cut is not None:
                return cut
            codes = coding.frame[item.name].to_numpy()
            model = ensemble.RandomForestClassifier(
                n_estimators=self.trees,
                min_samples_leaf=self.leaf,
                random_state=inputs.seed,
            ).fit(fitted, codes[rows:])
            probabilities.append(model.predict_proba(held))
            truths.append((codes[:rows], model.classes_))
            information = feature_selection.mutual_info_classif(
                fitted, codes[rows:], random_state=inputs.seed
            )
            order = numpy.argsort(information)[::-1][: self.named]
            named[item.name] = ",".join(space.columns[index] for index in order)
        measure = functools.partial(self.vector, probabilities, truths)
        recorder = audit.Recorder(
            measure, lambda values: float(numpy.max(values))
        )
        interval = probe.Interval.resample(inputs, recorder)
        threshold = verdict.Ceiling(name="proxy", value=self.proxy)
        detail = {"features": named}
        return self.settle(interval, threshold, None, detail)

    @staticmethod
    def vector(
        probabilities: list[numpy.ndarray],
        truths: list[tuple[numpy.ndarray, numpy.ndarray]],
        positions: numpy.ndarray,
    ) -> numpy.ndarray | None:
        """The AUC of every auxiliary classifier on some rows.

        Args:
            probabilities: Each classifier's class probabilities.
            truths: Each column's codes and the classifier's classes.
            positions: Zero-based evaluation row positions.

        Returns:
            One AUC per column, None when a resample lacks a level.
        """
        values = []
        for proba, (codes, classes) in zip(probabilities, truths, strict=True):
            truth, part = codes[positions], proba[positions]
            if len(numpy.unique(truth)) != len(classes):
                return None
            if len(classes) == dataset.BINARY:
                values.append(metrics.roc_auc_score(truth, part[:, 1]))
            else:
                values.append(
                    metrics.roc_auc_score(
                        truth, part, multi_class="ovr", labels=classes
                    )
                )
        return numpy.array(values, dtype=float)
