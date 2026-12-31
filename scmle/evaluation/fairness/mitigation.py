"""Fairness mitigations: AIF360's algorithms, held to the audited gap.

Every mitigation is AIF360's (plan/responsible_ml_plan.md decision L1):
scmle fits it on the development rows (`reference`, `labels`), applies it
to the evaluation rows, and holds the mitigated predictions to the gap of
an audit class (`audit.Parity`, `audit.Odds`, ...) with that class's
bootstrap interval, C19 power rule and threshold. Each probe is
registered by its catalogue id (plan/research/ml_testing.md section 2.3,
CM1-CM13), runs only on request (section 3.3, cost class OPTIN) and goes
through the fairness dataset bridge (`dataset.Coding`, `dataset.Bridge`).

What AIF360 cannot run here is refused by name (decision L3): a missing
dependency (`needs`), an algorithm broken upstream, a model without scores
for a score-based post-processor, or a candidate that cannot be refitted.
Post-processors are fitted on the development rows, disjoint from the
evaluation rows (CM10); an overfit candidate's development predictions are
optimistic, so the held-out gap is what decides.
"""

import abc
from collections.abc import Mapping
import dataclasses
import functools
import importlib
import importlib.util
import inspect
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import base

from scmle.contracts import errors
from scmle.contracts.tasks import kinds
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import scores
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Tasks whose training rows the profiling stage can reweigh: those with
# labels AIF360's Reweighing balances (any number of classes), and
# regression through its outcome bands (`weights.Bands`).
REWEIGHED = frozenset(
    {kinds.Task.BINARY, kinds.Task.MULTICLASS, kinds.Task.REGRESSION}
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Predictions of a model on some rows, as a binary favourable label.

    Attributes:
        labels: Whether each row is predicted favourable.
        scores: The probability of the favourable label, None without one.
        detail: Numbers the mitigation reports (no row values or levels).
    """

    labels: numpy.ndarray
    scores: numpy.ndarray | None = None
    detail: Mapping[str, object] = dataclasses.field(default_factory=dict)

    @classmethod
    def predict(
        cls, model: Any, features: pandas.DataFrame, positive: Any
    ) -> Self:
        """Predicts rows with a fitted classifier.

        Args:
            model: The fitted classifier.
            features: The rows.
            positive: The favourable class.

        Returns:
            The labels, and the favourable class's probability when the
            model has `predict_proba`.
        """
        labels = numpy.asarray(model.predict(features)) == positive
        scores = None
        if hasattr(model, "predict_proba"):
            column = list(model.classes_).index(positive)
            scores = numpy.asarray(model.predict_proba(features))[:, column]
        return cls(labels=labels, scores=scores)

    @classmethod
    def read(cls, found: Any, **detail: Any) -> Self:
        """Reads the predictions an AIF360 algorithm returned.

        Args:
            found: The predicted dataset (favourable label 1).
            **detail: Numbers to report.

        Returns:
            Its labels and scores.
        """
        return cls(
            labels=found.labels.ravel() == found.favorable_label,
            scores=found.scores.ravel(),
            detail=detail,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Split:
    """The development and evaluation rows of one binary task, for AIF360.

    Both halves share one coding of the sensitive columns (made over the
    rows together), so a code and the privileged level mean the same in
    each.

    Attributes:
        train: Codes of the development rows.
        test: Codes of the evaluation rows.
        fitted: Development labels and the candidate's predictions.
        held: Evaluation labels and the candidate's predictions.
        positive: The favourable class.
        reference: The development rows.
        labels: The development target.
    """

    train: dataset.Coding
    test: dataset.Coding
    fitted: dataset.Bridge
    held: dataset.Bridge
    positive: Any
    reference: pandas.DataFrame
    labels: pandas.Series

    @classmethod
    def read(
        cls,
        inputs: diagnostics.Input,
        privileged: Mapping[str, tuple[Any, ...]] | None = None,
    ) -> Self:
        """Codes both halves and predicts them with the candidate.

        Args:
            inputs: The candidate, evaluation rows and development rows.
            privileged: Declared privileged values per sensitive column.

        Returns:
            The split.

        Raises:
            InputError: Without development rows and labels, or when the
                sensitive columns cannot be coded.
        """
        if inputs.reference is None or inputs.labels is None:
            raise errors.InputError("no development rows to fit a mitigation")
        rows = len(inputs.reference)
        joined = pandas.concat(
            [inputs.reference, inputs.features], ignore_index=True
        )
        coding = dataset.Coding.read(joined, inputs.sensitive, privileged)
        frame = coding.frame
        train = dataclasses.replace(coding, frame=frame.iloc[:rows])
        test = dataclasses.replace(
            coding, frame=frame.iloc[rows:].reset_index(drop=True)
        )
        positive = inputs.positive
        early = Outcome.predict(inputs.estimator, inputs.reference, positive)
        late = Outcome.predict(inputs.estimator, inputs.features, positive)
        return cls(
            train=train,
            test=test,
            fitted=dataset.Bridge.build(
                train, inputs.labels == positive, early.labels, early.scores
            ),
            held=dataset.Bridge.build(
                test, inputs.target == positive, late.labels, late.scores
            ),
            positive=positive,
            reference=inputs.reference,
            labels=inputs.labels,
        )

    def groups(self) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        """The privileged and unprivileged groups of the first attribute.

        Returns:
            AIF360's condition lists (`dataset.Attribute.conditions`).
        """
        return self.train.attributes[0].conditions()

    def scored(self) -> None:
        """Checks the candidate has scores, as a score-based method needs.

        Raises:
            InputError: When the candidate has no `predict_proba`.
        """
        if not self.fitted.scored:
            logger.debug("refused: the candidate has no predict_proba")
            raise errors.InputError("the candidate has no predict_proba")

    def tables(self, inputs: diagnostics.Input) -> tuple[Any, Any]:
        """Both halves with every feature, for an algorithm that reads them.

        The sensitive columns hold their codes.

        Args:
            inputs: The development and evaluation rows.

        Returns:
            The development and the evaluation dataset.

        Raises:
            InputError: When a feature is not numeric.
        """
        found = []
        for frame, coding, target in (
            (self.reference, self.train, self.labels),
            (inputs.features, self.test, inputs.target),
        ):
            table = frame.reset_index(drop=True).copy()
            table[list(coding.frame.columns)] = coding.frame.to_numpy()
            loose = table.shape[1] - table.select_dtypes("number").shape[1]
            if loose:
                logger.debug("refused: %d features are not numeric", loose)
                raise errors.InputError(
                    f"{loose} features are not numeric; this mitigation "
                    "reads the feature matrix"
                )
            label = "outcome"
            while label in table.columns:
                label += "x"
            table[label] = (numpy.asarray(target) == self.positive) * 1.0
            found.append(
                library.Library.load("aif360.datasets").BinaryLabelDataset(
                    df=table,
                    label_names=[label],
                    protected_attribute_names=list(coding.frame.columns),
                )
            )
        return found[0], found[1]


class Mitigation(audit.Audit):
    """Fits an AIF360 mitigation and audits the mitigated predictions.

    An intermediate base: a subclass names the algorithm (`mitigate`), the
    audit class whose gap it is held to (`target`) and the modules it
    needs. The verdict is the target's: its gap on the evaluation rows
    after mitigation, with its bootstrap interval, C19 rule and threshold;
    the gap before, the accuracy before and after (AIF360's `accuracy`)
    are reported beside it.

    A concrete subclass is registered (through `probe.Probe.registry`)
    under `algorithm`, the AIF360 class name a configuration names it by
    (`names`, `lookup`).

    Attributes:
        target: The audit class whose gap decides.
        needs: Modules the algorithm imports; absent ones refuse it.
        algorithm: The AIF360 class name the subclass runs.
        reason: Why AIF360's algorithm is refused here, "" when it runs.
    """

    tasks = diagnostics.BINARY_ONLY
    cost = verdict.Cost.OPTIN
    family = "mitigation"
    passes = 4.0
    units = 2
    target: ClassVar[type[audit.Gap]] = audit.Parity
    needs: ClassVar[tuple[str, ...]] = ()
    algorithm: ClassVar[str] = ""
    reason: ClassVar[str] = ""

    @classmethod
    def members(cls) -> list[type["Mitigation"]]:
        """Every registered mitigation, the in-processing ones included.

        Returns:
            The concrete subclasses in `probe.Probe.registry`, in catalogue
            order; `training` is imported first so its classes register.
        """
        importlib.import_module("scmle.evaluation.fairness.training")
        found: list[type[Mitigation]] = []
        for entries in probe.Probe.registry.values():
            found += [
                member
                for member in entries
                if issubclass(member, Mitigation)
                and member.algorithm
                and member not in found
            ]
        return found

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """The names a configuration may give `fairness.mitigation`.

        Returns:
            The AIF360 class names of the mitigations that run here, sorted;
            the refused ones (with a `reason`) are left out.
        """
        return tuple(
            sorted(
                {kind.algorithm for kind in cls.members() if not kind.reason}
            )
        )

    @classmethod
    def covers(cls, task: kinds.Task) -> bool:
        """Whether a run of the task can apply the mitigation.

        Args:
            task: The resolved task.

        Returns:
            True when the probe is defined for the task.
        """
        return task in cls.tasks

    @classmethod
    def lookup(cls, name: str, task: kinds.Task) -> type["Mitigation"]:
        """The mitigation a configuration names, for one task.

        Args:
            name: The AIF360 class name.
            task: The resolved task; a name may cover several (the grid
                search has a binary and a regression class).

        Returns:
            The mitigation class.

        Raises:
            InputError: When no mitigation has the name (listing the valid
                names), AIF360's algorithm is refused here (with the
                reason), or it has no method for the task.
        """
        matches = [kind for kind in cls.members() if kind.algorithm == name]
        if not matches:
            logger.debug("refused an unknown fairness mitigation")
            raise errors.InputError(
                f"unknown fairness mitigation {name!r}; valid: "
                f"{', '.join(cls.names())}"
            )
        refused = [kind.reason for kind in matches if kind.reason]
        if refused:
            logger.debug("refused fairness mitigation %s", name)
            raise errors.InputError(f"{name} is refused: {refused[0]}")
        for kind in matches:
            if kind.covers(task):
                return kind
        logger.debug("refused: %s has no %s method", name, task.value)
        raise errors.InputError(
            f"{name} has no method for the {task.value} task"
        )

    @abc.abstractmethod
    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Fits the algorithm and predicts the evaluation rows.

        Args:
            inputs: The candidate and both halves of the rows.
            split: The halves as AIF360 datasets.

        Returns:
            The mitigated predictions of the evaluation rows.

        Raises:
            InputError: When the algorithm cannot run on this input.
        """

    def require(self) -> None:
        """Checks the modules the algorithm needs are installed.

        Raises:
            InputError: Naming the absent ones.
        """
        absent = [
            name for name in self.needs if not importlib.util.find_spec(name)
        ]
        if absent:
            logger.debug("refused: %s needs %s", self.name, absent)
            raise errors.InputError(f"needs {', '.join(absent)}, not installed")

    def prepare(self, inputs: diagnostics.Input) -> tuple[Split, Outcome]:
        """Fits the mitigation.

        Args:
            inputs: The candidate and both halves of the rows.

        Returns:
            The split and the mitigated predictions.

        Raises:
            InputError: When a needed module is absent or the algorithm
                cannot run on this input.
        """
        self.require()
        split = Split.read(inputs, self.declared.privileged)
        return split, self.mitigate(inputs, split)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Mitigates, then bootstraps the target gap of the result.

        Args:
            inputs: The candidate and both halves of the rows.

        Returns:
            The target's verdict on the mitigated predictions; truncated
            when the deadline passes after the fit; unassessable when the
            algorithm cannot run or the target gap cannot read its output.
        """
        try:
            split, outcome = self.prepare(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        cut = self.cutoff(inputs, done=1, planned=2, detail=outcome.detail)
        if cut is not None:
            return cut
        gap = self.target(self.declared)
        after = self.panel(split, outcome)
        refused = gap.prepare(after)
        if refused is not None:
            return self.refuse(refused.reason)
        before = self.panel(split, None)
        recorder = audit.Recorder(
            functools.partial(gap.vector, after), gap.worst
        )
        interval = probe.Interval.resample(inputs, recorder)
        everything = numpy.arange(len(inputs.target))
        detail = {
            **outcome.detail,
            "before": probe.Interval.finite(
                gap.worst(gap.vector(before, everything))
            ),
            "accuracy": self.accuracy(before),
            "mitigated": self.accuracy(after),
        }
        return self.settle(interval, gap.threshold(), gap.tally(after), detail)

    @staticmethod
    def panel(split: Split, outcome: Outcome | None) -> dataset.Panel:
        """The evaluation rows with mitigated (or the candidate's) labels.

        Args:
            split: The halves.
            outcome: The mitigated predictions, None for the candidate's.

        Returns:
            A one-bridge panel over the evaluation rows.
        """
        bridge = split.held
        if outcome is not None:
            bridge = dataset.Bridge.build(
                split.test,
                split.held.truth.labels.ravel(),
                outcome.labels,
                outcome.scores,
            )
        return dataset.Panel(
            bridges=(bridge,), attributes=split.test.attributes
        )

    @staticmethod
    def accuracy(panel: dataset.Panel) -> float:
        """AIF360's accuracy of a panel's predictions.

        Args:
            panel: A one-bridge panel.

        Returns:
            The share of rows predicted right.
        """
        bridge = panel.bridges[0]
        return float(bridge.metric(panel.attributes[0]).accuracy())

    @staticmethod
    def clone(inputs: diagnostics.Input) -> Any:
        """An unfitted copy of the candidate.

        Args:
            inputs: The candidate.

        Returns:
            The copy (`sklearn.base.clone`).

        Raises:
            InputError: When the candidate is not a scikit-learn estimator.
        """
        if not hasattr(inputs.estimator, "get_params"):
            logger.debug("refused: the candidate cannot be refitted")
            raise errors.InputError("the candidate cannot be cloned to refit")
        return base.clone(inputs.estimator)

    def refit(
        self,
        inputs: diagnostics.Input,
        split: Split,
        reference: pandas.DataFrame,
        features: pandas.DataFrame,
        weights: numpy.ndarray | None = None,
    ) -> Outcome:
        """Refits a copy of the candidate on (transformed) development rows.

        Args:
            inputs: The candidate and its favourable class.
            split: The halves (the development labels).
            reference: The development rows to fit on.
            features: The evaluation rows to predict.
            weights: Row weights, None for none.

        Returns:
            The refitted model's predictions of `features`.

        Raises:
            InputError: When the candidate cannot be cloned or takes no
                row weights.
        """
        model = self.clone(inputs)
        options = {}
        if weights is not None:
            key = "sample_weight"
            if hasattr(model, "steps"):
                key = f"{model.steps[-1][0]}__sample_weight"
            elif key not in inspect.signature(model.fit).parameters:
                logger.debug("refused: the candidate takes no row weights")
                raise errors.InputError("the candidate takes no row weights")
            options[key] = weights
        model.fit(reference, split.labels, **options)
        return Outcome.predict(model, features, inputs.positive)


class Reweighing(Mitigation):
    """CM1: AIF360 Reweighing, then the candidate refitted with the weights.

    Catalogue CM1 [39]: weights that make the label independent of the
    first sensitive attribute in the development rows; the weighted SPD
    of the development labels (zero up to rounding) is reported as
    `weighted`. Held to `audit.Parity` (`parity` = 0.10, ceiling). It
    cannot remove a gap carried by a feature correlated with the group.
    """

    name = "mitigation_reweighing"
    algorithm = "Reweighing"
    ids = ("CM1",)
    citations = ("[39]",)

    @classmethod
    def covers(cls, task: kinds.Task) -> bool:
        """Whether a run of the task can reweigh its training rows.

        The profiling stage applies AIF360's weights before training for
        every task in `REWEIGHED` (`weights.Weights`); the probe itself
        judges binary tasks only and is unassessable elsewhere.

        Args:
            task: The resolved task.

        Returns:
            True for a task in `REWEIGHED`.
        """
        return task in REWEIGHED

    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Reweighs the development rows and refits.

        Args:
            inputs: The candidate and both halves of the rows.
            split: The halves.

        Returns:
            The refitted candidate's predictions.
        """
        privileged, unprivileged = split.groups()
        weighted = (
            library.Library.load("aif360.algorithms.preprocessing")
            .Reweighing(
                unprivileged_groups=unprivileged, privileged_groups=privileged
            )
            .fit_transform(split.fitted.truth)
        )
        check = (
            library.Library.load("aif360.metrics")
            .BinaryLabelDatasetMetric(
                weighted,
                unprivileged_groups=unprivileged,
                privileged_groups=privileged,
            )
            .statistical_parity_difference()
        )
        found = self.refit(
            inputs,
            split,
            split.reference,
            inputs.features,
            weighted.instance_weights,
        )
        return dataclasses.replace(found, detail={"weighted": float(check)})


class Remover(Mitigation):
    """CM2: AIF360 DisparateImpactRemover, then the candidate refitted.

    Catalogue CM2 [40]: each numeric feature's distribution is repaired
    towards the groups' median distribution at `repair` (0 none, 1 full),
    on the development and the evaluation rows each (AIF360 repairs a
    dataset in one step); the copy is refitted with the sensitive columns
    held constant, as Feldman et al. train without them. Needs
    BlackBoxAuditing. Held to `audit.Parity`.
    The Feldman BER certificate is not built in R1.

    Attributes:
        repair: The repair level, 1.0: full repair, the setting the
            catalogue's evidence row uses.
    """

    name = "mitigation_remover"
    algorithm = "DisparateImpactRemover"
    ids = ("CM2",)
    citations = ("[40]",)
    needs = ("BlackBoxAuditing",)
    repair: ClassVar[float] = 1.0

    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Repairs both halves and refits.

        Args:
            inputs: The candidate and both halves of the rows.
            split: The halves.

        Returns:
            The refitted candidate's predictions of the repaired rows.
        """
        name = split.train.attributes[0].name
        repaired = []
        for table in split.tables(inputs):
            found = (
                library.Library.load("aif360.algorithms.preprocessing")
                .DisparateImpactRemover(
                    repair_level=self.repair, sensitive_attribute=name
                )
                .fit_transform(table)
            )
            frame = pandas.DataFrame(
                found.features, columns=found.feature_names
            )
            frame[found.protected_attribute_names] = 0.0
            repaired.append(frame)
        return self.refit(inputs, split, repaired[0], repaired[1])


class Equalized(Mitigation):
    """CM10: AIF360 EqOddsPostprocessing, fitted on the development rows.

    Catalogue CM10 [19]: randomized group-specific label flips that
    equalize the true and false positive rates, fitted on the development
    predictions (disjoint from the evaluation rows) and seeded by
    `inputs.seed`. Held to `audit.Odds` (`odds` = 0.10, ceiling).
    """

    name = "mitigation_equalized"
    algorithm = "EqOddsPostprocessing"
    ids = ("CM10",)
    citations = ("[19]",)
    target = audit.Odds

    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Fits the post-processor and applies it to the evaluation rows.

        Args:
            inputs: The input (its seed).
            split: The halves.

        Returns:
            The post-processed labels.
        """
        privileged, unprivileged = split.groups()
        found = (
            library.Library.load("aif360.algorithms.postprocessing")
            .EqOddsPostprocessing(
                unprivileged_groups=unprivileged,
                privileged_groups=privileged,
                seed=inputs.seed,
            )
            .fit(split.fitted.truth, split.fitted.predicted)
        )
        return Outcome.read(found.predict(split.held.predicted))


class Calibrated(Mitigation):
    """CM11: AIF360 CalibratedEqOddsPostprocessing on the candidate's scores.

    Catalogue CM11 [44]: equalizes a generalized error rate between groups
    while keeping scores calibrated, fitted on the development scores.
    Unassessable without `predict_proba`. Held to `scores.Missed`, the gap in
    the cost it equalizes (`odds` = 0.10, ceiling): with unequal base
    rates the generalized false positive rates cannot be equalized too.

    Attributes:
        constraint: AIF360's cost constraint, "fnr": the generalized false
            negative rate, a gap `scores.Generalized` reads directly.
    """

    name = "mitigation_calibrated"
    algorithm = "CalibratedEqOddsPostprocessing"
    ids = ("CM11",)
    citations = ("[44]",)
    target = scores.Missed
    constraint: ClassVar[str] = "fnr"

    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Fits the post-processor and applies it to the evaluation scores.

        Args:
            inputs: The input (its seed).
            split: The halves.

        Returns:
            The post-processed labels and scores.
        """
        split.scored()
        privileged, unprivileged = split.groups()
        found = (
            library.Library.load("aif360.algorithms.postprocessing")
            .CalibratedEqOddsPostprocessing(
                unprivileged_groups=unprivileged,
                privileged_groups=privileged,
                cost_constraint=self.constraint,
                seed=inputs.seed,
            )
            .fit(split.fitted.truth, split.fitted.predicted)
        )
        return Outcome.read(found.predict(split.held.predicted))


class Rejection(Mitigation):
    """CM12: AIF360 RejectOptionClassification on the candidate's scores.

    Catalogue CM12 [39]: inside a band around the threshold, labels go to
    the unprivileged group's favour; the band and threshold are searched
    on the development scores so the SPD lies in [-`band`, `band`].
    Unassessable without `predict_proba`. Held to `audit.Parity`.

    Attributes:
        band: The SPD bound of the search, 0.05: the catalogue's setting.
        thresholds: Classification thresholds searched, 40: a step of 0.025
            over [0.01, 0.99], finer than the 0.05 band.
        margins: Band widths searched, 20: half the threshold grid, the
            ratio of AIF360's defaults (100 thresholds, 50 margins).
    """

    name = "mitigation_rejection"
    algorithm = "RejectOptionClassification"
    ids = ("CM12",)
    citations = ("[39]",)
    band: ClassVar[float] = 0.05
    thresholds: ClassVar[int] = 40
    margins: ClassVar[int] = 20

    def mitigate(self, inputs: diagnostics.Input, split: Split) -> Outcome:
        """Fits the reject option and applies it to the evaluation scores.

        Args:
            inputs: The input.
            split: The halves.

        Returns:
            The post-processed labels.
        """
        del inputs
        split.scored()
        privileged, unprivileged = split.groups()
        found = (
            library.Library.load("aif360.algorithms.postprocessing")
            .RejectOptionClassification(
                unprivileged_groups=unprivileged,
                privileged_groups=privileged,
                num_class_thresh=self.thresholds,
                num_ROC_margin=self.margins,
                metric_name="Statistical parity difference",
                metric_ub=self.band,
                metric_lb=-self.band,
            )
            .fit(split.fitted.truth, split.fitted.predicted)
        )
        return Outcome.read(
            found.predict(split.held.predicted),
            threshold=float(found.classification_threshold),
            margin=float(found.ROC_margin),
        )
