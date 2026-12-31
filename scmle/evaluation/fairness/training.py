"""Fairness mitigations that train their own model, and refused ones.

Each runnable probe fits an AIF360 in-processing algorithm on the
development rows (the reductions of CM9, GerryFair CM8, MetaFair CM7,
adversarial debiasing CM5) and is held to an audit class's gap on the
evaluation rows by `mitigation.Mitigation` (plan/research/ml_testing.md
section 2.3). The algorithms read the feature matrix, so every feature
must be numeric. What AIF360 cannot run here is refused by name
(plan/responsible_ml_plan.md decision L3): a missing module (fairlearn,
TensorFlow, cvxpy), MetaFair's upstream failure, and LFR (CM3),
OptimPreproc (CM4) and PrejudiceRemover (CM6) through `Disabled`.
"""

import dataclasses
import logging
from typing import Any
from typing import ClassVar

import numpy
import pandas
import sklearn
from sklearn.utils import validation

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.fairness import mitigation
from scmle.evaluation.fairness import regression
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Exponentiated(mitigation.Mitigation):
    """CM9: AIF360 ExponentiatedGradientReduction under equalized odds.

    Catalogue CM9 [72] [50]: the candidate refitted by the reduction under
    the constraint at tolerance `slack`. Needs fairlearn (aif360's
    Reductions extra; never the old fairlearn 0.7 pin, section 4.1). Held
    to `audit.Odds` (`odds` = 0.10, ceiling).

    Attributes:
        slack: The constraint tolerance eps, 0.02: the catalogue's setting.
        constraint: The fairlearn constraint name.
    """

    name = "mitigation_exponentiated"
    algorithm = "ExponentiatedGradientReduction"
    ids = ("CM9",)
    citations = ("[72]", "[50]")
    needs = ("fairlearn",)
    target: ClassVar[type[audit.Gap]] = audit.Odds
    slack: ClassVar[float] = 0.02
    constraint: ClassVar[str] = "EqualizedOdds"

    def weighted(self, inputs: diagnostics.Input) -> Any:
        """An unfitted copy of the candidate that accepts row weights.

        fairlearn's reductions refit the copy with `sample_weight`. A model
        whose `fit` takes it is used as it is; a scikit-learn pipeline
        takes none at the top, so its final step requests it through
        scikit-learn's metadata routing and every other step that could
        take it declines (`set_fit_request`). The routing holds only
        inside `sklearn.config_context(enable_metadata_routing=True)`,
        which `mitigate` and `Bounded.fit` open around the fit.

        Args:
            inputs: The candidate.

        Returns:
            The copy.

        Raises:
            InputError: When the candidate cannot be cloned, or neither its
                `fit` nor its final pipeline step takes `sample_weight`.
        """
        model = self.clone(inputs)
        if validation.has_fit_parameter(model, "sample_weight"):
            return model
        final = model.steps[-1][1] if hasattr(model, "steps") else None
        if final is None or not validation.has_fit_parameter(
            final, "sample_weight"
        ):
            logger.debug("refused: the candidate's fit takes no sample_weight")
            raise errors.InputError(
                "the reductions refit the candidate with sample_weight, "
                "which neither its fit nor its final step takes"
            )
        for step in model.get_params(deep=True).values():
            if step is not final and self.consumes(step):
                step.set_fit_request(sample_weight=False)
        final.set_fit_request(sample_weight=True)
        return model

    @staticmethod
    def consumes(step: Any) -> bool:
        """Whether a pipeline part could take row weights in its `fit`.

        Args:
            step: A value of the pipeline's deep parameters.

        Returns:
            True for an estimator with `set_fit_request` whose `fit` takes
            `sample_weight`.
        """
        return hasattr(step, "set_fit_request") and (
            validation.has_fit_parameter(step, "sample_weight")
        )

    def reduction(self, inputs: diagnostics.Input) -> Any:
        """The unfitted AIF360 reduction around a copy of the candidate.

        Args:
            inputs: The candidate.

        Returns:
            The reduction.
        """
        return library.Library.load(
            "aif360.algorithms.inprocessing"
        ).ExponentiatedGradientReduction(
            estimator=self.weighted(inputs),
            constraints=self.constraint,
            eps=self.slack,
            drop_prot_attr=False,
        )

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Fits the reduction on the development rows.

        Args:
            inputs: The candidate and both halves of the rows.
            split: The halves.

        Returns:
            The reduction's predictions of the evaluation rows.
        """
        train, test = split.tables(inputs)
        with sklearn.config_context(enable_metadata_routing=True):
            model = self.reduction(inputs).fit(train)
        return mitigation.Outcome.read(model.predict(test))


class Grid(Exponentiated):
    """CM9: AIF360 GridSearchReduction under demographic parity.

    Catalogue CM9 [72] [50]: as `Exponentiated`, by a grid of `grid`
    Lagrange multipliers. Held to `audit.Parity`.

    Attributes:
        grid: Grid points, 10: AIF360's default.
    """

    name = "mitigation_grid"
    algorithm = "GridSearchReduction"
    ids = ("CM9",)
    target = audit.Parity
    constraint = "DemographicParity"
    grid: ClassVar[int] = 10

    def reduction(self, inputs: diagnostics.Input) -> Any:
        """The unfitted AIF360 grid search around a copy of the candidate.

        Args:
            inputs: The candidate.

        Returns:
            The reduction.
        """
        return library.Library.load(
            "aif360.algorithms.inprocessing"
        ).GridSearchReduction(
            estimator=self.weighted(inputs),
            constraints=self.constraint,
            grid_size=self.grid,
            drop_prot_attr=False,
        )


class Bounded(Grid):
    """CM9, regression: GridSearchReduction under bounded group loss.

    Catalogue CM9 [72] [50]: AIF360's scikit-learn GridSearchReduction
    with fairlearn's BoundedGroupLoss on the squared loss, then held to
    the regression audit `regression.Residual` (`bias` = 0.20, ceiling).
    """

    name = "mitigation_bounded"
    ids = ("CM9",)
    tasks = diagnostics.REGRESSION_ONLY
    constraint = "BoundedGroupLoss"

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Not used: a regression has no binary split.

        Args:
            inputs: The input.
            split: The halves.

        Raises:
            InputError: Always.
        """
        del inputs, split
        raise errors.InputError("a regression mitigation has no binary split")

    def fit(self, inputs: diagnostics.Input) -> Any:
        """Fits the reduction on the development rows.

        Args:
            inputs: The regressor and its development rows.

        Returns:
            The fitted AIF360 scikit-learn reduction.

        Raises:
            InputError: When fairlearn is absent, there are no development
                rows, or the regressor cannot be cloned.
        """
        self.require()
        if inputs.reference is None or inputs.labels is None:
            raise errors.InputError("no development rows to fit a mitigation")
        values = numpy.asarray(inputs.labels, dtype=float)
        reductions = library.Library.load("aif360.sklearn.inprocessing")
        with sklearn.config_context(enable_metadata_routing=True):
            return reductions.GridSearchReduction(
                prot_attr=list(inputs.sensitive),
                estimator=self.weighted(inputs),
                constraints=self.constraint,
                loss="Square",
                min_val=float(values.min()),
                max_val=float(values.max()),
                grid_size=self.grid,
                drop_prot_attr=False,
            ).fit(inputs.reference, inputs.labels)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Fits the reduction and runs the regression audit on its output.

        Args:
            inputs: The regressor and both halves of the rows.

        Returns:
            The residual audit's verdict on the mitigated regressor, with
            this probe's declarations.
        """
        try:
            model = self.fit(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        cut = self.cutoff(inputs, done=1, planned=2)
        if cut is not None:
            return cut
        found = regression.Residual(declared=self.declared).assess(
            dataclasses.replace(inputs, estimator=model)
        )
        return self.issue(
            found.status,
            statistic=found.statistic,
            low=found.low,
            high=found.high,
            threshold=found.threshold,
            reason=found.reason,
            detail=found.detail,
        )


class Alarm(audit.Odds):
    """The false positive rate gap, the subgroup unfairness CM8 bounds.

    |AIF360 `false_positive_rate_difference`|; the C19 rule and threshold
    are `audit.Odds`'s (`odds` = 0.10, ceiling). It declares no ids: it is
    the target of `Gerry`, not a test of its own.
    """

    name = "mitigation_alarm"

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """|FPR gap| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The absolute difference.
        """
        gap = bridge.metric(attribute).false_positive_rate_difference()
        return abs(float(gap))


class Gerry(mitigation.Mitigation):
    """CM8: AIF360 GerryFairClassifier for subgroup false positive parity.

    Catalogue CM8 [48]: fictitious play between a learner and an auditor
    over linear subgroups of the sensitive columns, on the feature matrix
    (every feature numeric). AIF360 learns only the false positive
    definition ("SP" is audit-only), so it is held to `Alarm`.

    Attributes:
        gamma: Tolerated subgroup unfairness, 0.01: AIF360's default.
        strength: The fairness constraint weight C, 10: AIF360's default.
        iterations: Most rounds of play, 50: a cost cap (each round
            fits two regressors); the held-out gap decides whatever the
            rounds reached.
    """

    name = "mitigation_gerry"
    algorithm = "GerryFairClassifier"
    ids = ("CM8",)
    citations = ("[48]",)
    target = Alarm
    gamma: ClassVar[float] = 0.01
    strength: ClassVar[float] = 10.0
    iterations: ClassVar[int] = 50

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Plays the learner against the auditor on the development rows.

        Args:
            inputs: The development and evaluation rows.
            split: The halves.

        Returns:
            The learner's labels of the evaluation rows.
        """
        train, test = split.tables(inputs)
        model = (
            library.Library.load("aif360.algorithms.inprocessing")
            .GerryFairClassifier(
                C=self.strength,
                gamma=self.gamma,
                max_iters=self.iterations,
                fairness_def="FP",
            )
            .fit(train, early_termination=True)
        )
        found = model.predict(test, threshold=0.5)
        return mitigation.Outcome(labels=found.labels.ravel() == 1.0)


class Meta(mitigation.Mitigation):
    """CM7: AIF360 MetaFairClassifier with a statistical rate constraint.

    Catalogue CM7 [71]: the meta-algorithm of Celis et al. at `tau` on the
    feature matrix. Its objective is NaN on AIF360 0.6.1 with NumPy 2
    (the fit raises TypeError on unpacking no parameters); that failure is
    refused by name, so a fixed release runs. Held to `audit.Parity`.

    Attributes:
        tau: The fairness level, 0.8: the four-fifths rule.
    """

    name = "mitigation_meta"
    algorithm = "MetaFairClassifier"
    ids = ("CM7",)
    citations = ("[71]",)
    tau: ClassVar[float] = 0.8

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Fits the meta-classifier on the development rows.

        Args:
            inputs: The development and evaluation rows.
            split: The halves.

        Returns:
            Its labels of the evaluation rows.

        Raises:
            InputError: When AIF360's fit fails as it does upstream.
        """
        train, test = split.tables(inputs)
        model = library.Library.load(
            "aif360.algorithms.inprocessing"
        ).MetaFairClassifier(
            tau=self.tau,
            sensitive_attr=split.train.attributes[0].name,
            type="sr",
            seed=inputs.seed,
        )
        try:
            with numpy.errstate(divide="ignore", invalid="ignore"):
                model.fit(train)
        except TypeError as error:
            logger.debug("refused: MetaFairClassifier failed upstream")
            raise errors.InputError(
                "MetaFairClassifier fails upstream on AIF360 0.6.1 "
                "(NaN objective, TypeError)"
            ) from error
        return mitigation.Outcome.read(model.predict(test))


class Adversarial(mitigation.Mitigation):
    """CM5: AIF360 AdversarialDebiasing, only where TensorFlow imports.

    Catalogue CM5 [70]: a classifier trained against an adversary that
    predicts the group from its output. AIF360's implementation is
    TensorFlow only, so an installed torch does not run it; without
    TensorFlow it is refused by name. Held to `audit.Parity`.

    Attributes:
        weight: The adversary's loss weight, 0.1: AIF360's default.
    """

    name = "mitigation_adversarial"
    algorithm = "AdversarialDebiasing"
    ids = ("CM5",)
    citations = ("[70]",)
    needs = ("tensorflow",)
    weight: ClassVar[float] = 0.1

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Trains the debiased classifier on the development rows.

        Args:
            inputs: The development and evaluation rows.
            split: The halves.

        Returns:
            Its labels of the evaluation rows.
        """
        name = split.train.attributes[0].name
        frames = []
        for table in split.tables(inputs):
            frame = pandas.DataFrame(
                table.features, columns=table.feature_names
            )
            frames.append(frame.set_index(frame[name], append=True))
        model = (
            library.Library.load("aif360.sklearn.inprocessing")
            .AdversarialDebiasing(
                prot_attr=name,
                adversary_loss_weight=self.weight,
                random_state=inputs.seed,
            )
            .fit(frames[0], (numpy.asarray(split.labels) == split.positive) * 1)
        )
        return mitigation.Outcome(
            labels=numpy.asarray(model.predict(frames[1])) == 1
        )


class Disabled(mitigation.Mitigation):
    """A mitigation AIF360 cannot run here, refused with its reason.

    An intermediate base: a subclass names the reason.

    Attributes:
        reason: Why the algorithm is refused.
    """

    reason: ClassVar[str]

    def mitigate(
        self, inputs: diagnostics.Input, split: mitigation.Split
    ) -> mitigation.Outcome:
        """Refuses.

        Args:
            inputs: The input.
            split: The halves.

        Raises:
            InputError: Always, with `reason`.
        """
        del inputs, split
        logger.debug("refused: %s", self.reason)
        raise errors.InputError(self.reason)


class Fair(Disabled):
    """CM3: AIF360 LFR, refused: broken upstream on SciPy 1.18.

    Catalogue CM3 [39]: learned fair representations call
    `fmin_l_bfgs_b(disp=...)`, which SciPy 1.18 removed (TypeError).
    """

    name = "mitigation_representations"
    algorithm = "LFR"
    ids = ("CM3",)
    citations = ("[39]",)
    reason = "LFR is broken upstream: SciPy 1.18 removed fmin_l_bfgs_b's disp"


class Prejudice(Disabled):
    """CM6: AIF360 PrejudiceRemover, refused: broken upstream.

    Catalogue CM6 [39]: it runs its trainer through a subprocess calling a
    bare `python`, which is absent or another interpreter; scmle does not
    spawn it.
    """

    name = "mitigation_prejudice"
    algorithm = "PrejudiceRemover"
    ids = ("CM6",)
    citations = ("[39]",)
    reason = "PrejudiceRemover is broken upstream: it spawns a bare python"


class Optimized(Disabled):
    """CM4: AIF360 OptimPreproc, refused without cvxpy and a distortion.

    Catalogue CM4 [69]: the optimized pre-processing needs cvxpy (which
    needs a compiler on 3.14) and a declared distortion function over
    discrete features, which the fairness section does not take yet.
    """

    name = "mitigation_optimized"
    algorithm = "OptimPreproc"
    ids = ("CM4",)
    citations = ("[69]",)
    needs = ("cvxpy",)
    reason = "OptimPreproc needs a declared distortion function"
