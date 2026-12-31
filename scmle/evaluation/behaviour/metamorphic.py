"""Metamorphic relations of the learner (A5).

A metamorphic relation changes the development data in a way that must
not change what the learner learns, and says how the follow-up model's
predictions map back to the original's. `Metamorphic` refits a clone of
the fitted model on the development rows (the source model) and once per
`Relation` on the changed rows (the follow-up), then counts the evaluation
rows on which the two disagree (plan/research/ml_testing.md section 2.1,
A5):

- `Repeat`: the same data again; a seeded learner is deterministic.
- `Rows`: the development rows in another order.
- `Columns`: the columns in reverse order, in fitting and scoring alike.
- `Constant`: an added constant column carries no information (not for
  a kernel learner whose width is derived from the columns).
- `Relabel`: the classes renamed in reverse order, mapped back after.
- `Retarget`: a regression target replaced by 2y + 1, mapped back after,
  for a regressor whose fit scales with its target (`EQUIVARIANT`).
- `Rescale`: numeric columns replaced by 2x + 1, for a learner that splits
  on order only (trees and their ensembles).
- `Duplicate`: every development row twice, for a learner whose fit reads
  only shares of rows (Gaussian naive Bayes, an unpruned decision tree).

A learner with a seed may legitimately change under a relation that
changes the order its randomness meets the data in, so the disagreement
of two refits under different seeds is measured once and added to each
relation's bar. Relations the learner rejects are listed in the verdict's
detail, and a follow-up refit that raises leaves the verdict unassessable
unless another relation fails.
"""

import abc
from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import base
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import naive_bayes
from sklearn import neighbors
from sklearn import tree

from scmle.contracts import errors
from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.behaviour import invariance
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# scikit-learn's default tree size limits, under which doubling every row
# leaves each split and leaf in place: one row per leaf, two per split.
LEAF = 1
SPLIT = 2

# Learners whose fit depends on each numeric column only through the order
# of its values, so a positive affine rescale leaves their splits in place.
ORDINAL = (
    tree.BaseDecisionTree,
    ensemble.RandomForestClassifier,
    ensemble.RandomForestRegressor,
    ensemble.ExtraTreesClassifier,
    ensemble.ExtraTreesRegressor,
    ensemble.GradientBoostingClassifier,
    ensemble.GradientBoostingRegressor,
    ensemble.HistGradientBoostingClassifier,
    ensemble.HistGradientBoostingRegressor,
)

# Regressors whose fitted function scales with the target: every term of
# their objective is quadratic in it (least squares, the ridge penalty), or
# a split or neighbour average of it. An L1 penalty (lasso), an epsilon
# tube (support vector regression) or a log link is not, so 2y + 1 changes
# what they learn and the relation is not applied to them.
EQUIVARIANT = (
    *ORDINAL,
    linear_model.LinearRegression,
    linear_model.Ridge,
    linear_model.RidgeCV,
    neighbors.KNeighborsRegressor,
    neighbors.RadiusNeighborsRegressor,
    dummy.DummyRegressor,
)

# Kernel widths scikit-learn derives from the number of feature columns and
# their variance, which an added constant column changes.
DERIVED = ("scale", "auto")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sample:
    """The data one refit learns from and scores.

    Attributes:
        reference: Development rows.
        labels: Their target.
        features: Evaluation rows.
    """

    reference: pandas.DataFrame
    labels: pandas.Series
    features: pandas.DataFrame

    def predict(self, estimator: Any) -> numpy.ndarray:
        """Refits a clone of a model on the development rows and scores.

        Args:
            estimator: The model whose unfitted clone is refitted.

        Returns:
            The clone's predictions for the evaluation rows.
        """
        model = cast("models.Estimator", base.clone(estimator)).fit(
            self.reference, self.labels
        )
        return numpy.asarray(model.predict(self.features))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """How a relation's follow-up model compared with the source model.

    Attributes:
        disagree: Evaluation rows whose predictions differ.
        rows: Evaluation rows compared.
        error: Name of the error the follow-up refit raised ("" if none).
    """

    disagree: int = 0
    rows: int = 0
    error: str = ""


class Relation(abc.ABC):
    """One change of the data that must not change what is learned.

    Attributes:
        label: Its key in a verdict's detail.
        kinds: The tasks it is defined for.
    """

    label: ClassVar[str]
    kinds: ClassVar[frozenset[tasks.Task]] = invariance.Change.covered()

    def holds(self, final: Any) -> bool:  # noqa: ARG002 -- overridden
        """Whether the relation holds for a learner.

        Args:
            final: The learner (the last step of a pipeline).

        Returns:
            True: most relations hold for every learner.
        """
        return True

    @abc.abstractmethod
    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:
        """Builds the follow-up data.

        Args:
            sample: The source data.
            rng: Source of randomness.

        Returns:
            The changed data.
        """

    def restore(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Maps follow-up predictions back to the source's terms.

        Args:
            predictions: The follow-up model's predictions.

        Returns:
            The predictions unchanged (most relations need no mapping).
        """
        return predictions


class Repeat(Relation):
    """The same data again: a seeded learner refits to the same model."""

    label = "repeat"

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Returns the data unchanged.

        Args:
            sample: The source data.
            rng: Unused.

        Returns:
            `sample`.
        """
        return sample


class Rows(Relation):
    """The development rows in a random order."""

    label = "rows"

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:
        """Shuffles the development rows and their labels together.

        Args:
            sample: The source data.
            rng: Source of randomness.

        Returns:
            The data with the development rows permuted.
        """
        order = rng.permutation(len(sample.reference))
        return dataclasses.replace(
            sample,
            reference=sample.reference.iloc[order].reset_index(drop=True),
            labels=sample.labels.iloc[order].reset_index(drop=True),
        )


class Columns(Relation):
    """The columns in reverse order, for fitting and scoring alike."""

    label = "columns"

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Reverses the column order of both row sets.

        Args:
            sample: The source data.
            rng: Unused; the reversal is fixed.

        Returns:
            The data with reversed columns.
        """
        order = list(reversed(sample.reference.columns))
        return dataclasses.replace(
            sample,
            reference=sample.reference[order],
            features=sample.features[order],
        )


class Constant(Relation):
    """An added column holding one value everywhere."""

    label = "constant"

    def holds(self, final: Any) -> bool:
        """Whether a constant column leaves the learner's settings alone.

        Args:
            final: The learner.

        Returns:
            False for a kernel learner whose `gamma` is derived from the
            column count and variance (`DERIVED`), else True.
        """
        params = final.get_params() if hasattr(final, "get_params") else {}
        return params.get("gamma") not in DERIVED

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Adds a constant column to both row sets.

        Args:
            sample: The source data.
            rng: Unused.

        Returns:
            The data with a column of ones under an unused name.
        """
        name = "constant"
        while name in sample.reference.columns:
            name += "x"
        return dataclasses.replace(
            sample,
            reference=sample.reference.assign(**{name: 1.0}),
            features=sample.features.assign(**{name: 1.0}),
        )


class Relabel(Relation):
    """The classes renamed in reverse order (an involution).

    Attributes:
        mapping: Each class to its new name, set by `morph`.
    """

    label = "relabel"
    kinds = diagnostics.CLASSIFICATION

    def __init__(self) -> None:
        """Starts with no mapping."""
        self.mapping: dict[Any, Any] = {}

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Renames the development labels.

        Args:
            sample: The source data.
            rng: Unused; the renaming is fixed.

        Returns:
            The data with the classes reversed.
        """
        classes = sorted(sample.labels.unique())
        self.mapping = dict(zip(classes, reversed(classes), strict=True))
        return dataclasses.replace(
            sample, labels=sample.labels.map(self.mapping)
        )

    def restore(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Maps the renamed classes back.

        Args:
            predictions: Classes predicted under the new names.

        Returns:
            The same classes under the original names.
        """
        return pandas.Series(predictions).map(self.mapping).to_numpy()


class Retarget(Relation):
    """A regression target replaced by 2y + 1."""

    label = "retarget"
    kinds = diagnostics.REGRESSION_ONLY

    def holds(self, final: Any) -> bool:
        """Whether the learner's fit scales with its target.

        Args:
            final: The learner.

        Returns:
            True for the regressors in `EQUIVARIANT`.
        """
        return isinstance(final, EQUIVARIANT)

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Rescales the development target.

        Args:
            sample: The source data.
            rng: Unused.

        Returns:
            The data with the target doubled plus one.
        """
        return dataclasses.replace(sample, labels=2.0 * sample.labels + 1.0)

    def restore(self, predictions: numpy.ndarray) -> numpy.ndarray:
        """Undoes the rescale.

        Args:
            predictions: Values predicted on the rescaled target.

        Returns:
            `(predictions - 1) / 2`.
        """
        return (numpy.asarray(predictions, dtype=float) - 1.0) / 2.0


class Rescale(Relation):
    """Numeric columns replaced by 2x + 1, for order-only learners.

    Attributes:
        numeric: The numeric feature columns.
        invariant: Whether the learner is declared scale-invariant; None
            decides by its class (`ORDINAL`).
    """

    label = "rescale"

    def __init__(
        self, numeric: tuple[str, ...], invariant: bool | None = None
    ) -> None:
        """Stores the numeric columns and any declaration.

        Args:
            numeric: The columns to rescale.
            invariant: Declared scale invariance, None to decide by class.
        """
        self.numeric = numeric
        self.invariant = invariant

    def holds(self, final: Any) -> bool:
        """Whether the learner splits on value order only.

        Args:
            final: The learner.

        Returns:
            The declaration when there is one, else True for trees and the
            tree ensembles in `ORDINAL`; False without a numeric column.
        """
        if not self.numeric:
            return False
        if self.invariant is not None:
            return self.invariant
        return isinstance(final, ORDINAL)

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Rescales the numeric columns of both row sets.

        Args:
            sample: The source data.
            rng: Unused.

        Returns:
            The data with every numeric column doubled plus one.
        """
        columns = list(self.numeric)
        reference, features = sample.reference.copy(), sample.features.copy()
        reference[columns] = 2.0 * reference[columns] + 1.0
        features[columns] = 2.0 * features[columns] + 1.0
        return dataclasses.replace(
            sample, reference=reference, features=features
        )


class Duplicate(Relation):
    """Every development row twice, for learners that read row shares."""

    label = "duplicate"

    def holds(self, final: Any) -> bool:
        """Whether doubling every row leaves the fit unchanged.

        Args:
            final: The learner.

        Returns:
            True for Gaussian naive Bayes (means, variances and priors are
            shares) and a decision tree with the default size limits (one
            row per leaf, two per split); a bootstrap ensemble, a
            regularized or a neighbour learner changes.
        """
        if isinstance(final, naive_bayes.GaussianNB):
            return True
        return isinstance(final, tree.BaseDecisionTree) and (
            final.min_samples_leaf == LEAF and final.min_samples_split == SPLIT
        )

    def morph(self, sample: Sample, rng: numpy.random.Generator) -> Sample:  # noqa: ARG002 -- Relation.morph
        """Stacks the development rows on themselves.

        Args:
            sample: The source data.
            rng: Unused.

        Returns:
            The data with every development row twice.
        """
        return dataclasses.replace(
            sample,
            reference=pandas.concat(
                [sample.reference, sample.reference], ignore_index=True
            ),
            labels=pandas.concat(
                [sample.labels, sample.labels], ignore_index=True
            ),
        )


class Metamorphic(probe.Probe):
    """A5: refits under every metamorphic relation must agree with the source.

    Catalogue id A5 of plan/research/ml_testing.md section 2.1, after the
    metamorphic testing of classifiers by Xie et al. [3] and Saha and
    Kanewala [4], the ML testing survey [1] and the mapping study [177].
    Each applicable relation's disagreement rate on the evaluation rows
    gets a Clopper-Pearson interval at a Bonferroni level over the
    relations, held to a ceiling of `slack` plus the seed noise (the
    disagreement of two refits that differ only in their seeds, 0 for a
    learner without one). The verdict reports the relation nearest to, or
    furthest past, its bar. The research places A5 in the package test
    suite rather than every project; the cost class says what it costs
    (a handful of refits), the lineup is decided in wiring. Seed
    distribution equality for stochastic learners, the research's last
    relation, is not implemented here (it needs many refits per seed).

    Attributes:
        slack: Share of evaluation rows on which a relation may disagree
            beyond the seed noise, 0.01: the B1 flip ceiling, since a
            relation broken on fewer rows cannot be told from tie-breaking
            at exact ties and stopping tolerances of iterative solvers.
        spread: For regression, two values agree within 0.001 standard
            deviations of the source predictions: ten times the default
            stopping tolerance (1e-4) of scikit-learn's iterative solvers,
            so a relation that holds exactly is never failed by them.
        invariant: Declared scale invariance of the learner (None decides
            by its class).
    """

    name = "metamorphic"
    ids = ("A5",)
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.MID
    citations = ("[3]", "[4]", "[1]", "[177]")
    tasks = invariance.Change.covered()
    passes = 10.0
    units = 10
    slack: ClassVar[float] = 0.01
    spread: ClassVar[float] = 1e-3

    def __init__(self, invariant: bool | None = None) -> None:
        """Stores a declared scale invariance, if any.

        Args:
            invariant: Whether the learner is scale-invariant; None
                decides by its class.
        """
        self.invariant = invariant

    def relations(
        self, inputs: diagnostics.Input
    ) -> tuple[tuple[Relation, ...], tuple[str, ...]]:
        """The relations that hold for this task and learner.

        Args:
            inputs: The fitted model and its feature plan.

        Returns:
            Every relation defined for the task whose `holds` accepts the
            learner (the last step of a pipeline), and the labels of those
            defined for the task that it rejects (reported, not hidden).
        """
        estimator = inputs.estimator
        final = (
            estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
        )
        numeric = tuple(
            c for c in inputs.plan.numeric if c in inputs.features.columns
        )
        every = (
            Repeat(),
            Rows(),
            Columns(),
            Constant(),
            Relabel(),
            Retarget(),
            Rescale(numeric, self.invariant),
            Duplicate(),
        )
        defined = [r for r in every if inputs.task in r.kinds]
        return (
            tuple(r for r in defined if r.holds(final)),
            tuple(r.label for r in defined if not r.holds(final)),
        )

    def reseeded(self, inputs: diagnostics.Input) -> Any:
        """The unfitted learner with every seed moved on by one.

        Args:
            inputs: The fitted model and the run's seed.

        Returns:
            A clone whose integer `random_state` parameters are each one
            more, and whose unset ones are `seed + 1`, or None when the
            learner has none.
        """
        params = inputs.estimator.get_params(deep=True)
        moved = {
            key: value + 1 if isinstance(value, int) else inputs.seed + 1
            for key, value in params.items()
            if key.endswith("random_state")
        }
        if not moved:
            return None
        return cast(
            "models.Estimator", base.clone(inputs.estimator)
        ).set_params(**moved)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits under every relation and counts disagreeing rows.

        Args:
            inputs: The fitted model, development and evaluation rows.

        Returns:
            Fail when a relation's disagreement lower bound is past its
            bar, else pass; unassessable without development labels or
            when the learner cannot be refitted; truncated when the
            deadline cuts the refits short.
        """
        if inputs.reference is None or inputs.labels is None:
            return self.refuse("no development rows and labels to refit on")
        sample = Sample(
            reference=inputs.reference.reset_index(drop=True),
            labels=inputs.labels.reset_index(drop=True),
            features=inputs.features,
        )
        try:
            source = sample.predict(inputs.estimator)
        except Exception as error:  # noqa: BLE001 # handled: unassessable
            return self.refuse(
                f"the learner cannot be refitted ({type(error).__name__})"
            )
        change = invariance.Change.build(inputs.task, self.spread)
        reseeded = self.reseeded(inputs)
        relations, inapplicable = self.relations(inputs)
        planned = len(relations) + 2
        rng = numpy.random.default_rng(inputs.seed)
        noise = 0.0
        if reseeded is not None:
            cut = self.cutoff(inputs, done=1, planned=planned)
            if cut is not None:
                return cut
            noise = float(
                change.differs(source, sample.predict(reseeded)).mean()
            )
        found: dict[str, Outcome] = {}
        for done, relation in enumerate(relations, start=2):
            cut = self.cutoff(
                inputs, done=done, planned=planned, detail={"noise": noise}
            )
            if cut is not None:
                return cut
            follow = relation.morph(sample, rng)
            try:
                predicted = relation.restore(follow.predict(inputs.estimator))
            except Exception as error:  # noqa: BLE001 # handled: listed
                logger.debug("%s refit failed: %s", relation.label, error)
                found[relation.label] = Outcome(error=type(error).__name__)
                continue
            moved = change.differs(source, predicted)
            found[relation.label] = Outcome(
                disagree=int(moved.sum()), rows=len(moved)
            )
        return self.conclude(found, noise, len(relations), inapplicable)

    def conclude(
        self,
        found: Mapping[str, Outcome],
        noise: float,
        count: int,
        inapplicable: tuple[str, ...] = (),
    ) -> verdict.Verdict:
        """Holds each relation's disagreement to its bar.

        Args:
            found: Each relation's outcome.
            noise: The seed noise.
            count: Relations applied (the Bonferroni divisor).
            inapplicable: Relations of the task the learner rejects.

        Returns:
            Fail when the relation furthest past its bar breaches it;
            otherwise unassessable when a follow-up refit raised (a
            relation that cannot be checked is not a pass) or when no
            relation could be scored; else pass.
        """
        level = 1.0 - (1.0 - probe.LEVEL) / max(count, 1)
        bar = verdict.Ceiling(name="slack", value=self.slack + noise)
        relations: dict[str, Mapping[str, object]] = {}
        worst: tuple[float, str, probe.Interval] | None = None
        for label, outcome in found.items():
            if outcome.error:
                relations[label] = {"error": outcome.error}
                continue
            interval = probe.Interval.exact(
                outcome.disagree, outcome.rows, level
            )
            relations[label] = {
                "disagree": outcome.disagree,
                "rows": outcome.rows,
                "low": interval.low,
                "high": interval.high,
            }
            if interval.low is None or interval.high is None:
                raise errors.ScmleError("an exact interval came without bounds")
            margin = float(interval.low) - bar.value
            if worst is None or margin > worst[0]:
                worst = (margin, label, interval)
        detail = {
            "relations": relations,
            "noise": noise,
            "level": level,
            "inapplicable": list(inapplicable),
        }
        if worst is None:
            return self.refuse("no relation could be refitted", detail)
        interval = worst[2]
        if interval.low is None or interval.high is None:
            raise errors.ScmleError("an exact interval came without bounds")
        breached = bar.breached(float(interval.low), float(interval.high))
        raised = sorted(k for k, outcome in found.items() if outcome.error)
        logger.info("metamorphic: deciding relation %s", worst[1])
        if raised and not breached:
            return self.issue(
                verdict.Status.UNASSESSABLE,
                statistic=interval.estimate,
                low=interval.low,
                high=interval.high,
                threshold=bar,
                reason=f"refits raised under relations {raised}",
                detail={**detail, "deciding": worst[1]},
            )
        return self.issue(
            verdict.Status.FAIL if breached else verdict.Status.PASS,
            statistic=interval.estimate,
            low=interval.low,
            high=interval.high,
            threshold=bar,
            detail={**detail, "deciding": worst[1]},
        )
