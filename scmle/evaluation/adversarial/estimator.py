"""The bridge from a fitted scmle estimator to the ART estimators attacks need.

ART [73] attacks numpy arrays; scmle estimators read frames and include
their preprocessing. A `decisions.Decision` says what an attack tries to
change (the predicted class, or a thresholded score for regression,
ranking, survival, ordinal and forecasting models); a `Bridge` wraps it
for ART, routed by capability (D0):

- a scikit-learn logistic regression on numeric columns gets gradients
  (`Linear`);
- a single decision tree gets the tree attack (`Tree`);
- scikit-learn forests and boosters, XGBoost and LightGBM get ART's tree
  wrappers for verification (`Forest`, `Xgboost`, `Lightgbm`);
- anything else is a black box (`Opaque`).

Every bridge also carries `box`, the black-box view in scaled units every
hard-label attack can use. No bridge is neural yet: scmle's Keras models
run on the PyTorch backend in a worker process, and wrapping them in ART's
PyTorch classifier is not implemented, so the attacks that need a network
refuse with that reason. `Conformance` is the D0 test: the bridge must
reproduce the native predictions.
"""

import abc
from collections.abc import Iterator
import contextlib
import copy
import logging
import sys
from typing import Any
from typing import ClassVar
from typing import Self
import warnings

import numpy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import tree

from scmle.evaluation import diagnostics
from scmle.evaluation.adversarial import constraints
from scmle.evaluation.adversarial import decisions
from scmle.evaluation.holistic import library
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Bridge(abc.ABC):
    """A decision wrapped for ART, routed by the estimator's capabilities.

    Subclasses declare `order` (lower is tried first) and register; `wrap`
    picks the first whose `accepts` holds.

    Attributes:
        kinds: Every registered subclass, by `order`.
        order: Routing priority.
        gradient: Whether `model` has loss and class gradients.
        branch: Whether `model` is a single tree for the tree attack.
        trees: Whether `model` exposes its trees for verification.
        decision: The decision attacked.
        constraints: The feasibility filter.
        box: The black-box ART classifier in scaled units.
        model: The white-box ART estimator (`box` for a black box).
    """

    kinds: ClassVar[list[type["Bridge"]]] = []
    order: ClassVar[int]
    gradient: ClassVar[bool] = False
    branch: ClassVar[bool] = False
    trees: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `order`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "order" in vars(cls):
            Bridge.kinds = sorted(
                [k for k in Bridge.kinds if k.__qualname__ != cls.__qualname__]
                + [cls],
                key=lambda kind: kind.order,
            )

    def __init__(
        self, decision: decisions.Decision, rules: constraints.Constraints
    ) -> None:
        """Wraps a decision.

        Args:
            decision: The decision attacked.
            rules: The feasibility filter in the same space.
        """
        self.decision = decision
        self.constraints = rules
        blackbox = library.Library.load(
            "art.estimators.classification.blackbox"
        )
        self.box = blackbox.BlackBoxClassifier(
            decision.scores,
            (decision.space.width,),
            decision.classes,
            clip_values=rules.clip(),
        )
        self.model = self.build()

    @classmethod
    def wrap(cls, inputs: diagnostics.Input) -> Self:
        """The bridge of a fitted candidate, routed by capability.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            The first registered bridge that accepts the estimator.
        """
        decision = decisions.Decision.build(inputs)
        rules = constraints.Constraints.infer(decision.space, inputs)
        kind = next(k for k in Bridge.kinds if k.accepts(decision))
        logger.debug("bridge: %s for %s", kind.__name__, inputs.task.value)
        return kind(decision, rules)

    @classmethod
    @abc.abstractmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether this bridge can wrap the decision's estimator.

        Args:
            decision: The decision.

        Returns:
            True when the subclass applies.
        """

    @abc.abstractmethod
    def build(self) -> Any:
        """Builds the white-box ART estimator.

        Returns:
            The ART estimator.
        """

    @staticmethod
    @contextlib.contextmanager
    def seeded(seed: int) -> Iterator[None]:
        """Seeds numpy's global generator for ART, then restores it.

        ART attacks draw from numpy's global generator; seeding it from
        the run seed makes an attack reproducible without leaving the
        caller's generator changed. Inside, scikit-learn's warning that a
        model fitted on a frame reads an array (ART passes arrays to the
        raw tree wrappers) is silenced: the columns are in fitted order.

        Args:
            seed: The run seed.

        Yields:
            Nothing; the body runs seeded.
        """
        state = numpy.random.get_state()  # noqa: NPY002 -- ART reads the global generator
        numpy.random.seed(seed)  # noqa: NPY002 -- ART reads the global generator
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="X does not have valid feature names"
                )
                yield
        finally:
            numpy.random.set_state(state)  # noqa: NPY002 -- restores it

    def inner(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """Maps scaled rows to the units `model` reads.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            The rows `model` takes; scaled rows unless overridden.
        """
        return matrix

    def outer(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Maps rows in `model`'s units back to the scaled space.

        Args:
            rows: Rows in the units `model` reads.

        Returns:
            Scaled rows; the rows themselves unless overridden.
        """
        return rows

    def loose(self) -> Any:
        """The black box without clip values, in scaled units.

        ART 1.20's ZOO reads clip values as scalars and breaks on the
        per-column ranges `box` carries; its output is projected onto the
        ranges by the feasibility repair instead.

        Returns:
            An unclipped black-box classifier.
        """
        blackbox = library.Library.load(
            "art.estimators.classification.blackbox"
        )
        return blackbox.BlackBoxClassifier(
            self.decision.scores,
            (self.decision.space.width,),
            self.decision.classes,
        )

    def rawbox(self) -> Any:
        """The black-box classifier in raw units, for an all-numeric space.

        Returns:
            A classifier that reads raw rows.
        """
        space = self.decision.space
        low, high = self.constraints.clip()
        blackbox = library.Library.load(
            "art.estimators.classification.blackbox"
        )
        return blackbox.BlackBoxClassifier(
            lambda rows: self.decision.scores(space.scaled(rows)),
            (space.width,),
            self.decision.classes,
            clip_values=(space.raw(low[None])[0], space.raw(high[None])[0]),
        )


class Linear(Bridge):
    """A scikit-learn logistic regression on numeric columns, with gradients.

    The model is copied into the scaled space exactly (coefficients times
    scale, intercept plus coefficients at the centre), so ART's analytic
    gradients are gradients in scaled units.
    """

    order = 0
    gradient = True

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether the estimator is a logistic regression on numbers.

        Args:
            decision: The decision.

        Returns:
            True for a `LogisticRegression` on an all-numeric space.
        """
        return decision.space.plain and isinstance(
            decision.estimator, linear_model.LogisticRegression
        )

    def build(self) -> Any:
        """Copies the model into scaled units and wraps it.

        Returns:
            ART's logistic regression on the scaled copy.
        """
        source = self.decision.estimator
        space = self.decision.space
        scaled = copy.deepcopy(source)
        scaled.coef_ = source.coef_ * numpy.asarray(space.scale)
        scaled.intercept_ = source.intercept_ + source.coef_ @ numpy.asarray(
            space.center
        )
        if hasattr(scaled, "feature_names_in_"):
            del scaled.feature_names_in_
        scikitlearn = library.Library.load(
            "art.estimators.classification.scikitlearn"
        )
        return scikitlearn.ScikitlearnLogisticRegression(
            model=scaled, clip_values=self.constraints.clip()
        )


class Raw(Bridge):
    """A bridge whose white-box model reads raw (unscaled) numeric rows."""

    def inner(self, matrix: numpy.ndarray) -> numpy.ndarray:
        """Maps scaled rows to raw units.

        Args:
            matrix: Rows in the scaled space.

        Returns:
            The rows in raw units.
        """
        return self.decision.space.raw(matrix)

    def outer(self, rows: numpy.ndarray) -> numpy.ndarray:
        """Maps raw rows to scaled units.

        Args:
            rows: Rows in raw units.

        Returns:
            The rows in the scaled space.
        """
        return self.decision.space.scaled(rows)


class Tree(Raw):
    """A single scikit-learn decision tree, for ART's tree attack (D1)."""

    order = 1
    branch = True

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether the estimator is one decision tree on numbers.

        Args:
            decision: The decision.

        Returns:
            True for a `DecisionTreeClassifier` on an all-numeric space.
        """
        return decision.space.plain and isinstance(
            decision.estimator, tree.DecisionTreeClassifier
        )

    def build(self) -> Any:
        """Wraps the tree.

        Returns:
            ART's decision tree classifier.
        """
        scikitlearn = library.Library.load(
            "art.estimators.classification.scikitlearn"
        )
        return scikitlearn.ScikitlearnDecisionTreeClassifier(
            model=self.decision.estimator
        )


class Forest(Raw):
    """A scikit-learn forest or gradient-boosting classifier on numbers."""

    order = 2
    trees = True
    families = (
        ensemble.RandomForestClassifier,
        ensemble.ExtraTreesClassifier,
        ensemble.GradientBoostingClassifier,
    )

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether the estimator is a scikit-learn tree ensemble on numbers.

        Args:
            decision: The decision.

        Returns:
            True for a forest or gradient-boosting classifier.
        """
        return decision.space.plain and isinstance(
            decision.estimator, cls.families
        )

    def build(self) -> Any:
        """Wraps the ensemble with ART's matching tree wrapper.

        Returns:
            ART's scikit-learn ensemble classifier.
        """
        scikitlearn = library.Library.load(
            "art.estimators.classification.scikitlearn"
        )
        return scikitlearn.SklearnClassifier(model=self.decision.estimator)


class Library(Raw):
    """A booster from an optional library, recognised without importing it.

    Attributes:
        package: The library's module name.
        family: The classifier class name in it.
    """

    package: ClassVar[str]
    family: ClassVar[str]

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether the estimator is the library's classifier on numbers.

        The library is only looked up in the loaded modules: a fitted
        model of it means it is loaded.

        Args:
            decision: The decision.

        Returns:
            True for the library's classifier on an all-numeric space.
        """
        module = sys.modules.get(cls.package)
        family = getattr(module, cls.family, None)
        return (
            family is not None
            and decision.space.plain
            and isinstance(decision.estimator, family)
        )


class Xgboost(Library):
    """An XGBoost classifier, wrapped by ART's XGBoost classifier."""

    order = 3
    trees = True
    package = "xgboost"
    family = "XGBClassifier"

    def build(self) -> Any:
        """Wraps the booster.

        Returns:
            ART's XGBoost classifier.
        """
        xgboost = library.Library.load("art.estimators.classification.xgboost")
        return xgboost.XGBoostClassifier(
            model=self.decision.estimator,
            nb_features=self.decision.space.width,
            nb_classes=self.decision.classes,
        )


class Lightgbm(Library):
    """A multiclass LightGBM classifier, wrapped by ART's LightGBM classifier.

    ART 1.20 reads the class count from the booster, which holds one
    output for a binary model, and refuses it; a binary LightGBM model is
    therefore a black box (`Opaque`).
    """

    order = 4
    trees = True
    package = "lightgbm"
    family = "LGBMClassifier"

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:
        """Whether the estimator is a multiclass LightGBM classifier.

        Args:
            decision: The decision.

        Returns:
            True for a LightGBM classifier of three or more classes.
        """
        return decision.classes > decisions.FEWEST and super().accepts(decision)

    def build(self) -> Any:
        """Wraps the fitted booster.

        Returns:
            ART's LightGBM classifier.
        """
        lightgbm = library.Library.load(
            "art.estimators.classification.lightgbm"
        )
        return lightgbm.LightGBMClassifier(
            model=self.decision.estimator.booster_
        )


class Opaque(Bridge):
    """Any other estimator: a black box in scaled units."""

    order = 9

    @classmethod
    def accepts(cls, decision: decisions.Decision) -> bool:  # noqa: ARG003 -- Bridge.accepts
        """Every decision can be a black box.

        Args:
            decision: The decision (unused).

        Returns:
            True.
        """
        return True

    def build(self) -> Any:
        """The black box is the white-box model too.

        Returns:
            `box`.
        """
        return self.box


class Hop:
    """A decision-based attack started from seeded points, so a run replays.

    ART's HopSkipJump and Boundary attacks draw each row's first
    adversarial point from an unseeded `numpy.random.RandomState()`, so
    the same seed gave other perturbations on every run. `generate` draws
    those points first, from numpy's global generator, which
    `Bridge.seeded` has seeded, and hands them to the attack as
    `x_adv_init` (the Boundary attack calls `starts` itself, in
    `blackbox.Boundary.craft`).

    Attributes:
        attack: ART's HopSkipJump or Boundary attack on `bridge.box`.
        bridge: The bridge attacked.
        tries: Uniform draws per row for a starting point.
    """

    def __init__(self, attack: Any, bridge: Bridge, tries: int) -> None:
        """Holds the attack and where it draws its starting points.

        Args:
            attack: ART's HopSkipJump or Boundary attack.
            bridge: The bridge attacked.
            tries: Uniform draws per row, the attack's own `init_size`.
        """
        self.attack = attack
        self.bridge = bridge
        self.tries = tries

    def generate(self, x: numpy.ndarray, mask: numpy.ndarray) -> numpy.ndarray:
        """Attacks rows from seeded starting points.

        Args:
            x: The rows, scaled (ART's argument name).
            mask: 1.0 where a column may move, per row.

        Returns:
            The adversarial rows, scaled.
        """
        return self.attack.generate(
            x=x, mask=mask, x_adv_init=self.starts(x, mask)
        )

    def starts(
        self, matrix: numpy.ndarray, mask: numpy.ndarray
    ) -> numpy.ndarray:
        """One starting point per row: the first draw that changes it.

        Up to `tries` uniform points in the clip box, immutable columns
        kept at the row's values, as ART draws them. A row no draw changes
        keeps itself, and ART then searches for it as before.

        Args:
            matrix: The rows, scaled.
            mask: 1.0 where a column may move, per row.

        Returns:
            The starting points, one per row.
        """
        low, high = self.bridge.constraints.clip()
        decision = self.bridge.decision
        clean = decision.labels(matrix)
        found = matrix.copy()
        pending = numpy.ones(len(matrix), dtype=bool)
        for step in range(self.tries):  # noqa: B007 -- one draw per step
            if not pending.any():
                break
            drawn = numpy.random.uniform(low, high, size=matrix.shape)  # noqa: NPY002 -- Bridge.seeded seeded it
            drawn = drawn * mask + matrix * (1 - mask)
            changed = pending & (decision.labels(drawn) != clean)
            found[changed] = drawn[changed]
            pending &= ~changed
        return found


class Conformance(probe.Probe):
    """D0: the ART bridge must reproduce the native predictions [73].

    Two deviations are measured on the evaluation rows: the decision read
    through the scaled space against the native `predict_proba` (or the
    native thresholded decision), and the white-box ART model against the
    decision on the same rows rounded to ART's float32
    (`art.config.ART_NUMPY_DTYPE`). The larger is held to `tolerance`; a
    mismatched clip, scaling or preprocessing exceeds it. The rows whose
    native decision the float32 rounding itself changes are reported as
    `rounded` (a tree split within 1e-7 of a value): every ART attack sees
    those rows through the rounding. Capability routing is checked by the
    attacks themselves, which refuse a bridge without the capability they
    need.

    Attributes:
        tolerance: Ceiling on the largest absolute score difference, 1e-5.
            Derivation: on the same inputs a correct bridge differs from
            the native model by round-off: about 1e-8 on the planted
            logistic problems, and near 1e-6 for XGBoost and LightGBM,
            which score in float32 (relative precision 1.2e-7). 1e-5 sits
            above both and far below the shift a wrong centre or scale
            causes (of the order of the probabilities themselves).
    """

    name = "evasion_conformance"
    ids = ("D0",)
    axis = verdict.Axis.EVASION
    cost = verdict.Cost.CHEAP
    citations = ("[73]",)
    tasks = decisions.DECIDED
    family = "evasion"
    passes = 3.0
    tolerance: ClassVar[float] = 1e-5

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Compares the bridge's predictions with the native ones.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Pass when every score agrees within `tolerance`.
        """
        bridge = Bridge.wrap(inputs)
        decision = bridge.decision
        if reason := decision.problem():
            return self.refuse(reason)
        matrix = decision.space.matrix(inputs.features)
        keep = ~numpy.isnan(matrix).any(axis=1)
        if not keep.any():
            return self.refuse("every evaluation row has a missing value")
        matrix = matrix[keep]
        rows = inputs.features[keep]
        native = decision.direct(rows)
        through = decision.scores(matrix)
        config = library.Library.load("art.config")
        read = bridge.inner(matrix).astype(config.ART_NUMPY_DTYPE)
        seen = bridge.outer(read.astype(float))
        with bridge.seeded(inputs.seed):
            white = numpy.asarray(bridge.model.predict(read))
        gap = max(
            float(numpy.max(numpy.abs(through - native))),
            float(numpy.max(numpy.abs(white - decision.scores(seen)))),
        )
        rounded = decision.labels(seen) != decision.labels(matrix)
        detail = {
            "bridge": type(bridge).__name__.lower(),
            "decision": decision.meaning,
            "rows": int(keep.sum()),
            "gradient": bridge.gradient,
            "rounded": int(rounded.sum()),
        }
        return self.decide(
            probe.Interval(estimate=gap, low=gap, high=gap),
            verdict.Ceiling(name="tolerance", value=self.tolerance),
            detail,
        )
