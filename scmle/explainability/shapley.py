"""The Shapley explainers every explanation test reads (H0 [135] [136]).

ml_testing.md section 2.8: TreeSHAP (exact) for tree models, a
permutation explainer for any other model. Every attribution declares its
mode (interventional, "true to the model", or observational, "true to the
data"; row H16) and the link space its values add up in (row H1).

- `Link` names the output space an attribution adds up in and computes the
  model's output there from the estimator's own API, so the additivity
  check (`sanity.Additivity`) never takes the explainer's word for it.
- `Attribution` is the record every explainer returns: values per row,
  feature and output, the base value and the link.
- `Explainer` is the base of `Tree` (shap's TreeExplainer) and
  `Permutation` (shap's PermutationExplainer over an independent masker);
  `Explainer.choose` picks the first registered one that serves a model.

The probes live in `sanity` (H0, H1, H7, H15) and `faithfulness` (H4, H5,
H17).
"""

import abc
import dataclasses
import enum
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
import shap

from scmle.contracts import tasks
from scmle.evaluation import diagnostics

logger = logging.getLogger(__name__)

# The tasks an attribution's output is defined for: class probabilities or
# margins (binary, multiclass) and the predicted value (regression).
TASKS = diagnostics.CLASSIFICATION | diagnostics.REGRESSION_ONLY
# Smallest probability the logit link reads, so a saturated score maps to
# a finite log-odds. Derivation: 1e-15 is about five float64 epsilons
# (2.2e-16), the smallest gap from 0 or 1 a probability can carry exactly.
CLIP = 1e-15


class Mode(enum.StrEnum):
    """What an attribution is true to (ml_testing.md row H16).

    `INTERVENTIONAL` breaks feature dependence by drawing absent features
    from a background sample (true to the model); `OBSERVATIONAL` keeps it
    by conditioning on the present features (true to the data), which only
    TreeSHAP's path-dependent algorithm does exactly.
    """

    INTERVENTIONAL = "interventional"
    OBSERVATIONAL = "observational"


class Link(abc.ABC):
    """The output space an attribution's values add up in.

    A subclass that declares `name` registers itself. `output` is the
    `tree_output` shap reports for a tree model whose raw output is in this
    space; `natural` marks the space a model-agnostic explainer explains
    for its tasks.

    Attributes:
        name: The stored name of the link.
        output: shap's `tree_output` for this space ("" when none).
        tasks: The tasks the space is defined for.
        natural: Whether a model-agnostic explainer explains this space.
        registry: Every concrete subclass, in definition order.
    """

    name: ClassVar[str]
    output: ClassVar[str] = ""
    tasks: ClassVar[frozenset[tasks.Task]]
    natural: ClassVar[bool] = False
    registry: ClassVar[list[type["Link"]]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Link.registry.append(cls)

    @classmethod
    def find(cls, output: str, task: tasks.Task) -> "Link | None":
        """The link of a shap tree output for a task.

        Args:
            output: shap's `tree_output` of the explained model.
            task: The task type.

        Returns:
            An instance of the matching link, None when none matches.
        """
        for kind in Link.registry:
            if kind.output == output and task in kind.tasks:
                return kind()
        return None

    @classmethod
    def default(cls, task: tasks.Task) -> "Link | None":
        """The link a model-agnostic explainer explains for a task.

        Args:
            task: The task type.

        Returns:
            An instance of the natural link, None when the task has none.
        """
        for kind in Link.registry:
            if kind.natural and task in kind.tasks:
                return kind()
        return None

    @abc.abstractmethod
    def apply(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The model's output in this space, from its own API.

        Args:
            estimator: The fitted model.
            frame: Rows to score.

        Returns:
            One row per input row, one column per explained output.
        """

    @abc.abstractmethod
    def loss(
        self, estimator: Any, frame: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """The per-row loss of the model in the link's task.

        Args:
            estimator: The fitted model.
            frame: Rows to score.
            target: Their labels or values.

        Returns:
            One loss per row: cross-entropy of the true class for a
            classifier, squared error for a regressor.
        """

    def select(self, values: numpy.ndarray) -> numpy.ndarray:
        """Keeps the outputs this link explains from an explainer's array.

        Args:
            values: An array whose last axis holds the explainer's outputs.

        Returns:
            The array unchanged (a subclass may keep fewer outputs).
        """
        return values


class Probability(Link):
    """Class probabilities: the positive class of a binary model, else all.

    Attributes:
        name: "probability".
    """

    name = "probability"
    output = "probability"
    tasks = diagnostics.CLASSIFICATION
    natural = True

    def apply(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The predicted class probabilities.

        Args:
            estimator: The fitted classifier.
            frame: Rows to score.

        Returns:
            The positive-class column for two classes, else every class.
        """
        return self.select(numpy.asarray(estimator.predict_proba(frame)))

    def loss(
        self, estimator: Any, frame: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Minus the log probability of each row's true class.

        Args:
            estimator: The fitted classifier.
            frame: Rows to score.
            target: Their classes.

        Returns:
            One loss per row; a class the model never saw scores as
            probability `CLIP`.
        """
        probabilities = numpy.asarray(estimator.predict_proba(frame))
        index = pandas.Index(estimator.classes_).get_indexer(target.to_numpy())
        rows = numpy.arange(len(frame))
        picked = probabilities[rows, numpy.maximum(index, 0)]
        picked = numpy.where(index >= 0, picked, CLIP)
        return -numpy.log(numpy.clip(picked, CLIP, 1.0))

    def select(self, values: numpy.ndarray) -> numpy.ndarray:
        """Keeps only the positive class of a two-class output.

        The two class probabilities sum to one, so the second (the
        positive class, `diagnostics.Input.positive`) carries all of it.

        Args:
            values: An array whose last axis holds one output per class.

        Returns:
            The last output alone when there are two, else every output.
        """
        if values.shape[-1] == 2:  # noqa: PLR2004 -- two classes
            return values[..., 1:]
        return values


class Logit(Link):
    """The log-odds of the positive class of a binary model.

    Attributes:
        name: "logit".
    """

    name = "logit"
    output = "log_odds"
    tasks = diagnostics.BINARY_ONLY

    def apply(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The log-odds of the predicted positive-class probability.

        Args:
            estimator: The fitted binary classifier.
            frame: Rows to score.

        Returns:
            One column, probabilities clipped to [`CLIP`, 1 - `CLIP`].
        """
        positive = numpy.asarray(estimator.predict_proba(frame))[:, 1]
        clipped = numpy.clip(positive, CLIP, 1.0 - CLIP)
        return numpy.log(clipped / (1.0 - clipped))[:, None]

    def loss(
        self, estimator: Any, frame: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Cross-entropy of the true class, as `Probability.loss`.

        Args:
            estimator: The fitted binary classifier.
            frame: Rows to score.
            target: Their classes.

        Returns:
            One loss per row.
        """
        return Probability().loss(estimator, frame, target)


class Value(Link):
    """The predicted value of a regression model.

    Attributes:
        name: "value".
    """

    name = "value"
    output = "raw_value"
    tasks = diagnostics.REGRESSION_ONLY
    natural = True

    def apply(self, estimator: Any, frame: pandas.DataFrame) -> numpy.ndarray:
        """The prediction.

        Args:
            estimator: The fitted regressor.
            frame: Rows to score.

        Returns:
            One column.
        """
        return numpy.asarray(estimator.predict(frame), dtype=float)[:, None]

    def loss(
        self, estimator: Any, frame: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """The squared error of each row.

        Args:
            estimator: The fitted regressor.
            frame: Rows to score.
            target: Their values.

        Returns:
            One loss per row.
        """
        predicted = self.apply(estimator, frame)[:, 0]
        return (target.to_numpy(dtype=float) - predicted) ** 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Attribution:
    """Shapley values of some rows, and what they add up to.

    Attributes:
        phi: The Shapley values, shape (rows, features, outputs).
        base: The base value of each row and output, shape (rows, outputs).
        features: The feature names, in column order.
        link: The space the values add up in.
        method: The explainer's name.
        mode: What the values are true to.
    """

    phi: numpy.ndarray
    base: numpy.ndarray
    features: tuple[str, ...]
    link: Link
    method: str
    mode: Mode

    @classmethod
    def shape(cls, values: Any, base: Any, link: Link, **fields: Any) -> Self:
        """Brings an explainer's arrays to (rows, features, outputs).

        Args:
            values: The explainer's values, 2-D for one output or 3-D.
            base: Its base values, 1-D for one output or 2-D.
            link: The space the values add up in; it keeps its outputs.
            **fields: `features`, `method` and `mode`.

        Returns:
            The attribution.
        """
        values = numpy.asarray(values, dtype=float)
        base = numpy.asarray(base, dtype=float)
        if values.ndim == 2:  # noqa: PLR2004 -- one output
            values = values[:, :, None]
        base = numpy.broadcast_to(
            base.reshape(len(values), -1), (len(values), values.shape[2])
        )
        return cls(
            phi=link.select(values),
            base=link.select(numpy.array(base)),
            link=link,
            **fields,
        )

    @classmethod
    def join(cls, parts: list["Attribution"]) -> Self:
        """Stacks the attributions of consecutive chunks of rows.

        Args:
            parts: At least one attribution, all from one explainer.

        Returns:
            One attribution over every chunk's rows.
        """
        first = parts[0]
        return cls(
            phi=numpy.concatenate([part.phi for part in parts]),
            base=numpy.concatenate([part.base for part in parts]),
            features=first.features,
            link=first.link,
            method=first.method,
            mode=first.mode,
        )

    def total(self) -> numpy.ndarray:
        """What the attribution says the model output is.

        Returns:
            The base value plus the sum of the values, (rows, outputs).
        """
        return self.base + self.phi.sum(axis=1)

    def residual(
        self, estimator: Any, frame: pandas.DataFrame
    ) -> numpy.ndarray:
        """The additivity residual of each row, in the declared link space.

        Args:
            estimator: The explained model.
            frame: The explained rows, in attribution order.

        Returns:
            The largest |f(x) - (phi0 + sum phi)| over outputs, per row,
            where f(x) comes from the estimator through `link`.
        """
        actual = self.link.apply(estimator, frame)
        return numpy.abs(actual - self.total()).max(axis=1)

    def magnitude(self) -> numpy.ndarray:
        """The mean |phi| of each feature over rows and outputs.

        Returns:
            One value per feature, in column order.
        """
        return numpy.abs(self.phi).mean(axis=(0, 2))

    def strength(self) -> numpy.ndarray:
        """The |phi| of each row and feature, summed over outputs.

        Returns:
            Shape (rows, features).
        """
        return numpy.abs(self.phi).sum(axis=2)


class Explainer(abc.ABC):
    """Computes an `Attribution` for a fitted model.

    A subclass that declares `name` registers itself; `choose` tries them
    in `rank` order.

    Attributes:
        name: The explainer's stored name.
        rank: Order in which `choose` tries it, lowest first.
        registry: Every concrete subclass.
        mode: What the attributions are true to.
        seed: Seed of any sampling the explainer does (the diagnostic
            input's seed when `choose` builds it).
    """

    name: ClassVar[str]
    rank: ClassVar[int]
    registry: ClassVar[list[type["Explainer"]]] = []

    def __init__(
        self, mode: Mode = Mode.INTERVENTIONAL, *, seed: int = 0
    ) -> None:
        """Sets the mode and the seed.

        Args:
            mode: What the attributions are true to.
            seed: Seed of any sampling the explainer does.
        """
        self.mode = mode
        self.seed = seed

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that declares `name`.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Explainer.registry.append(cls)

    @classmethod
    def choose(
        cls, estimator: Any, mode: Mode, task: tasks.Task, *, seed: int = 0
    ) -> "Explainer":
        """The first explainer, by rank, that accepts and serves a model.

        Args:
            estimator: The fitted model.
            mode: What the attributions must be true to.
            task: The task type.
            seed: Seed of the chosen explainer's sampling.

        Returns:
            The first that accepts the model and does not refuse it (a
            tree output with no link falls through to `Permutation`); the
            last that accepts it when every one refuses, so its refusal
            is reported.
        """
        ranked = sorted(Explainer.registry, key=lambda kind: kind.rank)
        found = [
            kind(mode, seed=seed) for kind in ranked if kind.accepts(estimator)
        ]
        chosen = next(
            (item for item in found if not item.refusal(estimator, task)),
            found[-1],
        )
        logger.debug("explainer %s chosen", chosen.name)
        return chosen

    @classmethod
    @abc.abstractmethod
    def accepts(cls, estimator: Any) -> bool:
        """Whether the explainer can explain a model.

        Args:
            estimator: The fitted model.

        Returns:
            True when it can.
        """

    @abc.abstractmethod
    def refusal(self, estimator: Any, task: tasks.Task) -> str:
        """Why the explainer cannot serve a model, mode and task.

        Args:
            estimator: The fitted model.
            task: The task type.

        Returns:
            The named reason, "" when it can serve them.
        """

    @abc.abstractmethod
    def explain(
        self,
        estimator: Any,
        frame: pandas.DataFrame,
        background: pandas.DataFrame,
        task: tasks.Task,
    ) -> Attribution:
        """Attributes the model's output on some rows.

        Args:
            estimator: The fitted model.
            frame: Rows to explain.
            background: Rows absent features are drawn from.
            task: The task type.

        Returns:
            The attribution of every row of `frame`.
        """


class Tree(Explainer):
    """shap's TreeExplainer: exact Shapley values of a tree model.

    Interventional mode passes the background (absent features drawn from
    it); observational mode uses the path-dependent algorithm (absent
    features follow the training cover of each split). The link is the
    tree output shap reports (`Link.find`).

    Attributes:
        name: "tree".
    """

    name = "tree"
    rank = 0

    @classmethod
    def accepts(cls, estimator: Any) -> bool:
        """Whether shap's TreeExplainer reads the model.

        Args:
            estimator: The fitted model.

        Returns:
            True when TreeExplainer accepts it.
        """
        try:
            shap.TreeExplainer(estimator)
        except Exception:  # noqa: BLE001 -- shap's InvalidModelError is private
            # handled: any refusal means not a tree; the caller falls back
            return False
        return True

    def refusal(self, estimator: Any, task: tasks.Task) -> str:
        """Names a tree output with no link for the task.

        Args:
            estimator: The fitted tree model.
            task: The task type.

        Returns:
            The reason, "" when shap's tree output has a link.
        """
        output = shap.TreeExplainer(estimator).model.tree_output
        if Link.find(str(output), task) is None:
            return f"no link space for tree output {output} on {task.value}"
        return ""

    def explain(
        self,
        estimator: Any,
        frame: pandas.DataFrame,
        background: pandas.DataFrame,
        task: tasks.Task,
    ) -> Attribution:
        """Runs TreeSHAP in the declared mode.

        Args:
            estimator: The fitted tree model.
            frame: Rows to explain.
            background: Rows absent features are drawn from
                (interventional mode only).
            task: The task type.

        Returns:
            The attribution, in the link of shap's tree output.
        """
        observational = self.mode is Mode.OBSERVATIONAL
        explainer = shap.TreeExplainer(
            estimator,
            data=None if observational else background,
            feature_perturbation=(
                "tree_path_dependent" if observational else "interventional"
            ),
        )
        link = Link.find(str(explainer.model.tree_output), task)
        found = explainer(frame, check_additivity=False)
        return Attribution.shape(
            found.values,
            found.base_values,
            link,
            features=tuple(frame.columns),
            method=self.name,
            mode=self.mode,
        )


class Permutation(Explainer):
    """shap's PermutationExplainer over an independent masker.

    It explains any model in the task's natural link (`Link.default`),
    interventionally: absent features come from the background rows.
    shap draws the permutations from numpy's global generator, which its
    constructor reseeds with `seed`; the global state is restored after
    each call, so other users of that generator are not disturbed. Its
    values add up exactly, since each permutation telescopes from the base
    value to f(x). Non-numeric columns are passed to the masker as integer
    codes and decoded before the model sees them.

    Attributes:
        name: "permutation".
        permutations: Antithetic permutations per row, 10. Derivation:
            shap's default budget of 500 evaluations covers about 10
            permutations of a 24-feature row ((2d + 1) evaluations each);
            fixing the count instead of the budget keeps the variance of a
            value the same for every width.
    """

    name = "permutation"
    rank = 1
    permutations: ClassVar[int] = 10

    @classmethod
    def accepts(cls, estimator: Any) -> bool:
        """Every model with a prediction method is accepted.

        Args:
            estimator: The fitted model.

        Returns:
            True when it can predict.
        """
        return hasattr(estimator, "predict")

    def refusal(self, estimator: Any, task: tasks.Task) -> str:  # noqa: ARG002 -- Explainer.refusal
        """Names the observational mode, which needs a conditional sampler.

        Args:
            estimator: The fitted model.
            task: The task type.

        Returns:
            The reason, "" when the mode is interventional and the task
            has a natural link.
        """
        if self.mode is Mode.OBSERVATIONAL:
            return (
                "observational Shapley values need TreeSHAP's path-dependent "
                "algorithm; no conditional sampler exists for other models"
            )
        if Link.default(task) is None:
            return f"no natural link space for the {task.value} task"
        return ""

    def explain(
        self,
        estimator: Any,
        frame: pandas.DataFrame,
        background: pandas.DataFrame,
        task: tasks.Task,
    ) -> Attribution:
        """Runs the permutation explainer.

        Args:
            estimator: The fitted model.
            frame: Rows to explain.
            background: Rows absent features are drawn from.
            task: The task type.

        Returns:
            The attribution, in the task's natural link.
        """
        link = Link.default(task)
        codec = Codec.fit(pandas.concat([frame, background]))
        masker = shap.maskers.Independent(
            codec.encode(background), max_samples=len(background)
        )
        evaluations = self.permutations * (2 * frame.shape[1] + 1)
        state = numpy.random.get_state()  # noqa: NPY002 -- shap reseeds the global generator
        try:
            explainer = shap.PermutationExplainer(
                lambda rows: link.apply(estimator, codec.decode(rows)),
                masker,
                seed=self.seed,
            )
            found = explainer(
                codec.encode(frame), max_evals=evaluations, silent=True
            )
        finally:
            numpy.random.set_state(state)  # noqa: NPY002 -- undo shap's reseed
        return Attribution.shape(
            found.values,
            found.base_values,
            link,
            features=tuple(frame.columns),
            method=self.name,
            mode=self.mode,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Codec:
    """Maps a frame to a float array and back, for shap's maskers.

    Attributes:
        columns: The column names, in order.
        dtypes: The original dtype of each column.
        levels: For each non-numeric column, its values in code order.
    """

    columns: tuple[str, ...]
    dtypes: pandas.Series
    levels: dict[str, numpy.ndarray]

    @classmethod
    def fit(cls, frame: pandas.DataFrame) -> Self:
        """Learns the codes of every non-numeric column.

        Args:
            frame: Every row the codec will see.

        Returns:
            The codec.
        """
        levels = {
            str(name): pandas.unique(frame[name].to_numpy())
            for name in frame.columns
            if not pandas.api.types.is_numeric_dtype(frame[name])
        }
        return cls(
            columns=tuple(frame.columns), dtypes=frame.dtypes, levels=levels
        )

    def encode(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The frame as floats, non-numeric columns as their codes.

        Args:
            frame: Rows with the codec's columns.

        Returns:
            A float array, one column per column.
        """
        coded = frame.copy()
        for name, values in self.levels.items():
            lookup = pandas.Index(values)
            coded[name] = lookup.get_indexer(frame[name].to_numpy())
        return coded.to_numpy(dtype=float)

    def decode(self, rows: numpy.ndarray) -> pandas.DataFrame:
        """The frame a float array encodes.

        Args:
            rows: An array from `encode` (or a masked mix of such rows).

        Returns:
            The rows with the original columns and dtypes.
        """
        frame = pandas.DataFrame(rows, columns=list(self.columns))
        for name, values in self.levels.items():
            frame[name] = values[frame[name].to_numpy().astype(int)]
        cast = {
            name: kind
            for name, kind in self.dtypes.items()
            if kind != frame[name].dtype
        }
        return frame.astype(cast) if cast else frame
