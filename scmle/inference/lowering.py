"""Lowering of a fitted pipeline to the steps an ONNX graph can express.

The exported graph receives inputs prepared the way the framework prepares
them: numeric columns as float32 with unparseable and infinite values
missing, categorical columns as strings, rare levels as the tokens the
pipeline's `anonymity.Mask` gives them, and levels a one-hot encoder groups
as infrequent as one sentinel. `Graph` finds what of that the pipeline does
and copies the pipeline with those steps replaced by identities; `Node` and
its subclasses say, per kind of step, what the step is and what it holds.
"""

import copy
import logging
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from sklearn import impute
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import errors
from scmle.data.validation import columns
from scmle.preparation import anonymity
from scmle.preparation import resampling
from scmle.preparation import weighting

logger = logging.getLogger(__name__)

CASTS = (columns.Quantitative.floating, columns.Categorical.objectify)
"""Functions the exporter applies before the graph runs; any other function
transformer is refused, never replaced by an identity."""
SENTINEL = "\x00infrequent"
"""Level the exporter gives every value a grouping one-hot encoder treats as
infrequent; the rewritten encoder's last category per grouped column."""
WRAPPERS = (
    weighting.Reweighter,
    resampling.Resampled,
    resampling.Density,
)
SCAFFOLD = (
    "scmle.deploy.packaging.Service.scaffold(bundle, directory) packages any "
    "model as a ready-to-run service instead"
)
"""What every refusal suggests in place of an ONNX export."""


class Node:
    """One step of a fitted pipeline, as the lowering sees it.

    The base class is a step with nothing to lower: the converter takes it
    as it is. A subclass registers itself and claims the steps `accepts`
    answers true for; `wrap` picks the first that does.

    Attributes:
        kinds: The registered subclasses, in definition order.
        step: The wrapped scikit-learn step (or string literal).
    """

    kinds: ClassVar[list[type["Node"]]] = []

    def __init__(self, step: Any) -> None:
        """Wraps a step.

        Args:
            step: A pipeline step, a column block, or a string literal.
        """
        self.step = step

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a kind of step.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Node.kinds.append(cls)

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether this kind claims `step`.

        Args:
            step: A pipeline step.

        Returns:
            False for the base class, which takes what no kind claims.
        """
        del step
        return False

    @classmethod
    def wrap(cls, step: Any) -> "Node":
        """Wraps a step in the first kind that claims it.

        Args:
            step: A pipeline step, a column block, or a string literal.

        Returns:
            The step's node; a plain `Node` when no kind claims it.
        """
        for kind in Node.kinds:
            if kind.accepts(step):
                return kind(step)
        return Node(step)

    @staticmethod
    def identity() -> Any:
        """Returns an identity that stands in for steps done before the graph.

        Returns:
            A fitted identity function transformer.
        """
        return preprocessing.FunctionTransformer().fit(numpy.zeros((1, 1)))

    @staticmethod
    def named(cols: Any) -> list[str]:
        """Reads a masked block's columns as names.

        Args:
            cols: The block's fitted column selection.

        Returns:
            The column names.

        Raises:
            ArtifactError: When the block selects columns other than by name.
        """
        names = list(cols)
        if not all(isinstance(c, str) for c in names):
            logger.debug("refusing a mask over columns not selected by name")
            raise errors.ArtifactError(
                f"ONNX export needs the masked columns by name; got {names!r}"
            )
        return names

    def prepared(self) -> bool:
        """Whether the exporter already does what this step does.

        Returns:
            False: the graph has to run the step.
        """
        return False

    def groups(self) -> bool:
        """Whether this step is a one-hot encoder grouping infrequent levels.

        Returns:
            False for anything but such an encoder.
        """
        return False

    def grouper(self) -> preprocessing.OneHotEncoder | None:
        """Finds the infrequent-grouping one-hot encoder this block ends in.

        Returns:
            The block's fitted encoder when it groups infrequent levels,
            takes unseen levels as infrequent, drops no column and every
            earlier step runs in the exporter (so the exporter sees the
            encoder's input), else None.
        """
        return self.step if self.groups() else None

    def mask(
        self,
    ) -> anonymity.Mask | None:  # handled: default a subclass overrides
        """The step when it is a `Mask`.

        Returns:
            None: the step is not a `Mask`.
        """
        return None

    def leading(self) -> anonymity.Mask | None:
        """Finds the `Mask` this block starts with.

        Returns:
            The block when it is a `Mask`, else None.
        """
        return self.mask()

    def children(self) -> list["Node"]:  # handled: default a subclass overrides
        """The steps a walk of the pipeline descends into.

        Returns:
            No steps.
        """
        return []

    def blocks(
        self,
    ) -> list[tuple[int, "Node", Any]]:  # handled: default a subclass overrides
        """The column blocks of a column transformer.

        Returns:
            No blocks.
        """
        return []

    def strip(self) -> list["Node"]:  # handled: default a subclass overrides
        """Replaces the steps the exporter does by identities, in place.

        Returns:
            The steps kept, for the walk to strip in turn; none here.
        """
        return []

    def refuse(self) -> None:  # handled: default a subclass overrides
        """Refuses a step the exporter cannot place before the graph.

        Nothing is refused here.
        """

    def survey(
        self, cols: Any
    ) -> tuple[list[tuple[anonymity.Mask, list[str]]], list[str], list["Node"]]:
        """Reads this column block for the masks the exporter applies.

        Args:
            cols: The block's fitted column selection.

        Returns:
            The masks found with their column names, the columns the block
            reads unmasked, and the nodes to walk next: here no mask, the
            block's named columns, and the block itself.
        """
        return [], [c for c in list(cols) if isinstance(c, str)], [self]

    def regroup(
        self,
        index: int,
        encoder: preprocessing.OneHotEncoder,
        levels: list[list[Any]],
    ) -> None:
        """Replaces a grouping encoder by a plain one that knows `SENTINEL`.

        Only a node with `blocks` (a column transformer) has an encoder to
        replace. The converter cannot express infrequent grouping. The
        replacement has the same output columns: per column the levels kept
        apart, then `SENTINEL` for the infrequent one.

        Args:
            index: The block's index in `transformers_`.
            encoder: The fitted grouping encoder.
            levels: Per column, the replacement's categories.
        """
        name, step, cols = self.step.transformers_[index]
        rows = max(len(c) for c in levels)
        sample = numpy.column_stack(
            [numpy.resize(numpy.asarray(c, dtype=object), rows) for c in levels]
        )
        plain = preprocessing.OneHotEncoder(
            categories=levels,  # pyright: ignore[reportArgumentType]  # scikit-learn ships no stubs, so the parameter is typed as its default "auto"
            handle_unknown="ignore",
            sparse_output=encoder.sparse_output,
            dtype=encoder.dtype,
        ).fit(sample)
        self.step.transformers_[index] = (
            name,
            Node.wrap(step).adopt(plain),
            cols,
        )

    def adopt(self, encoder: preprocessing.OneHotEncoder) -> Any:
        """Puts a replacement encoder in place of this block's encoder.

        Args:
            encoder: The replacement.

        Returns:
            The block to store: the replacement itself.
        """
        return encoder


class Chain(Node):
    """A scikit-learn pipeline."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a pipeline.

        Args:
            step: A pipeline step.

        Returns:
            True for a `Pipeline`.
        """
        return isinstance(step, pipeline.Pipeline)

    def grouper(self) -> preprocessing.OneHotEncoder | None:
        """Finds the grouping encoder that ends this pipeline block.

        Returns:
            The last step when it groups and every earlier step runs in the
            exporter, else None.
        """
        last = Node.wrap(self.step.steps[-1][1])
        if last.groups() and all(
            Node.wrap(pair[1]).prepared() for pair in self.step.steps[:-1]
        ):
            return last.step
        return None

    def leading(self) -> anonymity.Mask | None:
        """Finds the `Mask` this pipeline block starts with.

        Returns:
            The first step when it is a `Mask`, else None.
        """
        return Node.wrap(self.step.steps[0][1]).mask()

    def children(self) -> list[Node]:
        """The pipeline's steps.

        Returns:
            Every step, in order.
        """
        return [Node.wrap(pair[1]) for pair in self.step.steps]

    def strip(self) -> list[Node]:
        """Replaces the steps the exporter does by identities, in place.

        Returns:
            The steps kept.
        """
        kept = []
        for index, (name, step) in enumerate(self.step.steps):
            child = Node.wrap(step)
            if child.prepared():
                self.step.steps[index] = (name, Node.identity())
            else:
                kept.append(child)
        return kept

    def survey(
        self, cols: Any
    ) -> tuple[list[tuple[anonymity.Mask, list[str]]], list[str], list[Node]]:
        """Reads this pipeline block for the masks the exporter applies.

        Args:
            cols: The block's fitted column selection.

        Returns:
            With a leading `Mask`: that mask over the named columns, no
            unmasked columns, and the later steps; else no mask, the named
            columns, and the block itself.
        """
        mask = self.leading()
        if mask is None:
            return super().survey(cols)
        later = [Node.wrap(pair[1]) for pair in self.step.steps[1:]]
        return [(mask, self.named(cols))], [], later

    def adopt(self, encoder: preprocessing.OneHotEncoder) -> Any:
        """Replaces the pipeline's last step by the encoder, in place.

        Args:
            encoder: The replacement.

        Returns:
            The pipeline itself.
        """
        self.step.steps[-1] = (self.step.steps[-1][0], encoder)
        return self.step


class Masked(Node):
    """An `anonymity.Mask`, which the exporter applies before the graph."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a `Mask`.

        Args:
            step: A pipeline step.

        Returns:
            True for a `Mask`.
        """
        return isinstance(step, anonymity.Mask)

    def prepared(self) -> bool:
        """A mask always runs in the exporter.

        Returns:
            True.
        """
        return True

    def mask(self) -> anonymity.Mask | None:
        """The step is a mask.

        Returns:
            The mask.
        """
        return self.step

    def refuse(self) -> None:
        """Refuses a mask that is not the first step of a column block.

        Raises:
            ArtifactError: Always; the walk reaches a mask only there.
        """
        logger.debug("refusing a categorical mask placed inside a block")
        raise errors.ArtifactError(
            "ONNX export cannot place a categorical Mask that is not the "
            "first step of a column block"
        )

    def survey(
        self, cols: Any
    ) -> tuple[list[tuple[anonymity.Mask, list[str]]], list[str], list[Node]]:
        """Reads a block that is a mask.

        Args:
            cols: The block's fitted column selection.

        Returns:
            The mask over the named columns, nothing unmasked, nothing to
            walk.
        """
        return [(self.step, self.named(cols))], [], []


class Literal(Node):
    """A string standing for a block, such as `drop` or `passthrough`."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a string literal.

        Args:
            step: A pipeline step.

        Returns:
            True for a string.
        """
        return isinstance(step, str)

    def survey(
        self, cols: Any
    ) -> tuple[list[tuple[anonymity.Mask, list[str]]], list[str], list[Node]]:
        """A literal block holds no mask and is not walked.

        Args:
            cols: The block's fitted column selection.

        Returns:
            Nothing found, nothing unmasked, nothing to walk.
        """
        del cols
        return [], [], []


class Columns(Node):
    """A fitted column transformer (found through `transformers_`)."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a fitted column transformer.

        Args:
            step: A pipeline step.

        Returns:
            True when it has `transformers_`.
        """
        return hasattr(step, "transformers_")

    def blocks(self) -> list[tuple[int, Node, Any]]:
        """The column blocks.

        Returns:
            Each block's index, node and column selection.
        """
        return [
            (index, Node.wrap(block[1]), block[2])
            for index, block in enumerate(self.step.transformers_)
        ]

    def strip(self) -> list[Node]:
        """Replaces the blocks the exporter does by identities, in place.

        Returns:
            The blocks kept.
        """
        kept = []
        for index, block, cols in self.blocks():
            if block.prepared():
                name = self.step.transformers_[index][0]
                self.step.transformers_[index] = (name, Node.identity(), cols)
            else:
                kept.append(block)
        return kept


class Function(Node):
    """A function transformer."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a function transformer.

        Args:
            step: A pipeline step.

        Returns:
            True for a `FunctionTransformer`.
        """
        return isinstance(step, preprocessing.FunctionTransformer)

    def prepared(self) -> bool:
        """Whether the function is a cast in `CASTS` or the identity.

        Returns:
            True for those.

        Raises:
            ArtifactError: For a function the graph cannot express;
                replacing it by an identity would diverge.
        """
        if self.step.func is None or self.step.func in CASTS:
            return True
        logger.debug("refusing a function transformer the graph cannot run")
        raise errors.ArtifactError(
            "ONNX export cannot express the function transformer "
            f"'{getattr(self.step.func, '__name__', self.step.func)}'; "
            + SCAFFOLD
        )


class Imputer(Node):
    """A simple imputer."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a simple imputer.

        Args:
            step: A pipeline step.

        Returns:
            True for a `SimpleImputer`.
        """
        return isinstance(step, impute.SimpleImputer)

    def prepared(self) -> bool:
        """Whether the imputer fills missing text with a constant token.

        Returns:
            True for the constant strategy with a string fill value.
        """
        return self.step.strategy == "constant" and isinstance(
            self.step.fill_value, str
        )


class Encoder(Node):
    """A one-hot encoder."""

    @classmethod
    def accepts(cls, step: Any) -> bool:
        """Whether `step` is a one-hot encoder.

        Args:
            step: A pipeline step.

        Returns:
            True for a `OneHotEncoder`.
        """
        return isinstance(step, preprocessing.OneHotEncoder)

    def groups(self) -> bool:
        """Whether the encoder groups levels the exporter can feed.

        Returns:
            True when it takes unseen levels as infrequent, drops no column
            and groups some column's levels.
        """
        return (
            self.step.handle_unknown == "infrequent_if_exist"
            and self.step.drop is None
            and any(c is not None for c in self.step.infrequent_categories_)
        )


class Graph:
    """A fitted pipeline on its way to an ONNX graph.

    Attributes:
        model: The fitted scikit-learn pipeline.
    """

    def __init__(self, model: Any) -> None:
        """Binds the pipeline.

        Args:
            model: A fitted pipeline.
        """
        self.model = model

    @classmethod
    def unwrap(cls, fitted: Any) -> Self:
        """Finds the fitted pipeline inside the framework's wrappers.

        Args:
            fitted: A fitted estimator, possibly wrapped.

        Returns:
            The graph of the pipeline underneath the wrappers.

        Raises:
            ArtifactError: If the model is not a plain pipeline underneath.
        """
        current = fitted
        while isinstance(current, WRAPPERS):
            current = current.estimator_
        if not isinstance(current, pipeline.Pipeline):
            logger.debug("refusing to export a model that is not a pipeline")
            raise errors.ArtifactError(
                f"ONNX export is not supported for {type(current).__name__}; "
                + SCAFFOLD
            )
        return cls(current)

    def uncast(self) -> Any:
        """Copies the model, replacing casts and text imputers by identities.

        Casting columns to float (infinite values to missing) or to objects,
        filling missing text with the missing token, and replacing rare
        levels by their keyed tokens (`anonymity.Mask`, an HMAC no ONNX
        operator computes) happen before the graph runs, because the
        converter cannot express them. Only pipelines and column
        transformers (found through `transformers_`) are searched, nested to
        any depth.

        Returns:
            A deep copy in which every cast, constant text imputer and
            `Mask` is an identity; `model` is not modified.

        Raises:
            ArtifactError: For any other function transformer, or for masks
                or grouping the exporter cannot apply (see `masks`, `agree`
                and `grouping`).
        """
        self.agree(self.masks())
        self.grouping()
        clone = copy.deepcopy(self.model)
        Graph(clone).grouping(rewrite=True)
        stack = [Node.wrap(clone)]
        while stack:
            stack.extend(stack.pop().strip())
        return clone

    def grouping(self, rewrite: bool = False) -> dict[str, set[str]]:
        """Finds each input column whose levels an encoder groups.

        Args:
            rewrite: Also replace each grouping encoder in `model` (see
                `Columns.regroup`); only for a copy, as `uncast` makes.

        Returns:
            Each grouped input column mapped to the levels its encoder keeps
            apart; the exporter gives every other level `SENTINEL`.

        Raises:
            ArtifactError: When a grouped column is read elsewhere unchanged,
                two encoders keep different levels apart in it, or a kept
                level is `SENTINEL`.
        """
        kept: dict[str, set[str]] = {}
        plain: set[str] = set()
        stack = [Node.wrap(self.model)]
        while stack:
            node = stack.pop()
            stack.extend(node.children())
            for index, block, cols in node.blocks():
                stack.append(block)
                encoder = block.grouper()
                if encoder is None:
                    plain.update(c for c in list(cols) if isinstance(c, str))
                    continue
                levels: list[list[Any]] = []
                for column, values, rare in zip(
                    Node.named(cols),
                    encoder.categories_,
                    encoder.infrequent_categories_,
                    strict=True,
                ):
                    apart = [v for v in values if v not in set(rare or ())]
                    levels.append(apart if rare is None else [*apart, SENTINEL])
                    keys = {str(v) for v in apart}
                    if rare is None:
                        plain.add(column)
                    elif kept.setdefault(column, keys) != keys or (
                        SENTINEL in keys
                    ):
                        logger.debug("refusing encoders that group unlike")
                        raise errors.ArtifactError(
                            f"ONNX export cannot feed column '{column}': its "
                            "one-hot encoders group infrequent levels "
                            "differently"
                        )
                if rewrite:
                    node.regroup(index, encoder, levels)
        shared = plain.intersection(kept)
        if shared:
            logger.debug("refusing columns both grouped and ungrouped")
            raise errors.ArtifactError(
                "ONNX export cannot feed both grouped and ungrouped levels to "
                f"columns {sorted(shared)}"
            )
        return kept

    def masks(self) -> list[tuple[anonymity.Mask, list[str]]]:
        """Finds every `Mask` and the input columns it covers.

        A `Mask` is expressible only as the first step of a column
        transformer's block (or as the block itself) over named columns:
        the exporter then applies it to those input columns before the graph
        runs. Pipelines and column transformers are searched, nested to any
        depth.

        Returns:
            Each fitted `Mask` with the column names of its block, in the
            order found.

        Raises:
            ArtifactError: For a `Mask` anywhere else, over unnamed columns,
                or over a column that another block reads unmasked; the
                graph would receive the wrong text there.
        """
        found: list[tuple[anonymity.Mask, list[str]]] = []
        plain: set[str] = set()
        stack = [Node.wrap(self.model)]
        while stack:
            node = stack.pop()
            node.refuse()
            stack.extend(node.children())
            for entry in node.blocks():
                block, cols = entry[1], entry[2]
                masks, unmasked, later = block.survey(cols)
                found.extend(masks)
                plain.update(unmasked)
                stack.extend(later)
        shared = plain.intersection(c for mask in found for c in mask[1])
        if shared:
            logger.debug("refusing columns both masked and unmasked")
            raise errors.ArtifactError(
                "ONNX export cannot feed both masked and unmasked text to "
                f"columns {sorted(shared)}"
            )
        return found

    @staticmethod
    def agree(found: list[tuple[anonymity.Mask, list[str]]]) -> None:
        """Blocks a column that two masks would map differently.

        The graph has one input per column, so every `Mask` over a column
        must give each of its levels the same text.

        Args:
            found: What `masks` returned.

        Raises:
            ArtifactError: Naming the column, when two masks over it differ
                in key, hidden levels or named levels.
        """
        seen: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {}
        for mask, names in found:
            for column, key in zip(names, mask.feature_names_in_, strict=True):
                mapping = (
                    mask.salt,
                    tuple(mask.hidden[str(key)]),
                    tuple(mask.named[str(key)]),
                )
                if seen.setdefault(column, mapping) != mapping:
                    logger.debug("refusing masks that map a column unlike")
                    raise errors.ArtifactError(
                        f"ONNX export cannot feed column '{column}': two "
                        "categorical masks map its levels differently"
                    )
