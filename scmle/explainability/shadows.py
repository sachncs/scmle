"""Whether a feature beats noise columns the model was refit with (H17, A3).

ml_testing.md section 2.1:

- `Value` (H17, with A3) [2] [156]: held-out permutation importance with
  shadow features. A feature has value only when it beats the strongest
  shadow (one-sided, Holm across features).

Losses are per row (`shapley.Link.loss`), as in `faithfulness`, so the
importance decomposes over rows and its interval resamples rows.

The shadows must reach the model's learner. A plain estimator reads them
as extra raw columns (`Route`). A scikit-learn pipeline, as every product
pipeline is, ends in a column transformer that drops unknown columns, so
its shadows are appended after preprocessing instead (`Staged`): the
fitted preprocessing transforms the rows, permuted copies of some of the
final estimator's input columns join the matrix, and a clone of the final
estimator alone is refit on it.
"""

import dataclasses
import functools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from scipy import sparse
from sklearn import base
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.explainability import faithfulness
from scmle.explainability import shapley

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shadowed:
    """A refit final estimator read through the fitted preprocessing.

    It scores frames of the real raw columns followed by the shadow
    columns: the real columns pass through `front`, the shadows (already
    in the estimator's input space) are appended to its output.

    Attributes:
        front: The fitted preprocessing steps of the candidate pipeline.
        model: The final estimator, refit with the shadows appended.
        columns: The real raw columns, in order.
    """

    front: Any
    model: Any
    columns: tuple[str, ...]

    @property
    def classes_(self) -> Any:
        """The refit estimator's classes (scikit-learn's attribute).

        Returns:
            The classes, in the order `predict_proba` reports them.
        """
        return self.model.classes_

    def matrix(self, frame: pandas.DataFrame) -> Any:
        """The estimator input of a frame of real and shadow columns.

        Args:
            frame: The real columns followed by the shadow columns.

        Returns:
            The preprocessed real columns with the shadows appended.
        """
        real = list(self.columns)
        extra = frame.drop(columns=real).to_numpy(dtype=float)
        return Shadowed.stack(self.front.transform(frame[real]), extra)

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predictions of the refit estimator.

        Args:
            frame: The real columns followed by the shadow columns.

        Returns:
            One prediction per row.
        """
        return numpy.asarray(self.model.predict(self.matrix(frame)))

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Class probabilities of the refit estimator.

        Args:
            frame: The real columns followed by the shadow columns.

        Returns:
            One row per input row, columns in `classes_` order.
        """
        return numpy.asarray(self.model.predict_proba(self.matrix(frame)))

    @staticmethod
    def stack(matrix: Any, extra: numpy.ndarray) -> Any:
        """Appends dense columns to a preprocessed matrix.

        Args:
            matrix: The preprocessing output, dense or sparse.
            extra: Columns to append, (rows, columns).

        Returns:
            A sparse matrix when `matrix` is sparse, else a dense array.
        """
        if sparse.issparse(matrix):
            return sparse.hstack([matrix, sparse.csr_matrix(extra)]).tocsr()
        return numpy.column_stack([numpy.asarray(matrix), extra])


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Route:
    """How the shadows reach a plain estimator: as extra raw columns.

    A model that is not a scikit-learn pipeline is cloned and refit on the
    raw development frame with permuted copies of real columns appended.

    Attributes:
        estimator: The fitted candidate.
        inputs: The space the shadows live in, reported in the detail.
    """

    estimator: Any
    inputs: ClassVar[str] = "raw"

    @classmethod
    def of(cls, estimator: Any) -> "Route":
        """The route for a fitted candidate.

        Args:
            estimator: The fitted candidate.

        Returns:
            `Staged` for a pipeline of preprocessing steps and a final
            estimator, else this plain route.
        """
        if isinstance(estimator, pipeline.Pipeline) and len(estimator) > 1:
            return Staged(estimator=estimator)
        return cls(estimator=estimator)

    def obstacle(self) -> str:  # handled: a plain clone needs no more
        """Why this route cannot refit the model, beyond `Refitted.obstacle`.

        Returns:
            The named reason, "" when nothing stops it.
        """
        return ""

    def build(
        self,
        inputs: diagnostics.Input,
        sampled: diagnostics.Input,
        count: int,
        rng: numpy.random.Generator,
    ) -> tuple[Any, pandas.DataFrame]:
        """Refits the model with shadows and shadows the evaluation rows.

        Args:
            inputs: The development rows and labels.
            sampled: The evaluation rows measured.
            count: Shadow columns wanted.
            rng: The source of the copies and permutations.

        Returns:
            The refit model and the evaluation frame it scores: the real
            columns followed by `shadow0`, `shadow1`, ...
        """
        columns = list(inputs.features.columns)
        copied = rng.choice(columns, min(count, len(columns)), replace=False)
        reference, labels = inputs.development()
        development = Route.shadowed(reference[columns], copied, rng)
        model = cast("Any", base.clone(self.estimator)).fit(development, labels)
        frame = Route.shadowed(sampled.features[columns], copied, rng)
        return model, frame

    def silence(self) -> str:
        """The refusal when no shadow permutation moved a prediction.

        Returns:
            The reason, naming the model.
        """
        return (
            "permuting a shadow column never changed a prediction of the "
            f"refit {type(self.estimator).__name__}: it is not a "
            "scikit-learn pipeline whose final estimator can be refit on "
            "the preprocessed rows, so the shadows joined its raw columns "
            "and it reads none of them, so no feature is measured against "
            "noise"
        )

    @staticmethod
    def shadowed(
        frame: pandas.DataFrame,
        copied: numpy.ndarray,
        rng: numpy.random.Generator,
    ) -> pandas.DataFrame:
        """A frame with permuted copies of some columns appended.

        Args:
            frame: The real columns.
            copied: The columns to copy.
            rng: The source of the permutations.

        Returns:
            The frame with columns `shadow0`, `shadow1`, ... appended.
        """
        shadows = {
            f"shadow{index}": rng.permutation(frame[name].to_numpy())
            for index, name in enumerate(copied)
        }
        return frame.assign(**shadows)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Staged(Route):
    """How the shadows reach a pipeline's final estimator: after preprocessing.

    The fitted preprocessing steps (every step but the last) transform the
    development and evaluation rows; permuted copies of `count` of the
    final estimator's input columns are appended, and a clone of the final
    estimator alone is refit. A real raw feature is still permuted before
    preprocessing, so it is measured with every input column it feeds,
    against noise columns the estimator was refit with.
    """

    inputs: ClassVar[str] = "preprocessed"

    def obstacle(self) -> str:
        """Why the final step cannot be refit on its own.

        Returns:
            The named reason, "" when nothing stops it.
        """
        name, final = self.estimator.steps[-1]
        if not hasattr(final, "get_params"):
            return f"the pipeline's final step {name} cannot be cloned"
        return ""

    def build(
        self,
        inputs: diagnostics.Input,
        sampled: diagnostics.Input,
        count: int,
        rng: numpy.random.Generator,
    ) -> tuple[Any, pandas.DataFrame]:
        """Refits the final estimator with shadows after preprocessing.

        Args:
            inputs: The development rows and labels.
            sampled: The evaluation rows measured.
            count: Shadow columns wanted.
            rng: The source of the copies and permutations.

        Returns:
            A `Shadowed` model and the evaluation frame it scores: the real
            raw columns followed by `shadow0`, `shadow1`, ...
        """
        columns = list(inputs.features.columns)
        front, final = self.estimator[:-1], self.estimator.steps[-1][1]
        reference, labels = inputs.development()
        development = front.transform(reference[columns])
        evaluation = front.transform(sampled.features[columns])
        width = development.shape[1]
        chosen = rng.choice(width, min(count, width), replace=False)
        matrix = Shadowed.stack(
            development, Staged.copies(development, chosen, rng)
        )
        model = Shadowed(
            front=front,
            model=cast("Any", base.clone(final)).fit(matrix, labels),
            columns=tuple(columns),
        )
        copies = Staged.copies(evaluation, chosen, rng)
        shadows = {
            f"shadow{index}": copies[:, index] for index in range(len(chosen))
        }
        logger.debug(
            "value: %d shadows appended to %d preprocessed columns",
            len(chosen),
            width,
        )
        return model, sampled.features[columns].assign(**shadows)

    def silence(self) -> str:
        """The refusal when no shadow permutation moved a prediction.

        Returns:
            The reason, naming the final estimator.
        """
        final = type(self.estimator.steps[-1][1]).__name__
        return (
            "permuting a shadow column never changed a prediction of the "
            f"final estimator {final}, refit with the shadows appended to "
            "its preprocessed input: it reads none of them, so no feature "
            "is measured against noise"
        )

    @staticmethod
    def copies(
        matrix: Any, chosen: numpy.ndarray, rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Permuted copies of some columns of a preprocessed matrix.

        Args:
            matrix: The preprocessing output, dense or sparse.
            chosen: Positions of the columns to copy.
            rng: The source of the permutations.

        Returns:
            The copies, (rows, len(chosen)), each column permuted.
        """
        dense = matrix[:, chosen]
        dense = dense.toarray() if sparse.issparse(dense) else dense
        values = numpy.array(dense, dtype=float)
        for index in range(len(chosen)):
            values[:, index] = rng.permutation(values[:, index])
        return values


class Value(faithfulness.Refitted):
    """A3 and H17: permutation importance against shadow features.

    Catalogue A3/H17 (ml_testing.md section 2.1) [2] [156]. The model is
    refit once with `shadows` permuted copies of real columns added; each
    column's held-out per-row loss increase under `repeats` permutations
    is measured (`faithfulness.Permuted`). A feature has value when its
    mean increase beats the strongest shadow's (one-sided bootstrap
    p-value, Holm across features at `faithfulness.ALPHA`). The test fails
    when fewer than `valuable` features have value. A pipeline's shadows
    are appended after its preprocessing and only its final estimator is
    refit (`Staged`), since its column transformer would drop them as raw
    columns; any other model is refit whole with raw shadows (`Route`). A
    model that reads none of its shadows leaves every shadow increase
    exactly 0; nothing is then measured against noise, so the test is
    refused rather than reduced to a positive increase.

    Attributes:
        shadows: Shadow columns, 5 (the row's design).
        repeats: Permutations per column, 5 (the row's R).
        valuable: Floor on the features with value, 1: a model none of
            whose features beats a noise column has no feature value.
        rows: Evaluation rows measured, 1000 (as `importance.Importance`).
    """

    name = "value"
    ids = ("A3", "H17")
    axis = verdict.Axis.CORRECTNESS
    cost = verdict.Cost.CHEAP
    citations = ("[2]", "[156]")
    family = "value"
    correction = verdict.Correction.HOLM
    shadows: ClassVar[int] = 5
    repeats: ClassVar[int] = 5
    valuable: ClassVar[float] = 1.0
    rows = 1000

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits with shadows and tests each feature against them.

        Args:
            inputs: The fitted candidate, evaluation and development data.

        Returns:
            Fail when fewer than `valuable` features beat the shadows;
            truncated when the deadline cut the measurement or a
            resample; unassessable when the model cannot be refit or no
            shadow moves a prediction.
        """
        route = Route.of(inputs.estimator)
        reason = self.obstacle(inputs) or route.obstacle()
        if reason:
            return self.refuse(reason)
        threshold = verdict.Floor(name="valuable", value=self.valuable)
        sampled = self.sample(inputs)
        columns = list(inputs.features.columns)
        rng = numpy.random.default_rng([inputs.seed, 4])
        model, frame = route.build(inputs, sampled, self.shadows, rng)
        permuted = faithfulness.Permuted.measure(
            sampled,
            model,
            frame,
            shapley.Link.require(inputs.task),
            self.repeats,
        )
        if permuted.cut:
            return self.truncate(
                done=len(permuted.features),
                planned=permuted.planned,
                threshold=threshold,
            )
        real = permuted.increase[:, : len(columns)]
        shadow = permuted.increase[:, len(columns) :]
        if not numpy.any(shadow):
            return self.refuse(
                route.silence(),
                {
                    "shadows": int(shadow.shape[1]),
                    "repeats": self.repeats,
                    "inputs": route.inputs,
                },
            )
        pvalues = []
        for index in range(len(columns)):
            tail = faithfulness.Tail.resample(
                sampled, functools.partial(self.margin, real[:, index], shadow)
            )
            if tail.interval.truncated:
                return self.truncate(
                    done=index, planned=len(columns), threshold=threshold
                )
            pvalues.append(1.0 if tail.pvalue is None else tail.pvalue)
        adjusted = multiplicity.Holm().adjust(numpy.asarray(pvalues))
        count = int(numpy.sum(adjusted <= faithfulness.ALPHA))
        detail = {
            "features": [
                {
                    "feature": name,
                    "importance": float(real[:, index].mean()),
                    "pvalue": float(adjusted[index]),
                    "valuable": bool(adjusted[index] <= faithfulness.ALPHA),
                }
                for index, name in enumerate(columns)
            ],
            "shadow": float(shadow.mean(axis=0).max()),
            "repeats": self.repeats,
            "inputs": route.inputs,
        }
        interval = probe.Interval(estimate=count, low=count, high=count)
        return self.decide(interval, threshold, detail)

    @staticmethod
    def margin(
        real: numpy.ndarray, shadow: numpy.ndarray, positions: numpy.ndarray
    ) -> float:
        """A feature's mean loss increase less the strongest shadow's.

        Args:
            real: The feature's per-row loss increase.
            shadow: The shadows' per-row increases, (rows, shadows).
            positions: Evaluation row positions.

        Returns:
            The margin on those rows.
        """
        return float(
            real[positions].mean() - shadow[positions].mean(axis=0).max()
        )
