"""`Bundle`, a fitted pipeline with the schema and metadata to serve it."""

import abc
import dataclasses
import logging
import pathlib
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
import pandas
from sklearn import calibration
from sklearn import frozen

from scmle.artifacts.bundle import archive
from scmle.artifacts.bundle import explanation
from scmle.artifacts.bundle import intervals
from scmle.artifacts.bundle import outputs
from scmle.artifacts.bundle import provenance
from scmle.artifacts.bundle import special
from scmle.contracts import artifacts
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.data
import scmle.data.reference
from scmle.evaluation import dirichlet
from scmle.evaluation import reliability

PARITY_TOLERANCE = 1e-9
DIRICHLET_MIN_CLASSES = 3
MAX_KNOWN_CATEGORIES = 200

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Training:
    """The training data a bundle's input contract is read from.

    Attributes:
        plan: Feature columns used.
        features: Training features (for dtypes and categories).
        target: Target column name.
        task: Task type value.
        labels: Labels of the classes in probability-column order when the
            pipeline works on codes (ordinal tasks), else None.
        graph: Hash of the feature graph, if one was used.
        group: Entity column for series features.
        time: Ordering column for series features.
    """

    plan: scmle.contracts.data.Blueprint
    features: pandas.DataFrame
    target: str
    task: str
    labels: tuple[Any, ...] | None = None
    graph: str = ""
    group: str | None = None
    time: str | None = None

    def levels(
        self, categorical: tuple[str, ...]
    ) -> tuple[dict[str, list[str]], str]:
        """The training categories a schema may store, rare ones as tokens.

        Args:
            categorical: The categorical columns.

        Returns:
            Per column, at most `MAX_KNOWN_CATEGORIES` sorted levels, each
            level seen fewer than `artifacts.FLOOR` times replaced by its
            keyed token (`artifacts.Cloak.conceal`); and the token key, empty
            when no level was replaced.
        """
        counts = {
            column: {
                str(level): int(count)
                for level, count in self.features[column]
                .dropna()
                .astype(str)
                .value_counts()
                .items()
            }
            for column in categorical
        }
        cloak = artifacts.Cloak.derive(counts)
        known = {
            column: sorted(cloak.conceal(counts[column]).values())[
                :MAX_KNOWN_CATEGORIES
            ]
            for column in categorical
        }
        tokened = any(
            value.startswith(artifacts.MARK)
            for stored in known.values()
            for value in stored
        )
        return known, cloak.key if tokened else ""

    def describe(self, pipeline: Any) -> artifacts.Interface:
        """Builds the input contract of a pipeline fitted on this data.

        Args:
            pipeline: Fitted pipeline.

        Returns:
            The schema. A categorical column keeps at most
            `MAX_KNOWN_CATEGORIES` of its sorted training categories; a level
            seen fewer than `artifacts.FLOOR` times is kept as its keyed token
            (`artifacts.Cloak.conceal`), and the schema's `salt` is the key
            when any token is kept. The optional columns are the pipeline's
            `optional` (a threshold wrapper's), none for a plain
            scikit-learn pipeline.
        """
        plan = self.plan
        computed = plan.engineered
        names = {n.name for n in plan.series}
        numeric = tuple(c for c in plan.numeric if c not in computed)
        categorical = tuple(c for c in plan.categorical if c not in computed)
        extra = tuple(
            c
            for c in plan.extras
            if c not in computed and c not in numeric + categorical
        )
        derived = tuple(c for c in (*plan.features, *plan.extras) if c in names)
        known, salt = self.levels(categorical)
        classes = getattr(pipeline, "classes_", None)
        return artifacts.Interface(
            target=self.target,
            task=self.task,
            numeric=numeric,
            categorical=categorical,
            dtypes={
                c: str(self.features[c].dtype) for c in (*numeric, *categorical)
            },
            categories=known,
            classes=self.labels
            if self.labels is not None
            else None
            if classes is None
            else tuple(numpy.asarray(classes).tolist()),
            extras=extra,
            series=tuple(n.model_dump(mode="json") for n in plan.series),
            derived=derived,
            digests={"graph": self.graph} if self.graph else {},
            group=self.group,
            time=self.time,
            targets=tuple(getattr(pipeline, "target_columns", ())),
            optional=tuple(getattr(pipeline, "optional", ())),
            salt=salt,
        )


class Calibration(abc.ABC):
    """A probability calibrator fitted over a frozen pipeline.

    Each subclass registers under its `name`, the `method` argument of
    `Bundle.calibrate` that selects it.

    Attributes:
        pipeline: The fitted pipeline whose probabilities are calibrated.
    """

    registry: ClassVar[dict[str, type["Calibration"]]] = {}
    name: ClassVar[str] = ""
    # The fewest classes the method fits, and the refusal below that.
    minimum: ClassVar[int] = 0
    shortage: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a method under its name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Calibration.registry[cls.name] = cls

    def __init__(self, pipeline: Any) -> None:
        """Binds the pipeline.

        Args:
            pipeline: The fitted pipeline whose probabilities are calibrated.
        """
        self.pipeline = pipeline

    @classmethod
    def choose(cls, name: str, classes: tuple[Any, ...]) -> type["Calibration"]:
        """Finds the method a name selects, for a model with these classes.

        Args:
            name: The method's name.
            classes: The model's classes.

        Returns:
            The method's class.

        Raises:
            ConfigError: For an unknown method, or one that needs more
                classes than the model has.
        """
        found = cls.registry.get(name)
        if found is None:
            logger.debug("refused the unknown calibration method %s", name)
            raise errors.ConfigError(
                f"unknown calibration method '{name}'; use sigmoid, "
                "isotonic or dirichlet"
            )
        if len(classes) < found.minimum:
            raise errors.ConfigError(found.shortage)
        return found

    @abc.abstractmethod
    def fit(self, frame: pandas.DataFrame, labels: numpy.ndarray) -> Any:
        """Fits the calibrator on labeled rows.

        Args:
            frame: The prepared rows.
            labels: Their true labels.

        Returns:
            The fitted calibrator, with `predict_proba`.
        """

    @staticmethod
    def brier(
        probabilities: numpy.ndarray,
        labels: numpy.ndarray,
        classes: tuple[Any, ...],
    ) -> float:
        """Computes the multiclass Brier score of predicted probabilities.

        Args:
            probabilities: Predicted class probabilities, one row per sample.
            labels: True labels.
            classes: Class labels in probability-column order.

        Returns:
            The mean over samples of the squared differences to the one-hot
            truth, summed over classes (0 is perfect).
        """
        truth = (labels[:, None] == numpy.asarray(classes)[None, :]).astype(
            float
        )
        return float(
            numpy.mean(numpy.sum((probabilities - truth) ** 2, axis=1))
        )


class Platt(Calibration):
    """Platt scaling: a logistic map of the pipeline's probabilities."""

    name = "sigmoid"

    def fit(self, frame: pandas.DataFrame, labels: numpy.ndarray) -> Any:
        """Fits scikit-learn's calibrator over the frozen pipeline.

        Args:
            frame: The prepared rows.
            labels: Their true labels.

        Returns:
            The fitted `CalibratedClassifierCV`.
        """
        return calibration.CalibratedClassifierCV(
            frozen.FrozenEstimator(self.pipeline), method=self.name
        ).fit(frame, labels)


class Isotonic(Platt):
    """Isotonic regression of the pipeline's probabilities."""

    name = "isotonic"


class Dirichlet(Calibration):
    """A full map over all class probabilities (multiclass only)."""

    name = "dirichlet"
    minimum = DIRICHLET_MIN_CLASSES
    shortage = "dirichlet calibration needs three or more classes"

    def fit(self, frame: pandas.DataFrame, labels: numpy.ndarray) -> Any:
        """Fits the Dirichlet calibrator over the pipeline.

        Args:
            frame: The prepared rows.
            labels: Their true labels.

        Returns:
            The fitted `dirichlet.Dirichlet`.
        """
        return dirichlet.Dirichlet(self.pipeline).fit(frame, labels)


class Bundle(
    archive.Archive,
    intervals.Intervals,
    explanation.Explanation,
    outputs.Outputs,
    special.Special,
):
    """A fitted pipeline plus the schema and metadata needed to serve it.

    Attributes:
        pipeline: Fitted preprocessing and estimator pipeline.
        schema: Input contract.
        info: Provenance metadata.
        reference: Training-time distributions for monitoring, if any.
        history: Recent rows per entity for series features, if any.
        calibrator: Probability calibrator, if one was fitted.
        conformal: Conformal calibrator, if any.
        novelty: Novelty detector, if any.
        quantile: Quantile interval models, if any.
        plus: CV+ fold models, if any.
        weights: Covariate-shift weights, if attached.
        report: Measured coverage of the stored intervals or sets on the
            final test rows, if any.
        lock: Serializes updates of the history.
    """

    @classmethod
    def create(
        cls,
        pipeline: Any,
        plan: scmle.contracts.data.Blueprint,
        dev_features: pandas.DataFrame,
        target: str,
        task: str,
        metric: str,
        model_name: str,
        model_version: str = "v1",
        model_params: dict[str, Any] | None = None,
        strategy: str = "default",
        decision_threshold: float | None = None,
        reference: scmle.data.reference.Baseline | None = None,
        graph_fingerprint: str = "",
        group_column: str | None = None,
        time_column: str | None = None,
        history_source: pandas.DataFrame | None = None,
        class_labels: tuple[Any, ...] | None = None,
        seed: int | None = None,
        configuration: str = "",
        dataset: str = "",
        split: str = "",
    ) -> Self:
        """Builds a bundle from a fitted pipeline and its training data.

        Args:
            pipeline: Fitted pipeline.
            plan: Feature columns used.
            dev_features: Training features (for dtypes and categories).
            target: Target column name.
            task: Task type value.
            metric: Optimized metric name.
            model_name: Selected model family.
            model_version: Bundle version label.
            model_params: Hyperparameter overrides of the selected model.
            strategy: Data strategy of the selected candidate.
            decision_threshold: Optimized binary decision threshold, if any.
            reference: Training-time distributions for monitoring.
            graph_fingerprint: Hash of the feature graph, if one was used.
            group_column: Entity column for series features.
            time_column: Ordering column for series features.
            history_source: All rows known at training time; the recent ones
                per entity are stored as the series history, if any.
            class_labels: Labels per probability column for an ordinal model.
            seed: Random seed of the run.
            configuration: Hash of the run configuration.
            dataset: Hash of the training data.
            split: Fingerprint of the train and test split.

        Returns:
            The bundle, with the manifest `Manifest.stamp` writes.
        """
        schema = Training(
            plan=plan,
            features=dev_features,
            target=target,
            task=task,
            labels=class_labels,
            graph=graph_fingerprint,
            group=group_column,
            time=time_column,
        ).describe(pipeline)
        info = provenance.Manifest.stamp(
            model_name,
            model_version,
            metric,
            params=model_params or {},
            strategy=strategy,
            threshold=decision_threshold,
            seed=seed,
            configuration=configuration,
            dataset=dataset,
            split=split,
        )
        bundle = cls(pipeline, schema, info, reference)
        if schema.series and history_source is not None:
            bundle.history = bundle.assemble().retain(history_source)
        return bundle

    def calibrate(
        self,
        data: str | pathlib.Path | pandas.DataFrame,
        target: Any,
        method: str = "sigmoid",
    ) -> dict[str, float]:
        """Fits an optional probability calibrator on labeled rows.

        The trained pipeline is frozen; only a mapping from its probabilities
        to calibrated ones is learned. Use rows the model was not trained on.
        `predict_proba` then returns calibrated probabilities; `predict` is
        unchanged.

        Args:
            data: Labeled rows.
            target: Their true labels.
            method: `sigmoid` (Platt), `isotonic`, or `dirichlet` (a full
                map over all class probabilities; multiclass only).

        Returns:
            A dict with `brier_before`, `brier_after`, `ece_before` and
            `ece_after` (top-label expected calibration error), computed on
            the calibration rows (a diagnostic; the calibrator is fitted on
            the same rows).

        Raises:
            ArtifactError: For regression and ordinal models.
            ConfigError: For an unknown method, or `dirichlet` with fewer than
                three classes.
        """
        if (
            self.schema.classes is None
            or self.schema.task == tasks.Task.ORDINAL.value
        ):
            raise errors.ArtifactError("only classifiers can be calibrated")
        kind = Calibration.choose(method, self.schema.classes)
        frame = self.prepare(data)
        labels = numpy.asarray(target)
        before = self.pipeline.predict_proba(frame)
        calibrator = kind(self.pipeline).fit(frame, labels)
        after = calibrator.predict_proba(frame)
        self.calibrator = calibrator
        self.info = dataclasses.replace(
            self.info, calibration=f"{method} on {len(frame)} rows"
        )
        logger.info("calibrated the bundle with %s", method)
        classes = self.schema.classes
        return {
            "brier_before": Calibration.brier(before, labels, classes),
            "brier_after": Calibration.brier(after, labels, classes),
            "ece_before": reliability.Confidence(
                probabilities=before, labels=labels, classes=classes
            ).topclass()[0],
            "ece_after": reliability.Confidence(
                probabilities=after, labels=labels, classes=classes
            ).topclass()[0],
        }

    def roundtrip(
        self,
        directory: str | pathlib.Path,
        sample: pandas.DataFrame,
        tolerance: float = PARITY_TOLERANCE,
    ) -> dict[str, Any]:
        """Reloads the saved bundle and checks it predicts like this one.

        Args:
            directory: Where the bundle was saved.
            sample: Raw rows to score with both copies.
            tolerance: Largest allowed absolute difference of probabilities
                and of numeric predictions. Non-numeric labels are compared
                by the count of differing rows, so any difference fails
                unless the tolerance is at least 1.

        Returns:
            A dict with `rows`, `tolerance` and `largest_difference`.

        Raises:
            ArtifactError: If the reloaded bundle disagrees with this one. The
                reload uses `trusted=True`, so it is refused when
                `$SCMLE_ENV` is `production`.
        """
        reloaded = Bundle.load(directory, trusted=True)
        before = numpy.asarray(self.predict(sample))
        after = numpy.asarray(reloaded.predict(sample))
        if before.dtype.kind in "fiu":
            worst = float(numpy.max(numpy.abs(before - after), initial=0.0))
        else:
            worst = float(numpy.sum(before != after))
        if self.schema.classes is not None:
            worst = max(
                worst,
                float(
                    numpy.max(
                        numpy.abs(
                            self.predict_proba(sample)
                            - reloaded.predict_proba(sample)
                        ),
                        initial=0.0,
                    )
                ),
            )
        if worst > tolerance:
            raise errors.ArtifactError(
                "the saved bundle does not reproduce this model's "
                f"predictions (largest difference {worst:.3g} > {tolerance:g})"
            )
        return {
            "rows": len(sample),
            "tolerance": tolerance,
            "largest_difference": worst,
        }
