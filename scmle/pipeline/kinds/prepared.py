"""Samples prepared in memory, as table rows the shared engine trains on.

A preparer (`Preparer`, or anything with the same five members, `Source`)
already holds its samples in memory and turns them into a bounded numeric
feature matrix (`Batch`). The built-in preparers, one per modality, are in
`kinds.preparers`. `Table.tabulate` makes that matrix one table row per
sample, with the sample's label in `TARGET` and its cohort in `rows.KEY`,
so the shared stages profile, split, train, evaluate and package it as they
do any table: the cohort column is declared as the run's group, which keeps
every cohort on one side of the locked split and of every fold.

The run is declared under the kind of the preparer's modality
(`Preparer.resolve`), so it crosses the capability registry with that
kind's experimental records; a modality with no registered kind (a caller's
own extension) is refused by name rather than run under another kind.
Those records are experimental, so the run lists its candidate models in
`models.experimental`, which the caller's explicit opt-in on
`project.Modality` stands behind, and every family those records do not
declare in `models.exclude.families` (`Table.admit`). A preparer whose
curation found a blocking defect is refused before any row is made
(`dossier.Curator.screen`).
"""

from __future__ import annotations

import abc
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import get_args
from typing import Protocol
from typing import Self
from typing import TYPE_CHECKING

import numpy
import pandas

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import modalities
from scmle.contracts import tasks
from scmle.models import registry
from scmle.pipeline import kinds
from scmle.pipeline.kinds import dossier
from scmle.pipeline.kinds import rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sklearn.linear_model import LogisticRegression

    from scmle.data.modalities import curation
    from scmle.data.modalities import document
    from scmle.explainability import quality

logger = logging.getLogger(__name__)

TARGET = "label"
"""The column a sample's label is written to."""

BINARY = 2
"""Distinct labels of a binary task; more make a multiclass task."""

RANK = 2
"""Rank of a feature matrix: one row per sample, one column per feature."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Batch:
    """A finite, bounded feature matrix tied to stable sample identities.

    Attributes:
        sample_ids: Unique identifier of each row, in row order.
        feature_names: Non-empty name of each column, in column order.
        values: Read-only float matrix with one row per sample ID and one
            column per feature name; every value is finite.
    """

    sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    values: numpy.ndarray = dataclasses.field(repr=False)

    def __post_init__(self) -> None:
        """Validates shape, finiteness, and immutable identity metadata.

        Raises:
            InputError: If the values are not a two-dimensional matrix, the
                row or column counts do not match the IDs or names, a value
                is not finite, sample IDs repeat, or a feature name is blank.
        """
        matrix = numpy.asarray(self.values, dtype=numpy.float64)
        if matrix.ndim != RANK:
            raise errors.InputError(
                "feature values must be a two-dimensional matrix"
            )
        if matrix.shape[0] != len(self.sample_ids):
            raise errors.InputError("feature rows must match sample IDs")
        if matrix.shape[1] != len(self.feature_names):
            raise errors.InputError("feature columns must match feature names")
        if not numpy.isfinite(matrix).all():
            raise errors.InputError("feature values must be finite")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise errors.InputError(
                "sample IDs must be unique within a feature batch"
            )
        if any(not name.strip() for name in self.feature_names):
            raise errors.InputError("feature names must not be empty")
        frozen = matrix.copy()
        frozen.setflags(write=False)
        object.__setattr__(self, "sample_ids", tuple(self.sample_ids))
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "values", frozen)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Partitions:
    """Leakage-aware train, validation, and test partitions.

    Attributes:
        train: Samples used to fit the model.
        validation: Samples held out for validation.
        test: Samples held out for the final evaluation.
        groups: Mapping of partition name to the sorted group identifiers it
            contains.
    """

    train: tuple[Any, ...]
    validation: tuple[Any, ...]
    test: tuple[Any, ...]
    groups: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        """Normalizes partitions to tuples and sorts each group list."""
        object.__setattr__(self, "train", tuple(self.train))
        object.__setattr__(self, "validation", tuple(self.validation))
        object.__setattr__(self, "test", tuple(self.test))
        normalized = {
            name: tuple(sorted(values)) for name, values in self.groups.items()
        }
        object.__setattr__(self, "groups", normalized)


class Source(Protocol):
    """What the kinds path reads of a preparer held in memory."""

    @property
    def samples(self) -> tuple[Any, ...]:
        """The samples in canonical source order."""
        ...

    def features(self, samples: Sequence[Any]) -> Any:
        """Builds the feature matrix of samples, one row each, in order.

        It is a `Batch`: its `feature_names` name the columns of its
        `values`.
        """
        ...

    def labels(self, samples: Sequence[Any]) -> tuple[object, ...]:
        """Gives each sample's label, or None for an unlabelled one."""
        ...

    def cohorts(self, samples: Sequence[Any]) -> tuple[str, ...]:
        """Gives each sample's cohort: samples that must not be split."""
        ...


class Preparer(dossier.Curator):
    """Polymorphic boundary between a dataset family and the kinds path."""

    modality: ClassVar[modalities.ModalityIdentity]  # pyright: ignore[reportIncompatibleMethodOverride]  # each adapter sets a class attribute, which satisfies the abstract Curator.modality property
    dataset: Any
    """The dataset the adapter wraps; the default `curate` asks it for its
    curation report."""

    def curate(self) -> curation.Curation | document.Curation:
        """Builds the wrapped dataset's own curation report.

        An adapter whose dataset does not build its own report, or that adds
        evidence of its own, overrides this.

        Returns:
            The report `self.dataset.curate()` builds.
        """
        report: curation.Curation | document.Curation = self.dataset.curate()
        return report

    @abc.abstractmethod
    def split(self, seed: int) -> Partitions:
        """Splits the dataset into leakage-aware partitions.

        Args:
            seed: Random seed for the split.

        Returns:
            Train, validation and test partitions.
        """

    @abc.abstractmethod
    def features(self, samples: Sequence[Any]) -> Batch:
        """Builds bounded features for the supplied samples.

        Args:
            samples: Samples to featurize.

        Returns:
            Feature batch with one row per sample, in order.
        """

    @abc.abstractmethod
    def sample(self, sample: Any) -> str:
        """Gives the stable identity of one sample.

        Args:
            sample: Sample to identify.

        Returns:
            The sample's identifier.
        """

    @abc.abstractmethod
    def label(self, sample: Any) -> object | None:
        """Gives the supervised label of one sample.

        Args:
            sample: Sample to label.

        Returns:
            The label, or None if the sample has none.
        """

    @abc.abstractmethod
    def monitor(self, observed: Preparer) -> dict[str, object]:
        """Compares this reference adapter with an observed adapter.

        Args:
            observed: Adapter over the newly observed data.

        Returns:
            Drift evidence as a JSON-native mapping.
        """

    def elucidate(
        self,
        sample: Any,  # noqa: ARG002 -- hook signature that subclasses override
        model: LogisticRegression,  # noqa: ARG002 -- hook signature that subclasses override
        feature_names: Sequence[str],  # noqa: ARG002 -- hook signature that subclasses override
        coefficients: numpy.ndarray,  # noqa: ARG002 -- hook signature that subclasses override
    ) -> dict[str, object]:
        """Builds explicit modality-specific explanation evidence.

        The default is an honest unavailable result. Adapters override this
        hook only when they own a decoder or perturbation policy that can be
        represented and tested without inventing raw-modality semantics.

        Args:
            sample: Sample to explain.
            model: Fitted classifier.
            feature_names: Names of the model's features.
            coefficients: Linear coefficients for the predicted class, one per
                feature.

        Returns:
            Mapping with a "status" key; in this base class always
            "not_available" with the reason and limitations.
        """
        return {
            "status": "not_available",
            "modality": self.modality.value,
            "reason": "the adapter has no modality-specific explanation policy",
            "limitations": [
                "The explanation remains in feature space.",
                "No raw-modality or causal interpretation is provided.",
            ],
        }

    def corroborate(
        self,
        sample: Any,
        feature_names: Sequence[str],
    ) -> quality.Truth | None:
        """Gives caller-owned independent explanation evidence, if known.

        Built-in adapters return no reference by default because raw-modality
        semantics cannot be inferred from a feature matrix. A domain adapter
        may override this method when it carries an independently authored
        annotation, benchmark, or synthetic oracle.

        Args:
            sample: Sample being explained.
            feature_names: Names of the model's features.

        Returns:
            The ground truth for the sample, or None if none is known (always
            None in this base class).
        """
        del sample, feature_names
        return None

    def labels(self, samples: Sequence[Any]) -> tuple[object, ...]:
        """Gives the labels of several samples.

        Args:
            samples: Samples to label.

        Returns:
            Labels in sample order.
        """
        return tuple(self.label(sample) for sample in samples)

    def cohorts(self, samples: Sequence[Any]) -> tuple[str, ...]:
        """Gives the stable grouping identities used for split evidence.

        Args:
            samples: Samples to identify.

        Returns:
            The sample identifier of each sample, in order.
        """
        return tuple(self.sample(sample) for sample in samples)

    @staticmethod
    def drift(
        reference: curation.Curation, current: curation.Curation
    ) -> dict[str, object]:
        """Compares the curation of reference and observed data.

        Args:
            reference: Curation of the reference dataset.
            current: Curation of the newly observed dataset.

        Returns:
            Mapping with both dataset hashes, the sample count change (observed
            minus reference) and, per profile key, whether its value differs.
        """
        return {
            "reference_hash": reference.dataset_hash,
            "observed_hash": current.dataset_hash,
            "sample_count_delta": current.samples - reference.samples,
            "profile_delta": {
                key: current.profile.get(key) != reference.profile.get(key)
                for key in sorted(set(current.profile) | set(reference.profile))
            },
        }

    @staticmethod
    def unavailable(method: str, reason: str) -> dict[str, object]:
        """Reports that one explanation method cannot run on a sample.

        Args:
            method: The explanation method.
            reason: Why it cannot run.

        Returns:
            Mapping with status "not_available", the method and the reason.
        """
        return {"status": "not_available", "method": method, "reason": reason}

    @staticmethod
    def consent(opted: bool, modality: str) -> None:
        """Checks that the caller acknowledged the experimental status.

        `project.Modality` and `non_tabular.Modeler` both refuse a run without
        it, because every non-tabular kind's capability records are
        experimental.

        Args:
            opted: The caller's `experimental_opt_in`.
            modality: The modality the run would be built under, by name.

        Raises:
            KindError: If the acknowledgement is not a bool.
            UnsupportedError: If it is not given.
        """
        if not isinstance(opted, bool):
            raise errors.KindError("experimental_opt_in must be bool")
        if not opted:
            raise capabilities.UnsupportedError(
                "non-tabular modelling is experimental; set "
                "experimental_opt_in=True explicitly",
                {"modality": modality, "status": "experimental"},
            )

    @staticmethod
    def vet(key: str | bytes, seed: int) -> None:
        """Checks the run arguments every modality surface shares.

        Args:
            key: Key that signs the package.
            seed: Seed of the split and the model.

        Raises:
            InputError: If the signing key is empty.
            KindError: If the seed is not an integer (a bool is refused).
        """
        if not key:
            raise errors.InputError("signing key must not be empty")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise errors.KindError("seed must be an integer")

    @staticmethod
    def resolve(modality: object) -> tasks.DatasetModality:
        """The registered kind a preparer's modality trains under.

        Args:
            modality: The preparer's declared dataset family; its text names
                the kind.

        Returns:
            The modality name, which is a registered non-tabular kind.

        Raises:
            UnsupportedError: If no non-tabular kind is registered under the
                modality's name.
        """
        name = str(modality)
        for declared in get_args(tasks.DatasetModality):
            if declared == name != kinds.TABULAR.name and name in kinds.KINDS:
                return declared
        raise capabilities.UnsupportedError(
            f"modality {name!r} has no registered kind to train under",
            {
                "status": "unsupported",
                "modality": name,
                "kinds": sorted(set(kinds.KINDS) - {kinds.TABULAR.name}),
            },
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Table:
    """The rows a preparer's samples make for the shared engine.

    Attributes:
        frame: One row per sample: its features, `TARGET` and `rows.KEY`.
    """

    frame: pandas.DataFrame = dataclasses.field(repr=False)

    @classmethod
    def tabulate(cls, source: Source) -> Self:
        """One table row per sample: its features, label and cohort.

        Args:
            source: The preparer.

        Returns:
            The table whose frame holds the feature columns in the preparer's
            order, then `TARGET`, then `rows.KEY`; an unlabelled sample's label
            is missing.

        Raises:
            InputError: If a feature is named `TARGET` or `rows.KEY`, or the
                matrix does not have one row per sample.
        """
        samples = source.samples
        matrix = source.features(samples)
        clashes = sorted({TARGET, rows.KEY} & set(matrix.feature_names))
        if clashes:
            raise errors.InputError(
                f"features {clashes} are named like a reserved column",
                {"reserved": [TARGET, rows.KEY]},
            )
        if numpy.shape(matrix.values)[0] != len(samples):
            raise errors.InputError(
                "the feature matrix needs one row per sample"
            )
        frame = pandas.DataFrame(
            numpy.asarray(matrix.values, dtype=numpy.float64),
            columns=list(matrix.feature_names),
        )
        frame[TARGET] = pandas.Series(source.labels(samples), dtype=object)
        frame[rows.KEY] = list(source.cohorts(samples))
        logger.info(
            "tabulated %d samples of %d features",
            len(samples),
            len(matrix.feature_names),
        )
        return cls(frame=frame)

    def admit(self) -> tasks.Candidates:
        """The candidates an opted-in run of the rows considers.

        The non-tabular kinds declare capability records only for the families
        of `rows.FAMILIES`, so a candidate of any other family (the
        deep-learning adapters an installed extra registers, for example)
        would be refused by the capability gate before training. Such a
        family is excluded when one of its candidates would otherwise serve
        the rows, and only candidates of a declared family are listed as
        experimental.

        Returns:
            As experimental, every standalone automatic candidate of a
            declared family that serves the rows' task (binary for two
            distinct labels, else multiclass) at their size, by name; as
            excluded, the undeclared family of every other such candidate.
        """
        distinct = self.frame[TARGET].dropna().nunique()
        task = (
            tasks.Task.BINARY if distinct <= BINARY else tasks.Task.MULTICLASS
        )
        serving = [
            adapter
            for adapter in registry.Catalog.stock().adapters.values()
            if adapter.candidate
            and adapter.capabilities.standalone
            and adapter.objection(task, len(self.frame)) is None
        ]
        return tasks.Candidates(
            families=sorted(
                {adapter.family for adapter in serving} - set(rows.FAMILIES)
            ),
            experimental=sorted(
                adapter.name
                for adapter in serving
                if adapter.family in rows.FAMILIES
            ),
        )
