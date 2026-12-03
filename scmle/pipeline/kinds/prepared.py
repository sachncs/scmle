"""Samples prepared in memory, as table rows the shared engine trains on.

A preparer (the modality lifecycle's `Preparer`, or anything with the same
five members, `Source`) already holds its samples in memory and turns them
into a bounded numeric feature matrix. `tabulate` makes that matrix one
table row per sample, with the sample's label in `TARGET` and its cohort in
`rows.KEY`, so the shared stages profile, split, train, evaluate and package
it as they do any table: the cohort column is declared as the run's group,
which keeps every cohort on one side of the locked split and of every fold.

The run is declared under the kind of the preparer's modality (`resolve`),
so it crosses the capability registry with that kind's experimental
records; a modality with no registered kind (text, or a caller's own
extension) is refused by name rather than run under another kind. Those
records are experimental, so the run lists its candidate models in
`models.experimental` (`admit`), which the caller's explicit opt-in on
`project.Modality` stands behind.
"""

from collections.abc import Sequence
from typing import Any
from typing import get_args
from typing import Protocol

import numpy
import pandas

from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.models import registry
from scmle.pipeline import kinds
from scmle.pipeline.kinds import rows

TARGET = "label"
"""The column a sample's label is written to."""

BINARY = 2
"""Distinct labels of a binary task; more make a multiclass task."""


class Source(Protocol):
    """What the kinds path reads of a preparer held in memory."""

    @property
    def samples(self) -> tuple[Any, ...]:
        """The samples in canonical source order."""
        ...

    def features(self, samples: Sequence[Any]) -> Any:
        """Builds the feature matrix of samples, one row each, in order.

        It is the lifecycle's `Batch`: its `feature_names` name the columns
        of its `values`. The kinds path defines no name of its own for it.
        """
        ...

    def labels(self, samples: Sequence[Any]) -> tuple[object, ...]:
        """Gives each sample's label, or None for an unlabelled one."""
        ...

    def cohorts(self, samples: Sequence[Any]) -> tuple[str, ...]:
        """Gives each sample's cohort: samples that must not be split."""
        ...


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


def tabulate(source: Source) -> pandas.DataFrame:
    """One table row per sample: its features, label and cohort.

    Args:
        source: The preparer.

    Returns:
        The feature columns in the preparer's order, then `TARGET`, then
        `rows.KEY`; an unlabelled sample's label is missing.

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
        raise errors.InputError("the feature matrix needs one row per sample")
    frame = pandas.DataFrame(
        numpy.asarray(matrix.values, dtype=numpy.float64),
        columns=list(matrix.feature_names),
    )
    frame[TARGET] = pandas.Series(source.labels(samples), dtype=object)
    frame[rows.KEY] = list(source.cohorts(samples))
    return frame


def admit(frame: pandas.DataFrame) -> tasks.Candidates:
    """The candidates an opted-in run of the rows lists as experimental.

    Args:
        frame: The rows `tabulate` made.

    Returns:
        Every standalone automatic candidate that serves the rows' task
        (binary for two distinct labels, else multiclass) at their size,
        by name.
    """
    distinct = frame[TARGET].dropna().nunique()
    task = tasks.Task.BINARY if distinct <= BINARY else tasks.Task.MULTICLASS
    adapters = registry.Catalog.stock().adapters
    return tasks.Candidates(
        experimental=sorted(
            name
            for name, adapter in adapters.items()
            if adapter.candidate
            and adapter.capabilities.standalone
            and adapter.objection(task, len(frame)) is None
        )
    )
