"""Applying custody to a split: development rows become `X`, `C` is sealed.

Runs after `Splitter.split` and before profiling, so the profiler,
feature selection and every trial see only exploration rows. The final test
set keeps its role; `C` is a separate carve-out of the
development rows, so confirmed claims never shape the model that `C` scores.
"""

import dataclasses
import logging
from typing import Self

import numpy
import pandas

from scmle.assurance.charter import contracts
from scmle.assurance.charter import feasibility
from scmle.assurance.custody import carve
from scmle.assurance.custody import merkle
from scmle.assurance.custody import sealed
import scmle.assurance.custody.manifest
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.splitting import duplicates
from scmle.data.splitting import splitters
from scmle.data.splitting.splitters import splitter

logger = logging.getLogger(__name__)
Folds = tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Everything custody produced for a run.

    Attributes:
        split: The split with development data restricted to `X`.
        view: What exploration code may receive.
        manifest: The v2 manifest.
        feasibility: Whether `C` can support the promised power.
    """

    split: splitters.Split
    view: sealed.View
    manifest: scmle.assurance.custody.manifest.Manifest
    feasibility: feasibility.Feasibility


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Development:
    """The development rows a carve divides, with what constrains it.

    Attributes:
        ids: Row ids of the development rows.
        folds: Existing (fit, held) folds over them.
        labels: Class label per row, or None for a task without classes.
        groups: Entity per row that must stay whole, or None.
        times: Ordering value per row, or None for a non-temporal strategy.
        copies: Duplicate group per row.
    """

    ids: numpy.ndarray
    folds: carve.Folds
    labels: numpy.ndarray | None
    groups: numpy.ndarray | None
    times: numpy.ndarray | None
    copies: numpy.ndarray

    @classmethod
    def gather(
        cls,
        charter: contracts.Charter,
        split: splitters.Split,
        frame: pandas.DataFrame,
        spec: tasks.Config,
        task: tasks.Task,
    ) -> Self:
        """Reads the development rows and their constraints from a split.

        Args:
            charter: The governing charter.
            split: Result of the ordinary split.
            frame: The full dataset (target included), indexed by row id.
            spec: Project specification.
            task: Resolved task type.

        Returns:
            The development rows. A known entity is not a unit, so its
            groups are None; times are None unless the strategy is temporal
            and the data names a time column.
        """
        data, old = spec.data, split.manifest
        ids = numpy.asarray(old.training, dtype=int)
        folds = [
            (numpy.asarray(a, int), numpy.asarray(b, int)) for a, b in old.folds
        ]
        labels = (
            frame[data.target].iloc[ids].to_numpy()
            if task.classification
            else None
        )
        known = charter.purpose == contracts.KNOWN_ENTITY_FUTURE
        # A known entity is not a unit: its rows may sit in X and in C, so the
        # carve (time blocks, with an embargo) does not tie them together.
        groups = (
            frame[data.group].iloc[ids].to_numpy()
            if data.group and not known
            else None
        )
        times = (
            frame[data.time].iloc[ids].to_numpy()
            if old.strategy in splitter.TIMED and data.time
            else None
        )
        columns = splitters.Splitter(spec, task).select(frame)
        copies = duplicates.Record(columns=columns).group(frame)[ids]
        return cls(
            ids=ids,
            folds=folds,
            labels=labels,
            groups=groups,
            times=times,
            copies=copies,
        )

    def scarce(self, fraction: float) -> int | None:
        """Estimates the minority-class rows in `C`.

        Args:
            fraction: Share of development rows placed in `C`.

        Returns:
            The size of the smallest class times `fraction`, truncated to an
            integer; None for a task without classes.
        """
        if self.labels is None:
            return None
        counts = numpy.unique(self.labels, return_counts=True)[1]
        return int(numpy.min(counts) * fraction)

    def complete(self, carved: carve.Carve) -> bool:
        """Checks that `C` holds every class that `X` holds.

        Args:
            carved: The carve to check.

        Returns:
            True for a task without classes or when every class in `X` also
            occurs in `C`.
        """
        labels = self.labels
        if labels is None:
            return True
        position = {int(row): index for index, row in enumerate(self.ids)}
        inside = {labels[position[int(r)]] for r in carved.confirmation}
        outside = {labels[position[int(r)]] for r in carved.exploration}
        return outside <= inside

    def gap(
        self, frame: pandas.DataFrame, data: tasks.Dataset, task: tasks.Task
    ) -> int:
        """Measures the embargo in rows from the target's autocorrelation.

        Only temporal strategies carry an embargo. The target is read in
        time order over the development rows; a target that is not numeric
        gives 0.

        Args:
            frame: The full dataset, indexed by row id.
            data: Data specification naming the target column.
            task: Resolved task type; class labels are coded as integers
                first.

        Returns:
            The embargo in rows; 0 for a non-temporal strategy or, for a
            regression, a target with missing or non-numeric values.
        """
        if self.times is None:
            return 0
        target = frame[data.target].iloc[self.ids]
        if task.classification:
            target = pandas.Series(
                pandas.factorize(target)[0], index=target.index
            )
        values = pandas.to_numeric(target, errors="coerce").to_numpy(
            dtype=float
        )
        ordered = values[numpy.argsort(self.times, kind="stable")]
        if numpy.isnan(ordered).any():
            return 0
        return carve.Dependence(values=ordered).embargo()


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Sealing:
    """Carves `C` out of a split's development rows and seals it.

    Attributes:
        charter: The governing charter.
        split: Result of the ordinary split.
        frame: The full dataset (target included), indexed by row id.
        spec: Project specification.
        task: Resolved task type.
        digest: Hash of the dataset.
        vault: Where sealed sets are held.
    """

    charter: contracts.Charter
    split: splitters.Split
    frame: pandas.DataFrame
    spec: tasks.Config
    task: tasks.Task
    digest: str
    vault: sealed.Vault

    def assess(
        self, rows: int, minority: int | None
    ) -> feasibility.Feasibility:
        """Assesses whether a confirmation set supports the charter's power.

        Args:
            rows: Number of rows in the confirmation set.
            minority: Minority-class rows in it, or None when there are no
                classes.

        Returns:
            The feasibility assessment for `rows` rows.
        """
        charter = self.charter
        return feasibility.Feasibility.assess(
            n_confirmation=rows,
            min_effect=charter.effect,
            alpha=float(charter.budget.confirmation.alpha),
            k_max=charter.quota,
            power=charter.power,
            n_minority=minority,
        )

    def embargo(self, rows: Development) -> tuple[int, str | None]:
        """Chooses the embargo: the charter's, or the measured one if larger.

        Args:
            rows: The development rows.

        Returns:
            The embargo in rows, and a note when the measured autocorrelation
            raised it (None otherwise).
        """
        declared = self.charter.sets.embargo
        measured = rows.gap(self.frame, self.spec.data, self.task)
        if measured <= declared:
            return declared, None
        note = (
            f"embargo raised from {declared} to {measured} rows: "
            "measured autocorrelation of the target"
        )
        logger.info("embargo raised from %d to %d rows", declared, measured)
        return measured, note

    def attempt(self, rows: Development, embargo: int) -> carve.Carve:
        """Carves `C` when its planned size is feasible.

        Args:
            rows: The development rows.
            embargo: Embargo between `X` and `C`, in rows.

        Returns:
            The carve, or one that leaves every row in `X` (with the reason
            as its note) when the planned size is infeasible, the carve
            refuses, or `C` would miss a class.
        """
        charter = self.charter
        fraction = charter.sets.confirmation
        estimate = self.assess(
            round(fraction * len(rows.ids)), rows.scarce(fraction)
        )
        if estimate.verdict is feasibility.Verdict.INFEASIBLE:
            return carve.Carve.forgo(rows.ids, rows.folds, estimate.reason)
        try:
            carved = carve.Carve.divide(
                rows.ids,
                rows.folds,
                fraction=fraction,
                seed=charter.seed,
                charter=charter.digest,
                data=self.digest,
                labels=rows.labels,
                groups=rows.groups,
                times=rows.times,
                duplicates=rows.copies,
                embargo=embargo,
            )
        except errors.ConfigError as refusal:
            # The carve refuses explicitly (for example when it would leave a
            # validation fold empty). The run continues with no confirmation
            # set and an unconfirmed scope, as for an infeasible size.
            # handled: carve refusal becomes empty carve with reason note,
            # documented
            return carve.Carve.forgo(
                rows.ids, rows.folds, f"confirmation set not carved: {refusal}"
            )
        if len(carved.confirmation) and not rows.complete(carved):
            return carve.Carve.forgo(
                rows.ids,
                rows.folds,
                "confirmation set misses a class: not carved",
            )
        return carved

    def sequester(self) -> Outcome:
        """Carves `C` out of the development rows and seals it.

        Returns:
            The restricted split, the exploration view, the v2 manifest and
            the feasibility verdict. If `C` cannot be confirmed the carve is
            skipped: all development rows stay in `X` and the scope is
            capped. The embargo is the larger of the charter's and the
            measured one, or the charter's when no `C` remains.
        """
        charter = self.charter
        rows = Development.gather(
            charter, self.split, self.frame, self.spec, self.task
        )
        embargo, note = self.embargo(rows)
        carved = self.attempt(rows, embargo)
        fraction = charter.sets.confirmation
        actual = self.assess(
            len(carved.confirmation),
            rows.scarce(fraction) if len(carved.confirmation) else None,
        )
        if actual.verdict is feasibility.Verdict.INFEASIBLE and len(
            carved.confirmation
        ):
            carved = carve.Carve.forgo(rows.ids, rows.folds, actual.reason)
            actual = self.assess(0, None)
        if not len(carved.confirmation):
            # ERR-11: the run continues unconfirmed, so it says so loudly.
            logger.warning(
                "WARNING no confirmation set was carved; the run's scope is "
                "unconfirmed: %s",
                "; ".join(carved.notes) or actual.reason,
            )
            embargo = charter.sets.embargo
        elif note:
            carved = dataclasses.replace(carved, notes=(*carved.notes, note))
        return self.finish(carved, rows.ids, actual, embargo)

    def lock(
        self, confirmation: tuple[int, ...]
    ) -> tuple[tuple[str, str], ...]:
        """Seals `C` in the vault when it is not empty.

        Args:
            confirmation: Row ids of `C`.

        Returns:
            The isolation level of each sealed set: `C` (when sealed), then
            the final test set.
        """
        vault, frame = self.vault, self.frame
        target = self.spec.data.target
        isolation: list[tuple[str, str]] = [("final_test", vault.level)]
        if confirmation:
            rows = numpy.asarray(confirmation)
            vault.seal(
                "C",
                frame.drop(columns=[target]).iloc[rows].reset_index(drop=True),
                frame[target].iloc[rows].reset_index(drop=True),
                confirmation,
            )
            isolation.insert(0, ("C", vault.level))
        return tuple(isolation)

    def restrict(
        self,
        ids: numpy.ndarray,
        exploration: tuple[int, ...],
        folds: Folds,
        notes: tuple[str, ...],
    ) -> splitters.Split:
        """Restricts the split's development data to the exploration rows.

        Args:
            ids: Row ids of the development rows, aligned with its data.
            exploration: Row ids of `X`.
            folds: The (fit, held) folds over `X`.
            notes: Notes of the split and the carve.

        Returns:
            The split whose development data and manifest cover `X` only.
        """
        split = self.split
        old = split.manifest
        keep = numpy.flatnonzero(numpy.isin(ids, exploration))
        restricted = splitters.Manifest(
            strategy=old.strategy,
            seed=old.seed,
            training=exploration,
            test=old.test,
            folds=folds,
            notes=notes,
        )
        return splitters.Split(
            restricted,
            split.features.iloc[keep].reset_index(drop=True),
            split.target.iloc[keep].reset_index(drop=True),
            split.test,
        )

    def finish(
        self,
        carved: carve.Carve,
        ids: numpy.ndarray,
        report: feasibility.Feasibility,
        embargo: int,
    ) -> Outcome:
        """Builds the restricted split, seals `C` and records the manifest.

        Args:
            carved: The division of the development rows.
            ids: Row ids of the development rows.
            report: Feasibility assessment of the final confirmation set.
            embargo: Embargo recorded in the manifest.

        Returns:
            The restricted split, the exploration view, the v2 manifest and
            the feasibility assessment.
        """
        old = self.split.manifest
        folds = tuple(
            (tuple(int(i) for i in fit), tuple(int(i) for i in held))
            for fit, held in carved.folds
        )
        exploration = tuple(int(i) for i in carved.exploration)
        confirmation = tuple(int(i) for i in carved.confirmation)
        isolation = self.lock(confirmation)
        notes = (*old.notes, *carved.notes)
        tree = merkle.Tree(frame=self.frame)
        manifest = scmle.assurance.custody.manifest.Manifest(
            strategy=old.strategy,
            seed=self.charter.seed,
            embargo=embargo,
            digests=scmle.assurance.custody.manifest.Digests(
                charter=self.charter.digest, data=self.digest
            ),
            sets=scmle.assurance.custody.manifest.Sets(
                exploration=exploration,
                confirmation=confirmation,
                embargo=tuple(int(i) for i in carved.embargo),
                final=tuple(old.test),
            ),
            folds=folds,
            isolation=isolation,
            scope=report.scope,
            notes=notes,
            roots=tuple(
                (name, tree.root(members))
                for name, members in (
                    ("exploration", exploration),
                    ("confirmation", confirmation),
                    ("final_test", tuple(old.test)),
                )
            ),
        )
        result = self.restrict(ids, exploration, folds, notes)
        view = sealed.View(
            features=result.features,
            target=result.target,
            ids=exploration,
            folds=folds,
            digest=manifest.sha256,
        )
        return Outcome(
            split=result, view=view, manifest=manifest, feasibility=report
        )
