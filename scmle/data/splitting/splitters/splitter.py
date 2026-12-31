"""The splitter that selects and applies a registered strategy."""

import logging

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.data.readers import streaming
from scmle.data.splitting import duplicates
from scmle.data.splitting.splitters import lockbox
from scmle.data.splitting.splitters import spatial
from scmle.data.splitting.splitters import splits
from scmle.data.splitting.splitters import temporal
from scmle.data.splitting.splitters.partitions import Manifest
from scmle.data.splitting.splitters.partitions import MIN_CLASS_ROWS
from scmle.data.splitting.splitters.partitions import MIN_SCORED_CLASSES
from scmle.data.splitting.splitters.partitions import MIN_SCORED_ROWS
from scmle.data.splitting.splitters.partitions import MIN_STRATUM_ROWS
from scmle.data.splitting.splitters.partitions import MIN_TEST_CLASS_ROWS
from scmle.data.splitting.splitters.partitions import Partition
from scmle.data.splitting.splitters.partitions import Partitioner
from scmle.data.splitting.splitters.partitions import Split

logger = logging.getLogger(__name__)

REGISTERED = (spatial,)
"""Modules imported for their side effect: defining the strategy registers it
in `Partitioner.strategies`."""

# Strategies that order rows in time: every training row precedes the rows
# it is checked against.
TIMED = frozenset(
    {
        temporal.Chronology.name,
        temporal.Rolling.name,
        temporal.Succession.name,
    }
)


TASK_STRATEGIES = {
    tasks.Task.SURVIVAL: "stratified_events",
    tasks.Task.RANKING: "group",
    tasks.Task.MULTILABEL: "multilabel_stratified",
    tasks.Task.UPLIFT: "treatment_stratified",
}


class Splitter:
    """Selects and applies the validation protocol for a project.

    The strategies are the `Partitioner` subclasses of `splits`,
    `temporal` and `spatial`, registered by name in
    `Partitioner.strategies`.

    Attributes:
        spec: Project specification.
        task: Resolved task type.
        strategy: Name of the strategy chosen for the project.
    """

    def __init__(self, spec: tasks.Config, task: tasks.Task) -> None:
        """Initializes the manager.

        Args:
            spec: Project specification.
            task: Resolved task type.
        """
        self.spec = spec
        self.task = task
        self.strategy = self.scheme()

    def scheme(self) -> str:
        """Chooses the split strategy for the project.

        Returns:
            The explicit strategy, or for `auto` the one matching the data
            structure: temporal, then group, then the task's own strategy
            (`TASK_STRATEGIES`), then stratified / random.
        """
        requested = self.spec.validation.strategy
        if requested != "auto":
            return requested
        if self.spec.data.time:
            return "temporal"
        if self.spec.data.group:
            return "group"
        if self.task in TASK_STRATEGIES:
            return TASK_STRATEGIES[self.task]
        return "stratified" if self.task.classification else "random"

    def select(self, frame: pandas.DataFrame) -> list[str]:
        """Finds the columns that describe a record.

        Args:
            frame: The full dataset.

        Returns:
            The frame's column names, in order, other than those with a role:
            target, treatment, baseline, propensity, logged action, targets,
            group, time, weight, event, id, excluded and unavailable at
            prediction.
        """
        data = self.spec.data
        roles = {
            data.target,
            data.treatment,
            data.baseline,
            data.propensity,
            data.action,
            *data.targets,
            data.group,
            data.time,
            data.weight,
            data.event,
            *data.identifiers,
            *data.excluded,
            *data.unavailable,
        }
        return [c for c in frame.columns if c not in roles]

    def disclose(self, frame: pandas.DataFrame, part: Partition) -> Partition:
        """Counts the test rows that repeat a development record.

        The random and stratified strategies treat rows as exchangeable
        draws from the population the model will serve, as scikit-learn's
        (stratified) k-fold and the OpenML splits do. A repeated record is
        then a draw like any other: a future case can repeat a past one at
        the rate the data shows, and the held-out score is an unbiased
        estimate of that mix only when repeats may fall on both sides.
        Keeping them together would estimate the error on never-seen
        records instead and steer selection away from what the model will
        meet. Copies that belong to one entity are not exchangeable; the
        user declares them with `data.group`, and a charter run's
        custody carve keeps copies of one record together. The share is
        recorded so a memorising score stays visible.

        Args:
            frame: The full dataset.
            part: The partition, unchanged.

        Returns:
            `part` itself when no test row repeats a development record;
            otherwise `part` with a note counting those rows.
        """
        groups = duplicates.Record(columns=self.select(frame)).group(frame)
        seen = set(groups[part.development].tolist()) - {
            duplicates.NOT_DUPLICATED
        }
        repeated = int(numpy.isin(groups[part.test], list(seen)).sum())
        if not repeated:
            return part
        return part.note(
            f"{repeated} of {len(part.test)} test rows repeat a "
            "development record; rows are treated as exchangeable "
            "draws (set data.group if copies belong to one "
            "entity)"
        )

    def support(self, frame: pandas.DataFrame, part: Partition) -> list[str]:
        """Refuses test rows that cannot score the task's classes.

        Binary and multiclass metrics are read per class, and with fewer
        than `MIN_TEST_CLASS_ROWS` test rows even a perfect score on a class
        cannot be told from guessing (see the constant). A class with at
        least `MIN_SCORED_ROWS` rows must reach that count: a split that
        leaves it short could have scored it. A thinner class cannot; it is
        disclosed as unscored if `MIN_SCORED_CLASSES` classes are scored and
        no scored part is too thin in it (`Partition.absent`).

        Args:
            frame: The full dataset including the target column.
            part: The partition the strategy drew.

        Returns:
            A note naming the thin classes and their test rows, or nothing
            when every class reaches the minimum.

        Raises:
            BlockedError: If a class that could be scored is short, fewer
                than `MIN_SCORED_CLASSES` classes are not, or a part is too
                thin in a thin class; `details` holds `short` (test rows of
                each short class), `thin` (rows of each thin class) and
                `absent` (the parts too thin in each).
        """
        if self.task not in (tasks.Task.BINARY, tasks.Task.MULTICLASS):
            return []
        target = frame[self.spec.data.target]
        sizes = target.dropna().value_counts()
        held = target.iloc[part.test].value_counts()
        classes = sorted(sizes[sizes > 0].index, key=str)
        short = {
            str(label): int(held.get(label, 0))
            for label in classes
            if held.get(label, 0) < MIN_TEST_CLASS_ROWS
        }
        if not short:
            return []
        thin = {
            str(label): int(sizes[label])
            for label in classes
            if sizes[label] < MIN_SCORED_ROWS
        }
        lacking = part.absent(target.astype(str).to_numpy(), thin)
        details = {
            "short": short,
            "thin": thin,
            "absent": lacking,
            "minimum": MIN_TEST_CLASS_ROWS,
        }
        prefix = (
            f"the test rows hold fewer than {MIN_TEST_CLASS_ROWS} rows of "
            f"class(es) {sorted(short)} ({short}), too few to score the "
            "task's metrics on them"
        )
        if set(short) - set(thin) or lacking:
            raise errors.BlockedError(
                f"{prefix}; provide more of their rows, raise validation.test "
                f"or stratify (a class needs {MIN_SCORED_ROWS} rows to score "
                f"and {MIN_CLASS_ROWS} to fill every part; too thin in: "
                f"{lacking})",
                details,
            )
        if len(classes) - len(short) < MIN_SCORED_CLASSES:
            raise errors.BlockedError(
                f"{prefix}, and no split can reach the minimum: class(es) "
                f"{sorted(thin)} have fewer than {MIN_SCORED_ROWS} rows "
                f"({thin}), which leaves fewer than {MIN_SCORED_CLASSES} "
                "classes a score can contrast; provide more of their rows",
                details,
            )
        note = (
            f"class(es) {sorted(thin)} have fewer than {MIN_SCORED_ROWS} rows "
            f"({thin}), too few for any split to hold {MIN_TEST_CLASS_ROWS} "
            f"test rows and keep {MIN_STRATUM_ROWS} for training; they hold "
            f"{short} test rows, so their per-class scores are not evidence"
        )
        return [note]

    def split(self, frame: pandas.DataFrame) -> Split:
        """Splits the dataset.

        Errors from the chosen strategy propagate: a `BlockedError` when it
        cannot serve the task or split the data without leakage, and a
        `DataError` when a stratified holdout cannot hold every class.

        Args:
            frame: The full dataset including the target column.

        Returns:
            Manifest, development data and the sealed test set.
        """
        name = (
            splits.Preset.name
            if streaming.SPLIT_COLUMN in frame.columns
            else self.strategy
        )
        strategy = Partitioner.strategies[name](self.spec, self.task)
        part = strategy.reserve(frame, strategy.partition(frame))
        unscored = self.support(frame, part)
        if unscored:
            part = part.note(*unscored)
        if strategy.exchangeable:
            part = self.disclose(frame, part)
        manifest = Manifest.draw(
            part,
            strategy=name,
            seed=self.spec.validation.seed,
            entities=(
                self.spec.validation.entities if strategy.declared else None
            ),
        )
        logger.info(
            "split with %s: %d development rows, %d test rows, %d folds",
            name,
            len(part.development),
            len(part.test),
            len(part.folds),
        )
        target_name = self.spec.data.target
        features = frame.drop(columns=[target_name])
        target = frame[target_name]
        locked = lockbox.Resident(
            features.iloc[part.test].reset_index(drop=True),
            target.iloc[part.test].reset_index(drop=True),
            manifest.test,
        )
        return Split(
            manifest=manifest,
            features=features.iloc[part.development].reset_index(drop=True),
            target=target.iloc[part.development].reset_index(drop=True),
            test=locked,
        )
