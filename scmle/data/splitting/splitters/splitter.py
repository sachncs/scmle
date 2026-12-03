"""The strategy registry and the splitter that applies it."""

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
from scmle.data.splitting.splitters.partitions import DUPLICATE_AWARE
from scmle.data.splitting.splitters.partitions import Manifest
from scmle.data.splitting.splitters.partitions import MIN_CLASS_ROWS
from scmle.data.splitting.splitters.partitions import MIN_SCORED_CLASSES
from scmle.data.splitting.splitters.partitions import MIN_SCORED_ROWS
from scmle.data.splitting.splitters.partitions import MIN_STRATUM_ROWS
from scmle.data.splitting.splitters.partitions import MIN_TEST_CLASS_ROWS
from scmle.data.splitting.splitters.partitions import Partition
from scmle.data.splitting.splitters.partitions import Partitioner
from scmle.data.splitting.splitters.partitions import Split
from scmle.data.splitting.splitters.partitions import THIN_TEST_ROWS
from scmle.data.splitting.splitters.partitions import tuplify

STRATEGIES: dict[str, type[Partitioner]] = {
    strategy.name: strategy
    for strategy in (
        splits.Random,
        splits.Stratified,
        splits.Events,
        splits.Multilabel,
        splits.Treatment,
        splits.Preset,
        splits.Group,
        temporal.Chronology,
        temporal.Rolling,
        temporal.Succession,
        spatial.Tiling,
    )
}

# Strategies whose manifest records the declared `validation.entities`.
ENTITY_AWARE = frozenset({temporal.Chronology.name, temporal.Rolling.name})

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


def scheme(spec: tasks.Config, task: tasks.Task) -> str:
    """Chooses the split strategy for a project.

    Args:
        spec: Project specification.
        task: Resolved task type.

    Returns:
        The explicit strategy, or for `auto` the one matching the data
        structure: temporal, then group, then stratified / random.
    """
    requested = spec.validation.strategy
    if requested != "auto":
        return requested
    if spec.data.time:
        return "temporal"
    if spec.data.group:
        return "group"
    if task in TASK_STRATEGIES:
        return TASK_STRATEGIES[task]
    return "stratified" if task.classification else "random"


def absent(
    labels: numpy.ndarray, part: Partition, thin: dict[str, int]
) -> dict[str, list[str]]:
    """Names the scored parts too thin in each thin class.

    A model fit where a class is present predicts it, and a probability
    metric is undefined on scored rows that lack it, so every class must be
    in the test rows and in the validation rows of every fold. A fit's own
    holdouts (early stopping, calibration) stratify only classes of
    `MIN_STRATUM_ROWS` rows and may otherwise drop one, so every training
    fold must hold that many of each class.

    Args:
        labels: The class of each row of the table, as text.
        part: The partition the strategy drew.
        thin: Each thin class and its rows.

    Returns:
        Each thin class short in some part, mapped to those parts (`test`,
        `fold k training`, `fold k validation`).
    """
    dev = labels[part.development]
    parts = {"test": (labels[part.test], THIN_TEST_ROWS)}
    for k, (fit, check) in enumerate(part.folds):
        parts[f"fold {k} training"] = (dev[fit], MIN_STRATUM_ROWS)
        parts[f"fold {k} validation"] = (dev[check], 1)
    missing = {
        label: [
            name
            for name, (rows, least) in parts.items()
            if int((rows == label).sum()) < least
        ]
        for label in sorted(thin)
    }
    return {label: names for label, names in missing.items() if names}


class Splitter:
    """Selects and applies the validation protocol for a project.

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
        self.strategy = scheme(spec, task)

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
        user declares them with `data.group_column`, and a charter run's
        custody carve keeps copies of one record together. The share is
        recorded so a memorising score stays visible.

        Args:
            frame: The full dataset.
            part: The partition, unchanged.

        Returns:
            `part` itself when no test row repeats a development record;
            otherwise `part` with a note counting those rows.
        """
        groups = duplicates.group(frame, self.select(frame))
        seen = set(groups[part.development].tolist()) - {
            duplicates.NOT_DUPLICATED
        }
        repeated = int(numpy.isin(groups[part.test], list(seen)).sum())
        if not repeated:
            return part
        notes = [
            *part.notes,
            (
                f"{repeated} of {len(part.test)} test rows repeat a "
                "development record; rows are treated as exchangeable "
                "draws (set data.group_column if copies belong to one "
                "entity)"
            ),
        ]
        return Partition(part.development, part.test, part.folds, notes)

    def reserve(
        self,
        frame: pandas.DataFrame,
        strategy: splits.Stratified,
        part: Partition,
    ) -> Partition:
        """Gives each class its test rows, keeping the rest for training.

        A proportional holdout gives a class of `c` rows about
        `c * test_fraction` test rows, none at all for a small class. Each
        class of at least `MIN_SCORED_ROWS` rows gets at least
        `MIN_TEST_CLASS_ROWS` test rows. A thinner class, whose score is not
        evidence under any split, gets exactly `THIN_TEST_ROWS` test rows
        and keeps the rest for its folds, so it is in the test rows and in
        every fold; a class of fewer than `MIN_CLASS_ROWS` rows cannot be,
        and is left as drawn for the fold and support gates to refuse. The
        rows moved are drawn with the validation seed and the folds are
        drawn again. `support` then refuses or discloses what is short.

        Args:
            frame: The full dataset including the target column.
            strategy: The stratified strategy that drew `part`.
            part: Its partition.

        Returns:
            `part` itself when no class needs rows; otherwise the partition
            with the moved rows and new folds.
        """
        labels = frame[self.spec.data.target].to_numpy()
        rng = numpy.random.default_rng(self.spec.validation.seed)
        dev, test = part.development, part.test
        taken, given = [], []
        for label in sorted(set(labels.tolist()), key=str):
            kept = dev[labels[dev] == label]
            held = test[labels[test] == label]
            rows = len(kept) + len(held)
            wanted = min(MIN_TEST_CLASS_ROWS, rows - MIN_STRATUM_ROWS)
            if MIN_CLASS_ROWS <= rows < MIN_SCORED_ROWS:
                wanted = THIN_TEST_ROWS
                if len(held) > wanted:
                    given.append(
                        rng.choice(held, len(held) - wanted, replace=False)
                    )
            if wanted > len(held):
                taken.append(
                    rng.choice(kept, wanted - len(held), replace=False)
                )
        if not taken and not given:
            return part
        moved = numpy.concatenate([*taken, numpy.array([], dtype=dev.dtype)])
        back = numpy.concatenate([*given, numpy.array([], dtype=dev.dtype)])
        dev = numpy.union1d(numpy.setdiff1d(dev, moved), back)
        test = numpy.union1d(numpy.setdiff1d(test, back), moved)
        notes: list[str] = []
        folds = strategy.fold(frame, dev, notes)
        return Partition(dev, test, folds, notes)

    def support(self, frame: pandas.DataFrame, part: Partition) -> list[str]:
        """Refuses test rows that cannot score the task's classes.

        Binary and multiclass metrics are read per class, and with fewer
        than `MIN_TEST_CLASS_ROWS` test rows even a perfect score on a class
        cannot be told from guessing (see the constant). A class with at
        least `MIN_SCORED_ROWS` rows must reach that count: a split that
        leaves it short could have scored it. A thinner class cannot; it is
        disclosed as unscored if `MIN_SCORED_CLASSES` classes are scored and
        no scored part is too thin in it (`absent`).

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
        lacking = absent(target.astype(str).to_numpy(), part, thin)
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
        strategy = STRATEGIES[name](self.spec, self.task)
        part = strategy.partition(frame)
        if isinstance(strategy, splits.Stratified):
            part = self.reserve(frame, strategy, part)
        unscored = self.support(frame, part)
        if unscored:
            part = Partition(
                part.development,
                part.test,
                part.folds,
                [*part.notes, *unscored],
            )
        if name in DUPLICATE_AWARE:
            part = self.disclose(frame, part)
        manifest = Manifest(
            strategy=name,
            seed=self.spec.validation.seed,
            training=tuplify(part.development),
            test=tuplify(part.test),
            folds=tuple((tuplify(a), tuplify(b)) for a, b in part.folds),
            notes=tuple(part.notes),
            entities=(
                self.spec.validation.entities if name in ENTITY_AWARE else None
            ),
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
            manifest,
            features.iloc[part.development].reset_index(drop=True),
            target.iloc[part.development].reset_index(drop=True),
            locked,
        )
