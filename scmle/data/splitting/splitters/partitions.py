"""Split records and the partitioner interface."""

import abc
import dataclasses
import hashlib
import logging
import math
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts import tasks
from scmle.data.splitting.splitters.lockbox import Lockbox

logger = logging.getLogger(__name__)

MIN_STRATUM_ROWS = 2


# One-sided error rate at which a class's test rows must carry evidence.
EVIDENCE_ALPHA = 0.05
# Fewest test rows of each class a classification split may hold. With all
# `m` test rows of a class predicted right, the one-sided exact upper bound
# at `EVIDENCE_ALPHA` of the error rate on that class is
# `1 - EVIDENCE_ALPHA ** (1 / m)`; it falls below one half, a coin, only
# from `m >= ln(EVIDENCE_ALPHA) / ln(1 / 2)` on, so 5. With fewer, even a
# perfect score on the class cannot be told from guessing; with none, ROC
# AUC is undefined and F1 scores a single class.
MIN_TEST_CLASS_ROWS = math.ceil(math.log(EVIDENCE_ALPHA) / math.log(0.5))


# Fewest rows a class needs for any split to score it: `MIN_TEST_CLASS_ROWS`
# test rows plus the `MIN_STRATUM_ROWS` development rows its folds need. A
# thinner class is "thin": no split can give its score evidence, so the
# shortfall is in the data, not in the split; the split discloses it.
MIN_SCORED_ROWS = MIN_TEST_CLASS_ROWS + MIN_STRATUM_ROWS


# Test rows the stratified strategy gives a thin class. A model fit on the
# development rows predicts every class it saw there, and a probability
# metric (log loss, multiclass ROC AUC) is undefined when a class it
# predicts has no row in the scored rows. One row is the fewest that keeps
# the class scorable; a thin class's score is not evidence at any count it
# can reach, so its other rows go to the development folds.
THIN_TEST_ROWS = 1


# Fewest rows a thin class needs to be in every scored part with enough
# rows to fit: `THIN_TEST_ROWS` test rows, and `d` development rows such
# that every training fold keeps `MIN_STRATUM_ROWS` of them, since a fit's
# own holdouts (early stopping, calibration) stratify only on classes of
# that many rows and can otherwise drop a class the scorer then expects.
# The rarest class sets K = d (`Stratified.fold`), so a training fold holds
# d - 1 rows, at least `MIN_STRATUM_ROWS` from d = `MIN_STRATUM_ROWS + 1` on
# (and K = d >= `MIN_FOLDS`). With fewer rows some fold or the test rows
# lack the class, so the split refuses instead of failing trials.
MIN_CLASS_ROWS = THIN_TEST_ROWS + MIN_STRATUM_ROWS + 1


# Fewest classes whose test rows must reach `MIN_TEST_CLASS_ROWS` for a
# classification split to be scored. A score contrasts classes: with only
# one class carrying evidence, every metric reduces to the rate on that
# class, which predicting it for every row attains, so the score cannot be
# told from a constant at `EVIDENCE_ALPHA`. Two scored classes make the
# least contrast; the other (thin) classes are then disclosed as unscored.
MIN_SCORED_CLASSES = 2


MIN_FOLDS = 2


Fold = tuple[numpy.ndarray, numpy.ndarray]


MIN_ROLLING_TRAIN = 10


MIN_ROLLING_FOLDS = 2


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Manifest:
    """Immutable record of how rows were partitioned.

    Attributes:
        strategy: Name of the strategy that produced the split.
        seed: Random seed used.
        training: Row ids of the development partition.
        test: Row ids of the locked test partition.
        folds: Cross-validation folds as positions within the development
            partition.
        notes: Adjustments made while splitting (for example fewer folds).
        entities: For a temporal or rolling split, the declared
            `validation.entities` (`known` or `unseen`); None otherwise.
    """

    strategy: str
    seed: int
    training: tuple[int, ...]
    test: tuple[int, ...]
    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    notes: tuple[str, ...] = ()
    entities: str | None = None

    spelling: ClassVar[records.Spelling] = records.Spelling(
        renames={"train_ids": "training", "test_ids": "test"}
    )
    """Field names to the stored keys; `read` gives the field names back."""

    @classmethod
    def draw(
        cls,
        part: "Partition",
        *,
        strategy: str,
        seed: int,
        entities: str | None = None,
    ) -> "Manifest":
        """Records a partition a strategy drew.

        Args:
            part: The partition, whose ids, folds and notes are recorded.
            strategy: Name of the strategy that drew it.
            seed: Random seed used.
            entities: The declared `validation.entities` for a strategy
                that records it; None otherwise.

        Returns:
            The manifest, with every id a plain Python int.
        """
        return cls(
            strategy=strategy,
            seed=seed,
            training=tuple(int(v) for v in part.development),
            test=tuple(int(v) for v in part.test),
            folds=tuple(
                (tuple(int(v) for v in fit), tuple(int(v) for v in held))
                for fit, held in part.folds
            ),
            notes=tuple(part.notes),
            entities=entities,
        )

    @property
    def fingerprint(self) -> str:
        """The first 16 hex digits of a SHA-256 hash of the entire split.

        The hash covers the strategy name, seed, train and test ids and folds,
        so equal splits have equal fingerprints.
        """
        payload = repr(
            (
                self.strategy,
                self.seed,
                self.training,
                self.test,
                self.folds,
            )
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def encode(self) -> dict[str, Any]:
        """Converts the manifest to a JSON-serializable mapping.

        Returns:
            A dict with the strategy, seed, fingerprint, row counts, the train
            and test ids as lists under `training` and `test`, the folds as
            `{"train": ..., "val": ...}` dicts of positions, the notes as a
            list and, for a temporal or rolling split, the declared
            `entities`.
        """
        declared = {} if self.entities is None else {"entities": self.entities}
        return self.spelling.write(
            declared
            | {
                "strategy": self.strategy,
                "seed": self.seed,
                "fingerprint": self.fingerprint,
                "n_train": len(self.training),
                "n_test": len(self.test),
                "train_ids": list(self.training),
                "test_ids": list(self.test),
                "folds": [
                    {"train": list(train), "val": list(val)}
                    for train, val in self.folds
                ],
                "notes": list(self.notes),
            }
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Partition:
    """Raw output of a split strategy.

    Attributes:
        development: Row ids available for model development.
        test: Row ids reserved for the final test.
        folds: Cross-validation folds over positions in `development`.
        notes: Adjustments made while splitting.
    """

    development: numpy.ndarray
    test: numpy.ndarray
    folds: list[Fold]
    notes: list[str] = dataclasses.field(default_factory=list)

    def note(self, *added: str) -> "Partition":
        """This partition with more notes.

        Args:
            *added: Notes to append.

        Returns:
            A copy with the same rows and folds and `added` after the notes.
        """
        return dataclasses.replace(self, notes=[*self.notes, *added])

    def absent(
        self, labels: numpy.ndarray, thin: dict[str, int]
    ) -> dict[str, list[str]]:
        """Names the scored parts too thin in each thin class.

        A model fit where a class is present predicts it, and a probability
        metric is undefined on scored rows that lack it, so every class must
        be in the test rows and in the validation rows of every fold. A
        fit's own holdouts (early stopping, calibration) stratify only
        classes of `MIN_STRATUM_ROWS` rows and may otherwise drop one, so
        every training fold must hold that many of each class.

        Args:
            labels: The class of each row of the table, as text.
            thin: Each thin class and its rows.

        Returns:
            Each thin class short in some part, mapped to those parts
            (`test`, `fold k training`, `fold k validation`).
        """
        dev = labels[self.development]
        parts = {"test": (labels[self.test], THIN_TEST_ROWS)}
        for k, (fit, check) in enumerate(self.folds):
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


@dataclasses.dataclass(slots=True)
class Split:
    """Everything produced by splitting a dataset.

    Attributes:
        manifest: Immutable split record.
        features: Development features (target removed).
        target: Development labels.
        test: The sealed test partition.
    """

    manifest: Manifest
    features: pandas.DataFrame
    target: pandas.Series
    test: Lockbox


class Partitioner(abc.ABC):
    """One validation protocol (holdout + cross-validation folds).

    A subclass that sets its own `name` registers itself in `strategies`
    under that name, so the splitter finds it by its configured name.

    Attributes:
        name: Strategy name used in configuration.
        scope: Task types the strategy can serve.
        exchangeable: Whether the strategy draws rows as exchangeable, so
            the splitter counts the test rows that repeat a development
            record (`Splitter.disclose`).
        declared: Whether the manifest records the declared
            `validation.entities`.
        strategies: Every registered strategy by name.
        data: The data section of the project specification.
        validation: The validation section of the project specification.
        task: The resolved task type.
    """

    name: ClassVar[str]
    scope: ClassVar[frozenset[tasks.Task]] = frozenset(tasks.Task)
    exchangeable: ClassVar[bool] = False
    declared: ClassVar[bool] = False
    strategies: ClassVar[dict[str, type["Partitioner"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a subclass that names its own strategy.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if "name" in vars(cls):
            Partitioner.strategies[cls.name] = cls

    def __init__(self, spec: tasks.Config, task: tasks.Task) -> None:
        """Initializes the strategy.

        The task is checked by `check`, so a `BlockedError` from it
        propagates when the strategy cannot serve the task.

        Args:
            spec: Project specification.
            task: Resolved task type.
        """
        self.data = spec.data
        self.validation = spec.validation
        self.task = task
        self.check()

    def check(self) -> None:
        """Rejects tasks outside `scope`.

        Raises:
            BlockedError: If the strategy cannot serve the task.
        """
        if self.task not in self.scope:
            raise errors.BlockedError(
                f"{self.name} validation does not support {self.task.value}"
            )

    @abc.abstractmethod
    def partition(self, frame: pandas.DataFrame) -> Partition:
        """Splits the frame into development, test and folds.

        Args:
            frame: The full dataset including the target column.

        Returns:
            The development ids, test ids, folds and notes.

        Raises:
            BlockedError: If a leakage-free split is impossible.
        """

    def reserve(
        self,
        frame: pandas.DataFrame,  # noqa: ARG002 -- hook that the stratified strategy overrides and reads the frame in
        part: Partition,
    ) -> Partition:
        """Moves rows between the drawn parts; most strategies keep them.

        Args:
            frame: The full dataset including the target column.
            part: The partition this strategy drew.

        Returns:
            `part` itself. The stratified strategy gives each class its test
            rows instead.
        """
        return part
