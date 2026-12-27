"""Target validation: resolving the task from the actual target values."""

import logging
from typing import ClassVar

import pandas

from scmle.contracts import errors
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

TEXT_TARGET_MIN_CLASSES = 20
TEXT_TARGET_MAX_RATIO = 0.5
AMBIGUOUS_MAX_VALUES = 10
AMBIGUOUS_MAX_RATIO = 0.05
MIN_CLASSES = 2
BINARY_CLASSES = 2
MIN_EVENTS = 10
MIN_ARM_ROWS = 20


class Resolver:
    """Resolves the requested task against the actual target values.

    The base class resolves a request with no target check of its own
    (multilabel, multioutput, forecast, a new task) to the task it names;
    each subclass checks the target for the requests it lists and registers
    itself for them.

    Attributes:
        request: The task requested in the project specification.
        order: Listed ordinal label order (empty when none is given).
        requests: The task requests a subclass resolves.
        members: Each registered request to the subclass resolving it.
    """

    requests: ClassVar[frozenset[str]] = frozenset()
    members: ClassVar[dict[str, type["Resolver"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass for each request it lists.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        for request in cls.requests:
            Resolver.members[request] = cls

    def __init__(self, spec: tasks.Config) -> None:
        """Initializes the resolver.

        Args:
            spec: Project specification carrying the task request.
        """
        self.request = spec.task
        self.order = list(spec.data.order)

    @classmethod
    def choose(cls, spec: tasks.Config) -> "Resolver":
        """Builds the resolver registered for the requested task.

        Args:
            spec: Project specification carrying the task request.

        Returns:
            An instance of the subclass registered for `spec.task`, or of
            the base class when the request has no check of its own.
        """
        return cls.members.get(spec.task, Resolver)(spec)

    @staticmethod
    def quantitative(target: pandas.Series) -> bool:
        """Reports whether the target is numeric and not boolean.

        Args:
            target: The target column.

        Returns:
            True for a numeric, non-boolean dtype.
        """
        return pandas.api.types.is_numeric_dtype(
            target
        ) and not pandas.api.types.is_bool_dtype(target)

    def resolve(self, target: pandas.Series) -> tasks.Task:
        """Returns the concrete task type.

        Args:
            target: The target column.

        Returns:
            The concrete task type: the validated requested type, or for
            `auto` the inferred binary, multiclass or regression type.

        Raises:
            BlockedError: If the target has no non-missing values, the
                request and the data are inconsistent, or an `auto` request
                is ambiguous.
        """
        if target.isna().all():
            logger.debug("refused a target with no non-missing values")
            raise errors.BlockedError(
                f"target '{target.name}' has no non-missing values"
            )
        task = self.decide(target)
        logger.debug("resolved task request %s to %s", self.request, task)
        return task

    def decide(
        self,
        target: pandas.Series,  # noqa: ARG002 -- subclasses override with this signature
    ) -> tasks.Task:
        """Checks the target for this request and names the task.

        Args:
            target: The target column, with at least one non-missing value.

        Returns:
            The task the request names by value.
        """
        return tasks.Task(self.request)


class Survival(Resolver):
    """Resolves a survival request: durations must be positive numbers."""

    requests = frozenset({"survival"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Validates a survival request.

        Args:
            target: The duration column.

        Returns:
            `Task.SURVIVAL`.

        Raises:
            BlockedError: If the target is not numeric or has a value that
                is not greater than zero.
        """
        if not self.quantitative(target) or (target <= 0).any():
            logger.debug("refused a survival target")
            raise errors.BlockedError(
                "survival needs a numeric duration target greater than zero"
            )
        return tasks.Task.SURVIVAL


class Uplift(Resolver):
    """Resolves an uplift request: the outcome must be numeric."""

    requests = frozenset({"uplift"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """The outcome must be numeric (0/1 labels or a quantity).

        Args:
            target: The outcome column.

        Returns:
            `Task.UPLIFT`.

        Raises:
            BlockedError: If the outcome is not numeric.
        """
        if not self.quantitative(target):
            logger.debug("refused an uplift outcome")
            raise errors.BlockedError("uplift needs a numeric outcome")
        return tasks.Task.UPLIFT


class Ranking(Resolver):
    """Resolves a ranking request: grades are non-negative whole numbers."""

    requests = frozenset({"ranking"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Resolves a ranking target, requiring non-negative whole grades.

        Args:
            target: The relevance column.

        Returns:
            `Task.RANKING`.

        Raises:
            BlockedError: If any grade is missing, unparseable, negative or
                not a whole number.
        """
        values = pandas.to_numeric(target, errors="coerce")
        if values.isna().any() or (values < 0).any() or (values % 1 != 0).any():
            logger.debug("refused a ranking relevance target")
            raise errors.BlockedError(
                "ranking needs a relevance target of non-negative whole "
                "numbers (0 = not relevant)"
            )
        return tasks.Task.RANKING


class Ordinal(Resolver):
    """Resolves an ordinal request against the listed label order."""

    requests = frozenset({"ordinal"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Requires the listed order to match the labels in the data.

        Args:
            target: The ordinal label column.

        Returns:
            `Task.ORDINAL`.

        Raises:
            BlockedError: If a label in the data is missing from the listed
                order, or a listed label has no rows.
        """
        present = set(target.dropna().unique())
        listed = set(self.order)
        if present - listed:
            logger.debug("refused an ordinal order that omits data labels")
            raise errors.BlockedError(
                "ordinal_order omits label(s) present in the data: "
                f"{sorted(map(str, present - listed))}"
            )
        if listed - present:
            logger.debug("refused an ordinal order listing absent labels")
            raise errors.BlockedError(
                "ordinal_order lists label(s) with no rows: "
                f"{sorted(map(str, listed - present))}"
            )
        return tasks.Task.ORDINAL


class Regression(Resolver):
    """Resolves an explicit regression request."""

    requests = frozenset({"regression"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Validates an explicit regression request.

        Args:
            target: The target column.

        Returns:
            `Task.REGRESSION`.

        Raises:
            BlockedError: If the target is not numeric.
        """
        if not self.quantitative(target):
            logger.debug("refused a regression target that is not numeric")
            raise errors.BlockedError(
                "regression requested but the target is not numeric"
            )
        return tasks.Task.REGRESSION


class Classification(Resolver):
    """Resolves an explicit (possibly generic) classification request."""

    requests = frozenset(
        {"classification", "binary_classification", "multiclass_classification"}
    )

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Validates the class count against the request.

        Args:
            target: The target column.

        Returns:
            `Task.BINARY` for two classes, otherwise `Task.MULTICLASS`.

        Raises:
            BlockedError: If the target has fewer than two classes, a
                `binary_classification` request does not have exactly two,
                or a `multiclass_classification` request has only two.
        """
        classes = target.nunique(dropna=True)
        if classes < MIN_CLASSES:
            logger.debug("refused a classification target of %d", classes)
            raise errors.BlockedError(
                f"classification needs >=2 classes; target has {classes}"
            )
        binary = classes == BINARY_CLASSES
        if self.request == "binary_classification" and not binary:
            logger.debug("refused a binary request of %d classes", classes)
            raise errors.BlockedError(
                f"binary_classification requested but target has {classes} "
                "classes"
            )
        if self.request == "multiclass_classification" and binary:
            logger.debug("refused a multiclass request of two classes")
            raise errors.BlockedError(
                "multiclass_classification requested but target has 2 classes"
            )
        return tasks.Task.BINARY if binary else tasks.Task.MULTICLASS


class Auto(Resolver):
    """Infers the task of an `auto` request from the target values."""

    requests = frozenset({"auto"})

    def decide(self, target: pandas.Series) -> tasks.Task:
        """Infers the task; blocks when the choice is genuinely ambiguous.

        Args:
            target: The target column.

        Returns:
            `Task.BINARY` for two distinct values, `Task.MULTICLASS`
            for a non-numeric target with more, otherwise
            `Task.REGRESSION`.

        Raises:
            BlockedError: If the target has fewer than two distinct values,
                is non-numeric and looks like an identifier or free text,
                or is a small-cardinality integer for which classification
                versus regression is ambiguous.
        """
        classes = target.nunique(dropna=True)
        if classes < MIN_CLASSES:
            logger.debug("refused a target of %d distinct values", classes)
            raise errors.BlockedError(
                f"target '{target.name}' has {classes} distinct value(s); "
                "there is nothing to learn"
            )
        if (
            not self.quantitative(target)
            and classes > TEXT_TARGET_MIN_CLASSES
            and classes / max(len(target), 1) > TEXT_TARGET_MAX_RATIO
        ):
            logger.debug("refused an identifier-like target")
            raise errors.BlockedError(
                f"target '{target.name}' is non-numeric with {classes} "
                "distinct values: it looks like an identifier or free text, "
                "not a class label; choose another target"
            )
        if not self.quantitative(target):
            return (
                tasks.Task.BINARY
                if classes == BINARY_CLASSES
                else tasks.Task.MULTICLASS
            )
        if classes == BINARY_CLASSES:
            return tasks.Task.BINARY
        values = target.dropna()
        integral = bool((values % 1 == 0).all())
        if (
            integral
            and classes <= AMBIGUOUS_MAX_VALUES
            and classes / max(len(target), 1) < AMBIGUOUS_MAX_RATIO
        ):
            logger.debug("refused an ambiguous small-cardinality target")
            raise errors.BlockedError(
                f"target '{target.name}' looks like a small-cardinality "
                f"integer ({classes} values): classification vs regression "
                "is ambiguous; set task= explicitly"
            )
        return tasks.Task.REGRESSION


class Labels:
    """The label columns of one frame, checked against the task.

    Attributes:
        frame: The data holding the event, treatment or target columns.
    """

    def __init__(self, frame: pandas.DataFrame) -> None:
        """Holds the frame.

        Args:
            frame: The data holding the label columns.
        """
        self.frame = frame

    def events(self, column: str | None) -> None:
        """Requires a complete 0/1 event column with enough observed events.

        Args:
            column: Name of the event column, or None if not configured.

        Raises:
            BlockedError: If the column is missing, not 0/1, has gaps, or
                records fewer than `MIN_EVENTS` events (censoring everything
                leaves nothing to learn from).
        """
        if column is None or column not in self.frame.columns:
            logger.debug("refused a missing event column")
            raise errors.BlockedError(f"event column '{column}' not found")
        values = pandas.to_numeric(self.frame[column], errors="coerce")
        if values.isna().any() or not set(values.unique()) <= {0, 1}:
            logger.debug("refused an event column that is not 0/1")
            raise errors.BlockedError(
                f"event column '{column}' must hold 0 (censored) or 1 (event) "
                "in every row"
            )
        if int(values.sum()) < MIN_EVENTS:
            logger.debug("refused an event column with too few events")
            raise errors.BlockedError(
                f"only {int(values.sum())} event(s) observed; survival models "
                f"need at least {MIN_EVENTS}"
            )

    def treatment(self, column: str | None) -> None:
        """Requires a complete 0/1 treatment column with both arms present.

        Args:
            column: Name of the treatment column, or None if not configured.

        Raises:
            BlockedError: If the column is missing, not 0/1, has gaps, or one
                arm is empty or smaller than `MIN_ARM_ROWS` rows.
        """
        if column is None or column not in self.frame.columns:
            logger.debug("refused a missing treatment column")
            raise errors.BlockedError(f"treatment column '{column}' not found")
        values = pandas.to_numeric(self.frame[column], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            logger.debug("refused a treatment column that is not 0/1")
            raise errors.BlockedError(
                f"treatment column '{column}' must hold 0 (control) or 1 "
                "(treated) in every row"
            )
        if min(int(values.sum()), int((1 - values).sum())) < MIN_ARM_ROWS:
            logger.debug("refused a treatment arm under %d rows", MIN_ARM_ROWS)
            raise errors.BlockedError(
                f"each arm needs at least {MIN_ARM_ROWS} rows"
            )

    def targets(self, columns: list[str], task: tasks.Task) -> None:
        """Requires every target column to exist, be complete and fit the task.

        Args:
            columns: Names of the target columns.
            task: Resolved task type; multilabel columns must hold 0/1, all
                others must be numeric and non-boolean.

        Raises:
            BlockedError: For a missing column, gaps, labels that are not 0/1
                (multilabel) or values that are not numeric (multioutput).
        """
        for column in columns:
            if column not in self.frame.columns:
                logger.debug("refused a missing target column")
                raise errors.BlockedError(f"target column '{column}' not found")
            values = self.frame[column]
            if values.isna().any():
                logger.debug("refused a target column with gaps")
                raise errors.BlockedError(
                    f"target column '{column}' has missing values"
                )
            if task is tasks.Task.MULTILABEL:
                if not values.isin([0, 1]).all():
                    logger.debug("refused a label column that is not 0/1")
                    raise errors.BlockedError(
                        f"label column '{column}' must hold 0 or 1"
                    )
            elif not Resolver.quantitative(values):
                logger.debug("refused a target column that is not numeric")
                raise errors.BlockedError(
                    f"target column '{column}' must be numeric"
                )
