"""What monitoring does differently for each task a served model solves.

A served bundle names its task (`scmle.contracts.tasks.Task`). Shadow
evaluation, the prediction journal, the drift watcher and the A/B analysis
each treat a binary classifier, a multiclass classifier and a regressor a
little differently: which output they read, when two predictions differ and
how an arm is scored. `Behaviour` holds those differences, one subclass per
task registered through `__init_subclass__`; a task with no subclass gets the
base behaviour (predictions only, compared exactly, scored as replayed
values).
"""

import logging
from typing import Any
from typing import ClassVar

import numpy

from scmle.contracts import tasks
from scmle.evaluation import replay

logger = logging.getLogger(__name__)
# Share of the champion's spread within which two regression predictions
# agree. Policy: a tenth of a standard deviation is below the noise of any
# model worth comparing, so only a material change counts as disagreement.
SPREAD = 0.1
# Tolerance used when the champion's predictions have no spread at all.
FLOOR = 1e-9


class Behaviour:
    """The base behaviour, for a task with no subclass of its own.

    Attributes:
        kinds: Each registered task's value mapped to its subclass.
        task: The task a subclass is registered for; None on the base.
    """

    kinds: ClassVar[dict[str, type["Behaviour"]]] = {}
    task: ClassVar[tasks.Task | None] = None

    def __init_subclass__(cls, task: tasks.Task, **rest: Any) -> None:
        """Registers a subclass for its task.

        Args:
            task: The task the subclass describes.
            **rest: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**rest)
        cls.task = task
        Behaviour.kinds[task.value] = cls

    @classmethod
    def of(cls, task: str) -> "Behaviour":
        """The behaviour of a task.

        Args:
            task: The task's value, as a bundle schema names it.

        Returns:
            Its registered behaviour, else the base one.
        """
        return cls.kinds.get(str(task), Behaviour)()

    def score(self, model: Any, data: Any) -> numpy.ndarray | None:
        """The positive-class probability a model gives, if the task has one.

        Args:
            model: A fitted model or bundle with `predict_proba`.
            data: The rows to score.

        Returns:
            None: only a binary task has one positive-class probability.
        """
        del model, data
        return None

    def output(self, model: Any, data: Any) -> Any:
        """The output drift is measured on: the score, else the predictions.

        Args:
            model: A fitted model or bundle.
            data: The rows to score.

        Returns:
            The positive-class probability for a binary task, otherwise the
            predictions.
        """
        scored = self.score(model, data)
        return model.predict(data) if scored is None else scored

    def disagree(self, served: numpy.ndarray, shadowed: numpy.ndarray) -> float:
        """The share of rows on which two models' predictions differ.

        Args:
            served: The champion's predictions.
            shadowed: The challenger's predictions, row for row.

        Returns:
            The share of rows whose predictions are not equal.
        """
        return float(numpy.mean(served != shadowed))

    def stand(
        self,
        predictions: numpy.ndarray,
        probabilities: numpy.ndarray | None,
        classes: numpy.ndarray | None,
    ) -> Any:
        """A stand-in model that replays stored outputs to a metric.

        Args:
            predictions: The stored predictions.
            probabilities: The stored class probabilities, if any.
            classes: Class labels in probability-column order.

        Returns:
            A model that replays the predictions as values.
        """
        del probabilities, classes
        return replay.Replayed(predictions)

    def positive(self, classes: numpy.ndarray | None) -> Any:
        """The positive class a metric scores against.

        Args:
            classes: Class labels in probability-column order.

        Returns:
            None: only a binary task has a positive class.
        """
        del classes
        return None


class Multiclass(Behaviour, task=tasks.Task.MULTICLASS):
    """A multiclass classifier: scored from its stored probabilities."""

    def stand(
        self,
        predictions: numpy.ndarray,
        probabilities: numpy.ndarray | None,
        classes: numpy.ndarray | None,
    ) -> Any:
        """A stand-in classifier that replays predictions and probabilities.

        Args:
            predictions: The stored predicted labels.
            probabilities: The stored class probabilities, if any.
            classes: Class labels in probability-column order.

        Returns:
            The replaying classifier.
        """
        return replay.Predictions(predictions, probabilities, classes)


class Binary(Multiclass, task=tasks.Task.BINARY):
    """A binary classifier: it also has a positive class and its probability."""

    def score(self, model: Any, data: Any) -> numpy.ndarray | None:
        """The positive-class probability, the second probability column.

        Args:
            model: A fitted model or bundle with `predict_proba`.
            data: The rows to score.

        Returns:
            One probability per row.
        """
        return numpy.asarray(model.predict_proba(data))[:, 1]

    def positive(self, classes: numpy.ndarray | None) -> Any:
        """The positive class: the second class label.

        Args:
            classes: Class labels in probability-column order.

        Returns:
            The second label, or None when the labels are unknown.
        """
        return None if classes is None else classes[1]


class Regression(Behaviour, task=tasks.Task.REGRESSION):
    """A regressor: two predictions agree within a share of the spread."""

    def disagree(self, served: numpy.ndarray, shadowed: numpy.ndarray) -> float:
        """The share of rows whose predictions are further apart than `SPREAD`.

        Args:
            served: The champion's predictions.
            shadowed: The challenger's predictions, row for row.

        Returns:
            The share of rows further apart than `SPREAD` times the
            champion's standard deviation (`FLOOR` when it has none).
        """
        tolerance = SPREAD * float(numpy.std(served)) or FLOOR
        differ = numpy.abs(served.astype(float) - shadowed.astype(float))
        return float(numpy.mean(differ > tolerance))
