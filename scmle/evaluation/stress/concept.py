"""Concept shift: how much of the shift's loss is in Y given X (I3).

`Concept` splits the change in loss from the development rows (the
source) to the evaluation rows (the target) into a covariate part, the
change importance weighting of the source rows predicts, and a concept
part, what is left once the inputs are reweighted: the change in how the
label follows the inputs (Zhang et al., Lipton et al. [170]). It needs the
target rows' labels.

`Loss` gives the per-row loss both this test and the domain test
(`domains`) read: the error indicator for a classifier, the squared error
for a regression.
"""

import dataclasses
import logging
import math
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import base
from sklearn import impute
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing

from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Loss:
    """The per-row loss of a fitted model.

    Attributes:
        task: The task: a classifier's loss is its error indicator, any
            other model's the squared error.
    """

    task: tasks.Task

    def rows(
        self, model: Any, features: pandas.DataFrame, target: pandas.Series
    ) -> numpy.ndarray:
        """Each row's loss.

        Args:
            model: The fitted model.
            features: The rows.
            target: Their labels.

        Returns:
            One loss per row: 1.0 for a misclassified row and 0.0 for a
            correct one, or the squared error.
        """
        predicted = numpy.asarray(model.predict(features))
        truth = target.to_numpy()
        if self.task.classification:
            return (predicted != truth).astype(float)
        return (predicted.astype(float) - truth.astype(float)) ** 2


class Concept(probe.Probe):
    """I3: the shift's loss split into a covariate and a concept part.

    The candidate is refitted (`sklearn.base.clone`) on `folds` folds of
    the development rows; each development row's loss comes from the fold
    model that did not see it (the source loss L_S) and each evaluation
    row's loss is the mean over the fold models (the target loss L_T), so
    both read the same models. A logistic domain classifier on the scaled
    numeric columns, cross-fitted over both sets, gives each development
    row the importance weight p / (1 - p) times the size ratio, with p
    clipped to [`clip`, 1 - `clip`]. The weighted source loss L_W is what
    the target loss would be if only the inputs had moved, so L_W - L_S is
    the covariate part and the statistic L_T - L_W the concept part. Its
    percentile interval comes from resampling the two sets independently,
    `probe.RESAMPLES` times, and is held to `concept`. Opt-in group
    `shift`. Catalogue id I3, reference [170] of ml_testing.md.

    Attributes:
        folds: Folds of the development rows, 5. Derivation: the K-fold
            default the other refitting tests use (`Splits.folds`).
        clip: Clip of the domain probability, 0.01. Derivation: no
            development row then carries more than 99 times the size ratio
            in weight, which keeps the effective sample size of a mild
            shift near the row count.
        concept: Ceiling on the concept part, 0.0. Derivation: any concept
            loss the interval shows at size `alpha` = 0.05 (section 0); a
            practical margin is left to the release configuration.
    """

    name = "shift_concept"
    ids = ("I3",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.MID
    citations = ("[170]",)
    tasks = tasks.STANDARD_TASKS
    folds: ClassVar[int] = 5
    clip: ClassVar[float] = 0.01
    concept: ClassVar[float] = 0.0
    passes = 0.0
    units = folds

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Refits on the development folds and splits the loss change.

        Args:
            inputs: The candidate with its development rows and labels.

        Returns:
            Fail when the concept part's lower bound exceeds `concept`,
            pass otherwise; unassessable without development rows and
            labels, without target labels, without a numeric column for
            the weights, or for a model that cannot be cloned; truncated
            when the deadline cut the refits or the resampling.
        """
        reason = self.missing(inputs)
        if reason:
            return self.refuse(reason)
        reference = cast("pandas.DataFrame", inputs.reference)
        reference = reference.reset_index(drop=True)
        labels = cast("pandas.Series", inputs.labels).reset_index(drop=True)
        labelled = inputs.target.notna().to_numpy()
        features = inputs.features[labelled].reset_index(drop=True)
        target = inputs.target[labelled].reset_index(drop=True)
        loss = Loss(task=inputs.task)
        source = numpy.zeros(len(reference))
        shifted = numpy.zeros(len(features))
        splitter = model_selection.KFold(
            self.folds, shuffle=True, random_state=inputs.seed
        )
        for done, (train, held) in enumerate(splitter.split(reference)):
            late = self.cutoff(inputs, done=done, planned=self.folds)
            if late is not None:
                return late
            model = cast("models.Estimator", base.clone(inputs.estimator)).fit(
                reference.iloc[train], labels.iloc[train]
            )
            source[held] = loss.rows(
                model, reference.iloc[held], labels.iloc[held]
            )
            shifted += loss.rows(model, features, target) / self.folds
        weights = self.weights(inputs, reference, features)
        return self.split(inputs, source, shifted, weights)

    def missing(self, inputs: diagnostics.Input) -> str:
        """Why the decomposition cannot run, if it cannot.

        Args:
            inputs: The candidate and its data.

        Returns:
            The reason, or "".
        """
        if inputs.reference is None or inputs.labels is None:
            return "no development rows and labels: the source loss is unknown"
        if not inputs.target.notna().any():
            return (
                "the evaluation rows carry no target labels, which the "
                "concept part needs"
            )
        if not self.columns(inputs):
            return "no numeric column for the importance weights"
        try:
            base.clone(inputs.estimator)
        except TypeError:
            # handled: returned as the refusal reason the probe reports
            return "the model cannot be cloned for refits"
        return ""

    @staticmethod
    def columns(inputs: diagnostics.Input) -> list[str]:
        """The numeric columns both sets hold.

        Args:
            inputs: The candidate and its data.

        Returns:
            The numeric plan columns in the evaluation and development rows.
        """
        reference = inputs.reference
        return [
            c
            for c in inputs.plan.numeric
            if c in inputs.features.columns
            and reference is not None
            and c in reference.columns
        ]

    def weights(
        self,
        inputs: diagnostics.Input,
        reference: pandas.DataFrame,
        features: pandas.DataFrame,
    ) -> numpy.ndarray:
        """The importance weight of each development row, mean one.

        Args:
            inputs: The candidate and its data, for the seed and columns.
            reference: The development rows.
            features: The labelled evaluation rows.

        Returns:
            p / (1 - p) times the size ratio, p the cross-fitted domain
            probability clipped to [`clip`, 1 - `clip`], scaled to mean 1.
        """
        columns = self.columns(inputs)
        stacked = pandas.concat(
            [reference[columns], features[columns]], ignore_index=True
        ).apply(pandas.to_numeric, errors="coerce")
        domain = numpy.r_[
            numpy.zeros(len(reference)), numpy.ones(len(features))
        ]
        classifier = pipeline.make_pipeline(
            impute.SimpleImputer(strategy="median"),
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(max_iter=1000),
        )
        chance = numpy.asarray(
            model_selection.cross_val_predict(
                classifier,
                stacked,
                domain,
                cv=model_selection.StratifiedKFold(
                    self.folds, shuffle=True, random_state=inputs.seed
                ),
                method="predict_proba",
            )
        )[: len(reference), 1]
        chance = numpy.clip(chance, self.clip, 1.0 - self.clip)
        weights = chance / (1.0 - chance) * len(reference) / len(features)
        return weights / weights.mean()

    def split(
        self,
        inputs: diagnostics.Input,
        source: numpy.ndarray,
        shifted: numpy.ndarray,
        weights: numpy.ndarray,
    ) -> verdict.Verdict:
        """Resamples both sets and holds the concept part to `concept`.

        Args:
            inputs: The evaluation data, with its seed and deadline.
            source: Each development row's out-of-fold loss.
            shifted: Each evaluation row's mean fold-model loss.
            weights: Each development row's importance weight.

        Returns:
            The verdict on the concept part, with the covariate part, the
            three losses and the weights' effective sample size beside it.
        """
        rng = numpy.random.default_rng(inputs.seed)
        estimate = self.part(source, shifted, weights)
        scores: list[float] = []
        attempted = 0
        while attempted < probe.RESAMPLES and not inputs.expired():
            first = rng.integers(0, len(source), len(source))
            second = rng.integers(0, len(shifted), len(shifted))
            attempted += 1
            scores.append(
                self.part(source[first], shifted[second], weights[first])
            )
        tail = (1.0 - probe.LEVEL) / 2.0
        enough = len(scores) >= probe.FEWEST
        interval = probe.Interval(
            estimate=estimate,
            low=float(numpy.quantile(scores, tail)) if enough else None,
            high=float(numpy.quantile(scores, 1.0 - tail)) if enough else None,
            planned=probe.RESAMPLES,
            attempted=attempted,
            kept=len(scores),
        )
        weighted = float(numpy.average(source, weights=weights))
        return self.decide(
            interval,
            verdict.Ceiling(name="concept", value=self.concept),
            {
                "covariate": weighted - float(source.mean()),
                "total": float(shifted.mean() - source.mean()),
                "source": float(source.mean()),
                "weighted": weighted,
                "target": float(shifted.mean()),
                "effective": float(weights.sum() ** 2 / (weights**2).sum()),
                "unlabelled": int(inputs.target.isna().sum()),
            },
        )

    @staticmethod
    def part(
        source: numpy.ndarray, shifted: numpy.ndarray, weights: numpy.ndarray
    ) -> float:
        """The concept part: target loss less weighted source loss.

        Args:
            source: Development rows' losses.
            shifted: Evaluation rows' losses.
            weights: Development rows' weights.

        Returns:
            L_T - L_W.
        """
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0.0:
            return float(shifted.mean() - source.mean())
        return float(shifted.mean() - numpy.dot(weights, source) / total)
