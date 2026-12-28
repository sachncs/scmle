"""Drift detection, delayed-label performance and retraining advice."""

import abc
import dataclasses
import logging
from typing import Any
from typing import TYPE_CHECKING

import numpy
import pandas

import scmle.artifacts.bundle
from scmle.contracts import errors
from scmle.contracts import tasks
from scmle.evaluation import metrics
from scmle.monitoring import behaviour

if TYPE_CHECKING:
    from scmle.data import reference

logger = logging.getLogger(__name__)

STABLE = "stable"
MODERATE = "moderate"
HIGH = "high"
SEVERITY = {STABLE: 0, MODERATE: 1, HIGH: 2}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Thresholds:
    """Decision thresholds for monitoring.

    Attributes:
        moderate: PSI at which drift is noteworthy.
        high: PSI at which drift is large.
        breadth: Share of features with large drift that
            triggers a retraining recommendation.
        unseen: Unseen-category rate that needs investigation.
        labels: Labels needed before performance is judged.
        tolerance: Relative metric degradation tolerated.
    """

    moderate: float = 0.1
    high: float = 0.25
    breadth: float = 0.3
    unseen: float = 0.2
    labels: int = 30
    tolerance: float = 0.10

    def status(self, psi: float) -> str:
        """Classifies a PSI value.

        Args:
            psi: A population stability index.

        Returns:
            `high` at or above the `high` threshold, `moderate` at or above
            the `moderate` one, otherwise `stable`.
        """
        if psi >= self.high:
            return HIGH
        return MODERATE if psi >= self.moderate else STABLE


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shift:
    """Drift of one feature.

    Attributes:
        feature: Column name.
        psi: Noise-adjusted population stability index vs training.
        status: stable / moderate / high.
        missing_rate: Missing share in the new data.
        reference_missing_rate: Missing share in training.
        unseen_rate: Share of never-seen categories (categoricals).
        raw_psi: PSI before removing the sampling-noise floor.
    """

    feature: str
    psi: float
    status: str
    missing_rate: float
    reference_missing_rate: float
    unseen_rate: float
    raw_psi: float = 0.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Drift:
    """Input and output drift of a batch.

    Attributes:
        rows: Rows assessed.
        features: Per-feature drift, worst first.
        output_psi: Noise-adjusted PSI of the model's outputs.
        output_status: stable / moderate / high.
        output_raw_psi: Output PSI before removing the noise floor.
    """

    rows: int
    features: list[Shift]
    output_psi: float
    output_status: str
    output_raw_psi: float = 0.0

    @property
    def share(self) -> float:
        """The share of features with large drift."""
        flagged = sum(1 for f in self.features if f.status == HIGH)
        return flagged / max(len(self.features), 1)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Performance:
    """Delayed-label performance.

    Attributes:
        rows: Rows assessed.
        labeled_rows: Rows whose outcome is known.
        labeled_fraction: Outcome coverage.
        metrics: Metrics on labeled rows (empty if too few labels).
        reference_metrics: The same metrics at training time.
        rise: Oriented relative change per metric (negative is
            worse).
        status: `insufficient_labels`, `ok` or `degraded`.
    """

    rows: int
    labeled_rows: int
    labeled_fraction: float
    metrics: dict[str, float]
    reference_metrics: dict[str, float]
    rise: dict[str, float]
    status: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recommendation:
    """What to do about the model.

    Attributes:
        action: `none`, `investigate` or `retrain`.
        reasons: Evidence behind the action.
    """

    action: str
    reasons: list[str]

    @classmethod
    def advise(
        cls,
        drift: Drift,
        performance: Performance | None,
        thresholds: Thresholds,
        rules: tuple["Advisor", ...] | None = None,
    ) -> "Recommendation":
        """Combines the rules; the strongest action wins, all reasons are kept.

        Args:
            drift: Drift of the batch.
            performance: Performance on labeled rows, if any.
            thresholds: Decision thresholds.
            rules: Rules to apply; `DEFAULT_RULES` if None.

        Returns:
            The strongest action among `none`, `investigate` and `retrain`,
            with the reasons of every rule that fired.
        """
        order = {"none": 0, "investigate": 1, "retrain": 2}
        fired = [
            verdict
            for rule in (DEFAULT_RULES if rules is None else rules)
            if (verdict := rule.evaluate(drift, performance, thresholds))
        ]
        if not fired:
            return cls(action="none", reasons=[])
        action = max((pair[0] for pair in fired), key=order.__getitem__)
        return cls(action=action, reasons=[pair[1] for pair in fired])


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """Everything monitoring concluded about a batch.

    Attributes:
        drift: Input and output drift.
        performance: Performance on labeled rows, if outcomes were given.
        recommendation: Advice derived from the evidence.
    """

    drift: Drift
    performance: Performance | None
    recommendation: Recommendation

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict of the drift, performance and recommendation, with nested
            objects as dicts.
        """
        return dataclasses.asdict(self)


class Advisor(abc.ABC):
    """One piece of evidence that can recommend action."""

    @abc.abstractmethod
    def evaluate(
        self,
        drift: Drift,
        performance: Performance | None,
        thresholds: Thresholds,
    ) -> tuple[str, str] | None:
        """Judges the evidence.

        Args:
            drift: Drift of the batch.
            performance: Performance on labeled rows, if any.
            thresholds: Decision thresholds.

        Returns:
            `(action, reason)` when the rule fires, otherwise None.
        """


class Degradation(Advisor):
    """Retrain when labeled performance degraded beyond tolerance."""

    def evaluate(
        self,
        drift: Drift,  # noqa: ARG002 -- Advisor.evaluate signature
        performance: Performance | None,
        thresholds: Thresholds,  # noqa: ARG002 -- Advisor.evaluate signature
    ) -> tuple[str, str] | None:
        """Fires on degraded performance.

        Args:
            drift: Drift of the batch. Unused.
            performance: Performance on labeled rows, if any.
            thresholds: Decision thresholds. Unused.

        Returns:
            A `retrain` verdict naming the worst-changed metric when the status
            is `degraded`, otherwise None.
        """
        if performance is not None and performance.status == "degraded":
            worst = min(performance.rise.items(), key=lambda kv: kv[1])
            return (
                "retrain",
                (
                    f"{worst[0]} degraded {abs(worst[1]):.0%} vs training on "
                    f"{performance.labeled_rows} labeled rows"
                ),
            )
        return None


class Inputs(Advisor):
    """Retrain on widespread large drift; investigate localized drift."""

    def evaluate(
        self,
        drift: Drift,
        performance: Performance | None,  # noqa: ARG002 -- Advisor.evaluate signature
        thresholds: Thresholds,
    ) -> tuple[str, str] | None:
        """Fires on feature drift.

        Args:
            drift: Drift of the batch.
            performance: Performance on labeled rows, if any. Unused.
            thresholds: Decision thresholds.

        Returns:
            A `retrain` verdict when the share of strongly drifted features
            reaches `breadth`; an `investigate` verdict for the
            worst feature that is not stable; otherwise None.
        """
        if drift.share >= thresholds.breadth:
            names = ", ".join(
                f"'{f.feature}' (PSI {f.psi:.2f})"
                for f in drift.features
                if f.status == HIGH
            )
            return (
                "retrain",
                f"{drift.share:.0%} of features drifted strongly: {names}",
            )
        worst = [f for f in drift.features if f.status != STABLE]
        if worst:
            top = worst[0]
            return (
                "investigate",
                f"feature '{top.feature}' drifted (PSI {top.psi:.2f})",
            )
        return None


class Outputs(Advisor):
    """Investigate shifts in the model's own output distribution."""

    def evaluate(
        self,
        drift: Drift,
        performance: Performance | None,
        thresholds: Thresholds,  # noqa: ARG002 -- Advisor.evaluate signature
    ) -> tuple[str, str] | None:
        """Fires on output drift.

        Args:
            drift: Drift of the batch.
            performance: Performance on labeled rows, if any.
            thresholds: Decision thresholds. Unused.

        Returns:
            For strong output drift, `retrain` when no performance is available
            and `investigate` otherwise; `investigate` for moderate drift;
            otherwise None.
        """
        if drift.output_status == HIGH:
            return (
                "retrain" if performance is None else "investigate",
                (f"model output drifted strongly (PSI {drift.output_psi:.2f})"),
            )
        if drift.output_status == MODERATE:
            return (
                "investigate",
                f"model output drifted (PSI {drift.output_psi:.2f})",
            )
        return None


class Novelty(Advisor):
    """Investigate when many categories were never seen in training."""

    def evaluate(
        self,
        drift: Drift,
        performance: Performance | None,  # noqa: ARG002 -- Advisor.evaluate signature
        thresholds: Thresholds,
    ) -> tuple[str, str] | None:
        """Fires on unseen categories.

        Args:
            drift: Drift of the batch.
            performance: Performance on labeled rows, if any. Unused.
            thresholds: Decision thresholds.

        Returns:
            An `investigate` verdict for the first feature whose unseen-category
            rate reaches `unseen`, otherwise None.
        """
        for feature in drift.features:
            if feature.unseen_rate >= thresholds.unseen:
                return (
                    "investigate",
                    (
                        f"{feature.unseen_rate:.0%} of '{feature.feature}' "
                        "values are categories unseen in training"
                    ),
                )
        return None


DEFAULT_RULES: tuple[Advisor, ...] = (
    Degradation(),
    Inputs(),
    Outputs(),
    Novelty(),
)


class Watcher:
    """Compares production data and outcomes with a bundle's training state.

    Attributes:
        bundle: The serving model.
        reference: Its training-time reference profile.
        thresholds: Decision thresholds.
        behaviour: What the bundle's task changes in the monitored output.
    """

    def __init__(
        self,
        bundle: scmle.artifacts.bundle.Bundle,
        thresholds: Thresholds | None = None,
    ) -> None:
        """Initializes the monitor.

        Args:
            bundle: The serving model (must carry a reference profile).
            thresholds: Decision thresholds.

        Raises:
            ArtifactError: If the bundle has no reference profile.
        """
        if bundle.reference is None:
            raise errors.ArtifactError(
                "this bundle has no monitoring reference profile"
            )
        self.bundle = bundle
        self.reference: reference.Baseline = bundle.reference
        self.thresholds = thresholds or Thresholds()
        self.behaviour = behaviour.Behaviour.of(bundle.schema.task)

    @staticmethod
    def reweigh(propensity: pandas.Series) -> numpy.ndarray:
        """Draws labelled rows in proportion to their Horvitz-Thompson weight.

        Args:
            propensity: Probability that each labelled row's label was observed.

        Returns:
            Positions of as many rows as there are, drawn with replacement with
            probability proportional to ``1 / propensity`` (seeded).

        Raises:
            ValueError: If a propensity is outside ``(0, 1]``.
        """
        chosen = propensity.to_numpy(float)
        if not numpy.all((chosen > 0.0) & (chosen <= 1.0)):
            logger.debug("propensity refused: outside (0, 1]")
            raise errors.InputError("propensity must be above 0 and at most 1")
        weight = 1.0 / chosen
        return numpy.random.default_rng(0).choice(
            len(chosen), size=len(chosen), p=weight / weight.sum()
        )

    def infer(self, frame: pandas.DataFrame) -> pandas.Series:
        """Computes the output the reference describes.

        Args:
            frame: Prepared feature rows.

        Returns:
            The positive-class probability for a binary task, otherwise the
            predictions.
        """
        return pandas.Series(self.behaviour.output(self.bundle, frame))

    def drift(self, data: pandas.DataFrame) -> Drift:
        """Measures feature and output drift of a batch.

        Args:
            data: Served rows.

        Returns:
            The drift report, with features ordered by decreasing adjusted PSI.
        """
        frame = self.bundle.prepare(data)
        features = []
        for name, ref in self.reference.features.items():
            values = frame[name]
            psi = ref.adjust(values)
            features.append(
                Shift(
                    feature=name,
                    psi=psi,
                    status=self.thresholds.status(psi),
                    missing_rate=float(values.isna().mean()),
                    reference_missing_rate=ref.missing,
                    unseen_rate=ref.rate(values),
                    raw_psi=ref.psi(values),
                )
            )
        features.sort(key=lambda f: -f.psi)
        output = self.infer(frame)
        output_psi = self.reference.output.adjust(output)
        return Drift(
            rows=len(frame),
            features=features,
            output_psi=output_psi,
            output_status=self.thresholds.status(output_psi),
            output_raw_psi=self.reference.output.psi(output),
        )

    def performance(
        self,
        data: pandas.DataFrame,
        outcomes: pandas.Series,
        propensity: pandas.Series | None = None,
        maturity: pandas.Series | None = None,
    ) -> Performance:
        """Scores the model on rows whose outcome is already known.

        Args:
            data: Served rows.
            outcomes: Observed outcomes aligned to `data`; missing values mean
                the label has not arrived yet.
            propensity: Optional logged probability that each row's label was
                observed (``1 / propensity`` is the Horvitz-Thompson weight).
                When given, the labelled rows are resampled with probability
                proportional to ``1 / propensity`` before the metrics are
                computed, which approximates the weighted metric; the resample
                is seeded, so the report is reproducible. Without it the metrics
                are computed unweighted on the labelled rows, which is biased if
                labels were selected.
            maturity: Optional boolean per row; only rows marked True count (a
                row whose outcome window has not elapsed is treated like a
                missing label, even if a label has arrived).

        Returns:
            The performance report: `insufficient_labels` with no metrics when
            fewer than `labels` rows count, otherwise the metrics,
            their oriented relative change from the reference, and `degraded` if
            the primary metric fell by more than `tolerance`, else
            `ok`.

        Raises:
            ValueError: If a labelled row has a propensity outside ``(0, 1]``.
        """
        frame = self.bundle.prepare(data)
        known = outcomes.reset_index(drop=True).notna().to_numpy()
        if maturity is not None:
            known = known & maturity.reset_index(drop=True).to_numpy(bool)
        labeled = int(known.sum())
        rows = len(frame)
        coverage = labeled / max(rows, 1)
        expected = dict(self.reference.metrics)
        if labeled < self.thresholds.labels:
            return Performance(
                rows=rows,
                labeled_rows=labeled,
                labeled_fraction=coverage,
                metrics={},
                reference_metrics=expected,
                rise={},
                status="insufficient_labels",
            )
        task = tasks.Task(self.bundle.schema.task)
        target = outcomes.reset_index(drop=True)[known].reset_index(drop=True)
        features = frame.reset_index(drop=True)[known].reset_index(drop=True)
        if propensity is not None:
            drawn = self.reweigh(propensity.reset_index(drop=True)[known])
            target = target.iloc[drawn].reset_index(drop=True)
            features = features.iloc[drawn].reset_index(drop=True)
        scores = metrics.CATALOG.evaluate(
            self.bundle.pipeline, features, target, task
        )
        change, status = self.grade(scores, expected)
        logger.info("performance on %d labelled rows: %s", labeled, status)
        return Performance(
            rows=rows,
            labeled_rows=labeled,
            labeled_fraction=coverage,
            metrics=scores,
            reference_metrics=expected,
            rise=change,
            status=status,
        )

    def grade(
        self, scores: dict[str, float], expected: dict[str, float]
    ) -> tuple[dict[str, float], str]:
        """Relates metrics to their reference and judges the primary one.

        Args:
            scores: Metric values on the labelled rows.
            expected: The same metrics at training time.

        Returns:
            Per metric with a value and a nonzero reference, the change
            relative to the reference (positive when it improved); and
            `degraded` if the primary metric fell by more than
            `tolerance`, else `ok`.
        """
        change = {}
        for name, value in scores.items():
            reference = expected.get(name)
            if reference is None or numpy.isnan(value) or reference == 0:
                continue
            sign = 1 if metrics.CATALOG.metrics[name].maximize else -1
            change[name] = sign * (value - reference) / abs(reference)
        primary = self.bundle.info.metric
        degraded = (
            primary in change and change[primary] < -self.thresholds.tolerance
        )
        return change, "degraded" if degraded else "ok"

    def assess(
        self, data: pandas.DataFrame, outcomes: pandas.Series | None = None
    ) -> Assessment:
        """Produces the full monitoring report for a batch.

        Args:
            data: Served rows.
            outcomes: Optional (possibly partial) observed outcomes.

        Returns:
            The drift, the performance (None without outcomes) and the advice.
        """
        drift = self.drift(data)
        performance = (
            self.performance(data, outcomes) if outcomes is not None else None
        )
        recommendation = Recommendation.advise(
            drift, performance, self.thresholds
        )
        logger.info("monitoring advice: %s", recommendation.action)
        return Assessment(
            drift=drift,
            performance=performance,
            recommendation=recommendation,
        )
