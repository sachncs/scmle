"""Construction of explicit release policies from project requirements."""

from collections.abc import Mapping
import dataclasses
import logging

from scmle.contracts import evaluation
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

EVIDENCE = "diagnostics/metric_uncertainty.json"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Policy:
    """The project requirements a release policy is derived from.

    Attributes:
        task: The task type.
        metric: Name of the primary metric.
        greater: Whether larger values of the primary metric are better.
        criteria: Required score per metric name.
    """

    task: tasks.Task
    metric: str
    greater: bool
    criteria: Mapping[str, float]

    @staticmethod
    def release(hurdles: list[evaluation.Hurdle]) -> evaluation.Gates:
        """The release gates: the metric hurdles and the uncertainty evidence.

        Args:
            hurdles: One hurdle per success criterion.

        Returns:
            The hurdles plus a blocking gate on the metric-uncertainty
            diagnostic, with the evidence every release needs.
        """
        return evaluation.Gates(
            metrics=tuple(hurdles),
            diagnostics=(
                evaluation.Requirement(
                    name="metric_uncertainty",
                    action=evaluation.Remedy.BLOCK,
                    evidence=(EVIDENCE,),
                ),
            ),
            evidence=(
                "dataset_manifest.json",
                "model/model_manifest.json",
                EVIDENCE,
            ),
        )

    def derive(self) -> evaluation.Criteria | None:
        """Builds a release policy when the project declares score thresholds.

        The project-level success criteria are the only source of numeric
        release gates. A project without them has no honest threshold to
        evaluate and therefore returns ``None`` instead of inventing one from
        the observed score. The metric-uncertainty diagnostic is a blocking
        evidence gate for every task because a point estimate without an
        uncertainty report is not sufficient release evidence.

        Returns:
            A release policy with one metric gate per success criterion and
            a blocking gate on the metric-uncertainty diagnostic, or None
            when there are no success criteria.

        Raises:
            UnsupportedError: If a success criterion names a metric with no
                declared release direction.
        """
        if not self.criteria:
            logger.info("no success criteria, so no release policy")
            return None
        orientation = (
            evaluation.Orientation.MAXIMIZE
            if self.greater
            else evaluation.Orientation.MINIMIZE
        )
        declarations: dict[str, evaluation.Declaration] = {
            self.metric: evaluation.Declaration(
                name=self.metric,
                direction=orientation,
            )
        }
        hurdles: list[evaluation.Hurdle] = []
        for name, threshold in self.criteria.items():
            direction = evaluation.METRIC_DIRECTIONS.get(name)
            if direction is None:
                logger.debug(
                    "success criterion on a metric with no release direction"
                )
                raise evaluation.UnsupportedError(
                    f"metric '{name}' has no declared release direction"
                )
            declarations[name] = evaluation.Declaration(
                name=name,
                direction=direction,
            )
            hurdles.append(
                evaluation.Hurdle(
                    metric=name,
                    direction=direction,
                    threshold=float(threshold),
                )
            )
        logger.info("release policy with %d metric gates", len(hurdles))
        return evaluation.Criteria(
            task=self.task,
            metric=self.metric,
            metrics=tuple(declarations.values()),
            uncertainty=evaluation.Uncertainty(method=evaluation.Method.NONE),
            calibration=evaluation.Calibration(
                method=evaluation.Procedure.NONE
            ),
            fairness=evaluation.Fairness(method=evaluation.Technique.NONE),
            small=evaluation.Subgroups(warning=30),
            explanations=evaluation.Explanations(
                availability=evaluation.Explicability.NONE
            ),
            release=self.release(hurdles),
        )
