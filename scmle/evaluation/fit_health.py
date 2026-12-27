"""Is a candidate under-trained, over-trained, or unstable?

The verdict compares what the model gained over the trivial baseline on the
training folds with what it kept on the validation folds. Everything is
measured relative to the baseline so the same thresholds work for AUC, log
loss and RMSE alike. Scores must already be oriented so larger is better.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import ClassVar
from typing import Self

import numpy

from scmle.contracts import records

logger = logging.getLogger(__name__)

OVERFIT_LOSS_SHARE = 0.25
UNDERFIT_RELATIVE_GAIN = 0.05
UNSTABLE_NOISE_SHARE = 0.5
TINY = 1e-12
BASELINE_MODEL = "dummy"
DEFAULT_STRATEGY = "default"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Health:
    """The assessment of one candidate.

    Attributes:
        verdict: `healthy`, `overfit`, `underfit` or `unstable`.
        training: Mean training-fold gain over the baseline.
        validation: Mean validation-fold gain over the baseline.
        retained: Share of the training gain kept on validation (1 means
            none was lost).
        noise: Validation fold-to-fold spread relative to the gain.
        note: What the verdict means and what could be done.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={"gains": {"training": "training", "validation": "validation"}}
    )

    verdict: str
    training: float
    validation: float
    retained: float
    noise: float
    note: str

    def encode(self) -> dict[str, Any]:
        """Returns the assessment as a plain dictionary.

        Returns:
            A mapping of every field of the assessment. `noise` is
            infinity when the validation gain is about zero.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def assess(
        cls,
        training: Sequence[float],
        validation: Sequence[float],
        baseline: float,
    ) -> Self:
        """Judges a candidate from its per-fold scores.

        Args:
            training: Fold scores on the rows each model was fitted on,
                oriented so larger is better.
            validation: Fold scores on the held-out rows, same
                orientation.
            baseline: Score of the trivial constant model on the same
                folds, same orientation.

        Returns:
            The verdict with the numbers behind it.
        """
        gain = float(numpy.mean(training)) - baseline
        held = float(numpy.mean(validation)) - baseline
        spread = (
            float(numpy.std(validation, ddof=1))
            if (len(validation) > 1)
            else 0.0
        )
        retained = held / gain if gain > TINY else 1.0
        noise = spread / abs(held) if abs(held) > TINY else math.inf
        scale = max(abs(baseline), TINY)
        if held <= UNDERFIT_RELATIVE_GAIN * scale and gain <= (
            UNDERFIT_RELATIVE_GAIN * scale * 2
        ):
            verdict, note = (
                "underfit",
                (
                    "neither training nor validation clearly beats the "
                    "baseline; try more capacity, more training or better "
                    "features"
                ),
            )
        elif gain > TINY and retained < 1.0 - OVERFIT_LOSS_SHARE:
            verdict, note = (
                "overfit",
                (
                    f"only {max(retained, 0.0):.0%} of the training gain "
                    "survives on validation; try stronger regularisation, "
                    "fewer features, early stopping or more data"
                ),
            )
        elif noise > UNSTABLE_NOISE_SHARE:
            verdict, note = (
                "unstable",
                (
                    "the fold-to-fold spread is large relative to the gain, "
                    "so the ranking against other candidates is unreliable"
                ),
            )
        else:
            verdict, note = (
                "healthy",
                "training gain carries over to validation",
            )
        logger.debug("fit health verdict %s", verdict)
        return cls(
            verdict=verdict,
            training=gain,
            validation=held,
            retained=retained,
            noise=noise,
            note=note,
        )

    @classmethod
    def sanity(
        cls, trial: Any, trials: Sequence[Any], maximize: bool
    ) -> Self | None:
        """Judges a trial against the constant baseline trained in the same run.

        Args:
            trial: A successful trial with training and validation fold scores.
            trials: All trials of the run (the baseline is found among them).
            maximize: The metric's orientation.

        Returns:
            The assessment, comparing the trial's mean fold scores with the mean
            validation fold score of the first `dummy` trial with strategy
            `default` that has fold scores. None when the trial has no training
            or validation fold scores or the run has no such baseline trial.
        """
        baseline = next(
            (
                t
                for t in trials
                if t.model == BASELINE_MODEL
                and t.strategy == DEFAULT_STRATEGY
                and t.folds
            ),
            None,
        )
        if baseline is None or not trial.training or not trial.folds:
            return None
        sign = 1.0 if maximize else -1.0
        return cls.assess(
            [sign * s for s in trial.training],
            [sign * s for s in trial.folds],
            sign * float(numpy.mean(baseline.folds)),
        )
