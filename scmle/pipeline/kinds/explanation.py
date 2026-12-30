"""Explanation stability of a modality package, with independent references.

The lifecycle explained its linear baseline by its coefficients. A package
on the kinds path holds whatever model the shared search chose, so its local
explanation is model-agnostic: each feature's attribution is the central
finite-difference slope of the predicted class's probability times the
feature's deviation from the explained samples' mean (a first-order Taylor
term around that mean). Stability repeats the attribution on copies of the
sample nudged by a tiny step and measures how far the top features move
(`quality.Ranking.overlap`); the score is the minimum over the explained
samples, so one unstable sample fails the suite.

Stability only means something for a sample whose attributions are not all
zero: an all-zero report is a tie ranked by feature name, and its overlap
across nudged copies is trivially 1. Piecewise-constant models (trees,
boosting) give exactly zero slopes for most samples at a step this small,
so informativeness is decided per sample and per report: any sample with an
all-zero report is counted as `uninformative` and the suite does not pass.

A preparer that holds independently authored references
(`package.Origin.corroborate`) gives each sample's expected top features;
`Explainer.explain(independent=True)` then fails
unless every explained sample has one and every comparison passes
(`quality.Suite.referee`), as the lifecycle's independent ground-truth
option did.
Everything is measured in the preparer's feature space: it is not raw-input
saliency and not causal.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any
from typing import TYPE_CHECKING

import numpy
import pandas

from scmle.contracts import errors
from scmle.contracts import records
from scmle.explainability import quality

if TYPE_CHECKING:
    from collections.abc import Sequence

    from scmle.pipeline.kinds import package

logger = logging.getLogger(__name__)

LIMIT = 128
"""Most samples explained, as the lifecycle bounded its suite.

Each sample costs `2 * features * (REPEATS + 1)` model calls, batched; 128
samples keep a 64-feature package under 150,000 scored rows.
"""

REPEATS = 8
"""Nudged copies explained per sample.

With the mean pairwise top-k overlap over `REPEATS + 1` reports, one copy
whose ranking differs moves the score by at most 2/(REPEATS + 1) of a pair
share (about 0.22 for 8), so 8 copies resolve the 0.9 threshold below.
"""

STEP = 1e-3
"""Relative finite-difference step, times each feature's spread.

The central difference has truncation error O(STEP^2) of the probability's
curvature and rounding error about 1e-16 / STEP in float64; 1e-3 balances
the two near 1e-8 while staying inside one tree split for most features.
"""

NUDGE = 1e-6
"""Relative size of the stability nudge, times each feature's spread.

It is the lifecycle's perturbation step: small enough that a stable
explanation should not change its top features.
"""

THRESHOLD = 0.9
"""Least acceptable stability, as the lifecycle declared.

A 0.9 mean pairwise Jaccard overlap of the top features allows about one
swap at the tenth rank across the repeats, and no more.
"""

TOP = 10
"""Features ranked in each local explanation (fewer if there are fewer)."""

LIMITATIONS = (
    "Associational explanation of the preparer's feature space only.",
    "Finite-difference slopes approximate a non-smooth model locally.",
    "No raw-modality saliency or causal interpretation is provided.",
)
"""What the explanation does not establish."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explainer:
    """Local explanations of a verified package and their stability.

    Attributes:
        model: The verified package; its preparer gives any independent
            references (`package.Origin.corroborate`).
        seed: Seed of the stability nudges.
    """

    model: package.Model
    seed: int = 0

    def slopes(
        self, rows: numpy.ndarray, scale: numpy.ndarray
    ) -> numpy.ndarray:
        """Central-difference slopes of each row's predicted class probability.

        Args:
            rows: Feature rows, one per sample.
            scale: Each feature's spread; the step is `STEP` times it.

        Returns:
            One row of slopes per input row, one per feature.
        """
        count, width = rows.shape
        step = STEP * scale
        probabilities = numpy.asarray(
            self.model.model.predict_proba(self.frame(rows))
        )
        chosen = numpy.argmax(probabilities, axis=1)
        shifted = numpy.repeat(rows, 2 * width, axis=0).reshape(
            count, 2, width, -1
        )
        for feature in range(width):
            shifted[:, 0, feature, feature] += step[feature]
            shifted[:, 1, feature, feature] -= step[feature]
        scored = numpy.asarray(
            self.model.model.predict_proba(
                self.frame(shifted.reshape(-1, width))
            )
        ).reshape(count, 2, width, -1)
        picked = numpy.take_along_axis(
            scored, chosen[:, None, None, None], axis=3
        )[..., 0]
        return numpy.asarray(
            (picked[:, 0, :] - picked[:, 1, :]) / (2.0 * step),
            dtype=numpy.float64,
        )

    def frame(self, rows: numpy.ndarray) -> pandas.DataFrame:
        """Feature rows as the package's bundle reads them.

        Args:
            rows: Feature rows.

        Returns:
            A frame whose columns are the package's feature names.
        """
        return pandas.DataFrame(rows, columns=list(self.model.names))

    def repeat(
        self, rows: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Each row with `REPEATS` nudged copies, and the slopes at each.

        Args:
            rows: Feature rows, one per sample.

        Returns:
            The rows and copies, shaped (samples, REPEATS + 1, features), the
            original first, and the slopes in the same shape.
        """
        scale = numpy.maximum(numpy.std(rows, axis=0), 1.0)
        generator = numpy.random.default_rng(self.seed)
        nudged = rows[:, None, :] + generator.standard_normal(
            (rows.shape[0], REPEATS, rows.shape[1])
        ) * (NUDGE * scale)
        stacked = numpy.concatenate([rows[:, None, :], nudged], axis=1)
        gradients = self.slopes(stacked.reshape(-1, rows.shape[1]), scale)
        return stacked, gradients.reshape(stacked.shape)

    def explain(
        self, samples: Sequence[Any], independent: bool = False
    ) -> records.Layout:
        """Explains samples locally and measures how stable that is.

        Args:
            samples: Held-out samples to explain; the first `LIMIT` are.
            independent: Whether every explained sample must have a passing
                independent reference from the preparer.

        Returns:
            The modality, the first sample's local terms, the stability
            score (minimum over samples) and its threshold, the independent
            reference suite and the limitations, as JSON-native values. A
            package whose attributions are all zero (a constant model) is
            not `informative`: its rankings are ties broken by name, so its
            stability does not pass however high it scores. `uninformative`
            counts the samples with an all-zero report; one is enough to
            fail.

        Raises:
            InputError: If there is no sample, or `independent` is set and
                the reference suite is unavailable or fails, or some
                explained sample is uninformative (an all-zero report
                matches any reference by name order alone).
        """
        chosen = tuple(samples)[:LIMIT]
        if not chosen:
            raise errors.InputError("explanation needs at least one sample")
        rows = self.model.tabulate(chosen).to_numpy(dtype=numpy.float64)
        centre = numpy.mean(rows, axis=0)
        top = min(TOP, len(self.model.names))
        identities = [f"sample-{index}" for index in range(len(chosen))]
        stacked, gradients = self.repeat(rows)
        stabilities = []
        firsts = []
        for index, identity in enumerate(identities):
            reports = [
                quality.Ranking.decompose(
                    identity,
                    self.model.names,
                    (stacked[index, copy] - centre).tolist(),
                    gradients[index, copy].tolist(),
                    top=top,
                )
                for copy in range(REPEATS + 1)
            ]
            firsts.append(reports[0])
            stabilities.append(quality.Ranking.overlap(reports, top=top))
        stability = float(min(stabilities))
        uninformative = int(
            numpy.count_nonzero(~self.screen(stacked, gradients, centre))
        )
        informative = uninformative == 0
        suite = self.corroborate(chosen, firsts, identities)
        if independent:
            self.require(suite, uninformative, len(chosen))
        logger.info("explained %d samples: %.3f", len(chosen), stability)
        return {
            "method": "finite_difference_local_attribution",
            "modality": self.model.modality,
            "local": {"sample_id": identities[0], "terms": firsts[0]["terms"]},
            "stability": {
                "score": stability,
                "threshold": THRESHOLD,
                "informative": informative,
                "uninformative": uninformative,
                "passed": informative and stability >= THRESHOLD,
                "samples": len(chosen),
                "repeats": REPEATS,
                "relative_step": NUDGE,
                "feature_space_only": True,
            },
            "independent_ground_truth": suite,
            "limitations": list(LIMITATIONS),
        }

    @staticmethod
    def require(
        suite: records.Layout, uninformative: int, samples: int
    ) -> None:
        """Checks the independent ground-truth option.

        Args:
            suite: The reference suite from `corroborate`.
            uninformative: Explained samples with an all-zero report.
            samples: Explained samples.

        Raises:
            InputError: If the suite is unavailable or failed, or any sample
                is uninformative.
        """
        if suite["status"] != "available" or not suite["passed"]:
            raise errors.InputError(
                "independent explanation ground-truth suite is required and "
                "did not pass",
                {"suite": suite},
            )
        if uninformative:
            raise errors.InputError(
                "independent explanation ground-truth needs informative "
                "attributions for every explained sample",
                {"uninformative": uninformative, "samples": samples},
            )

    @staticmethod
    def screen(
        stacked: numpy.ndarray, gradients: numpy.ndarray, centre: numpy.ndarray
    ) -> numpy.ndarray:
        """Which samples have a non-zero attribution in every report.

        Args:
            stacked: Rows and nudged copies, (samples, REPEATS + 1,
                features).
            gradients: Slopes in the same shape.
            centre: The explained samples' mean row.

        Returns:
            One boolean per sample: true when each of its `REPEATS + 1`
            reports has at least one non-zero term, so its ranking is not a
            name tie.
        """
        terms = gradients * (stacked - centre)
        return numpy.asarray(numpy.all(numpy.any(terms != 0.0, axis=2), axis=1))

    def corroborate(
        self,
        samples: Sequence[Any],
        reports: Sequence[records.Layout],
        identities: Sequence[str],
    ) -> records.Layout:
        """Compares the explanations with the preparer's independent references.

        Args:
            samples: The explained samples.
            reports: The local report of each sample.
            identities: The identity of each sample in its report.

        Returns:
            The reference suite (`quality.Suite.referee`): unavailable when
            the preparer holds no reference, failed when some samples lack
            one.
        """
        references = []
        for sample, report, identity in zip(
            samples, reports, identities, strict=True
        ):
            truth = self.model.adapter.corroborate(sample, self.model.names)
            if truth is not None:
                references.append((truth, report, identity))
        return {
            **quality.Suite.referee(len(samples), references).encode(),
            "feature_space_only": True,
        }


__all__ = [
    "LIMIT",
    "LIMITATIONS",
    "NUDGE",
    "REPEATS",
    "STEP",
    "THRESHOLD",
    "TOP",
    "Explainer",
]
