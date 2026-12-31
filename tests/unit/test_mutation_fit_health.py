"""The fit-health verdict at each of its boundaries, and its notes."""

import math
import types

from scmle.evaluation import fit_health

EDGE = fit_health.UNDERFIT_RELATIVE_GAIN * fit_health.TINY


class TestMutationFitHealth:
    """The mutation fit health tests."""

    def test_a_validation_gain_of_exactly_tiny_has_infinite_noise(self) -> None:
        found = fit_health.Health.assess([1.0, 1.0], [fit_health.TINY] * 2, 0.0)
        assert found.noise == math.inf

    def test_a_validation_gain_on_the_underfit_edge_is_underfit(self) -> None:
        found = fit_health.Health.assess([EDGE, EDGE], [EDGE, EDGE], 0.0)
        assert found.verdict == "underfit"

    def test_the_underfit_edge_scales_with_the_baseline_not_against_it(
        self,
    ) -> None:
        found = fit_health.Health.assess([0.0, 0.0], [1.0, 1.0], 0.0)
        assert found.verdict == "healthy"

    def test_keeping_exactly_three_quarters_of_the_gain_is_healthy(
        self,
    ) -> None:
        found = fit_health.Health.assess([4.0, 4.0], [3.0, 3.0], 0.0)
        assert found.retained == 0.75
        assert found.verdict == "healthy"

    def test_the_overfit_note_names_the_share_kept(self) -> None:
        found = fit_health.Health.assess([4.0, 4.0], [2.0, 2.0], 0.0)
        assert found.verdict == "overfit"
        assert found.note == (
            "only 50% of the training gain survives on validation; try stronger "
            "regularisation, fewer features, early stopping or more data"
        )

    def test_the_unstable_note_word_for_word(self) -> None:
        found = fit_health.Health.assess([1.0, 1.0], [0.5, 1.5], 0.0)
        assert found.verdict == "unstable"
        assert found.note == (
            "the fold-to-fold spread is large relative to the gain, so the "
            "ranking against other candidates is unreliable"
        )

    def test_sanity_keeps_the_scale_of_a_larger_is_better_metric(self) -> None:
        baseline = types.SimpleNamespace(
            model="dummy", strategy="default", folds=[0.0]
        )
        trial = types.SimpleNamespace(training=[2.0], folds=[2.0])
        found = fit_health.Health.sanity(trial, [baseline], maximize=True)
        assert found.training == 2.0
        assert found.validation == 2.0
