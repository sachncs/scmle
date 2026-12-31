"""The anytime-valid engine: martingale facts, Ville, bounds, adapters."""

import itertools
import math

import numpy
import pytest

from scmle.assurance.ledger import online_fdr
from scmle.contracts import errors
from scmle.decision import anytime
from scmle.decision import design


class TestDecisionAnytime:
    """The decision anytime tests."""

    def test_the_wealth_of_a_fair_bet_matches_a_hand_computed_value(self):
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        values = [1.0, 0.0, 1.0, 1.0]
        got = stream.accumulate(values)
        grid = anytime.Mixture(null=0.5).bets()
        expected = []
        for t in range(1, 5):
            wealth = [
                math.prod(1 + lam * (v - 0.5) for v in values[:t])
                for lam in grid
            ]
            expected.append(math.log(sum(wealth) / len(grid)))
        assert got == pytest.approx(expected, abs=1e-12)

    def test_the_mixture_has_mean_exactly_one_under_the_null(self):
        stream = anytime.Upper(low=0.0, high=1.0, null=0.3)
        length = 10
        sequences = numpy.array(
            list(itertools.product([0.0, 1.0], repeat=length)), dtype=float
        )
        ones = sequences.sum(axis=1)
        probability = 0.3**ones * 0.7 ** (length - ones)
        final = numpy.exp(stream.accumulate(sequences)[:, -1])
        assert float(probability @ final) == pytest.approx(1.0, abs=1e-9)

    def test_peeking_at_every_unit_stays_inside_the_level(self):
        rng = numpy.random.default_rng(1)
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        data = (rng.random((3000, 400)) < 0.5).astype(float)
        paths = stream.accumulate(data)
        ever = (paths.max(axis=1) >= math.log(20)).mean()
        assert ever <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 3000)

    def test_a_true_effect_is_found(self):
        rng = numpy.random.default_rng(2)
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        data = (rng.random(600) < 0.7).astype(float)
        assert stream.accumulate(data)[-1] > math.log(1000)

    def test_direction_less_reflects_the_stream(self):
        rng = numpy.random.default_rng(3)
        data = (rng.random(600) < 0.3).astype(float)
        less = anytime.Lower(low=0.0, high=1.0, null=0.5)
        greater = anytime.Upper(low=0.0, high=1.0, null=0.5)
        assert less.accumulate(data)[-1] > math.log(100)
        assert greater.accumulate(data)[-1] < 0.0

    def test_batches_and_single_updates_agree_and_track_the_running_maximum(
        self,
    ):
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        rng = numpy.random.default_rng(4)
        data = (rng.random(200) < 0.6).astype(float)
        whole = anytime.Martingale(stream=stream)
        whole.update(data)
        pieces = anytime.Martingale(stream=stream)
        for chunk in numpy.array_split(data, 7):
            pieces.update(chunk)
        assert pieces.growth == pytest.approx(whole.growth, abs=1e-9)
        assert pieces.count == 200
        path = stream.accumulate(data)
        assert whole.peak == pytest.approx(max(0.0, path.max()))
        assert whole.crossed(0.5) == (whole.growth >= math.log(2))
        assert whole.surpassed(0.5)
        assert len(whole.path) == 200

    def test_the_e_value_enters_the_ledger_as_evidence(self):
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        process = anytime.Martingale(stream=stream)
        process.update([1.0] * 30)
        evidence = process.evidence()
        assert isinstance(evidence, online_fdr.Evidence)
        assert evidence.e == pytest.approx(math.exp(process.growth))

    def test_pseudo_outcomes_have_the_mean_difference_and_the_stated_bounds(
        self,
    ):
        arm = numpy.array([1.0, 0.0, 1.0, 0.0])
        y = numpy.array([1.0, 1.0, 0.0, 0.0])
        z = design.Allocation(probability=0.25).transform(arm, y)
        assert z.tolist() == [4.0, -1 / 0.75, 0.0, 0.0]
        assert z.max() <= 1 / 0.25 and z.min() >= -1 / 0.75

    def test_the_confidence_bound_covers_and_tightens_with_data(self):
        rng = numpy.random.default_rng(5)
        stream = anytime.Upper(low=0.0, high=1.0, null=0.5)
        small = (rng.random(100) < 0.7).astype(float)
        large = (rng.random(4000) < 0.7).astype(float)
        low_small = stream.bound(small, 0.05)
        low_large = stream.bound(large, 0.05)
        assert low_small < low_large < 0.7
        upper = anytime.Lower(low=0.0, high=1.0, null=0.5).bound(large, 0.05)
        assert upper > 0.7
        assert stream.bound([], 0.05) == 0.0

    @pytest.mark.parametrize(
        "call",
        [
            lambda: anytime.Upper(low=1.0, high=0.0, null=0.5),
            lambda: anytime.Upper(low=0.0, high=1.0, null=1.0),
            lambda: anytime.Upper(low=0.0, high=1.0, null=0.5).rescale([2.0]),
            lambda: anytime.Upper(low=0.0, high=1.0, null=0.5).rescale([[1.0]]),
            lambda: anytime.Upper(low=0.0, high=1.0, null=0.5).rescale(
                [math.nan]
            ),
            lambda: design.Allocation(probability=0.5).transform([1.0], [2.0]),
            lambda: design.Allocation(probability=0.5).transform([2.0], [1.0]),
            lambda: design.Allocation(probability=1.0).transform([1.0], [1.0]),
            lambda: anytime.Upper.clamped(-1.0),
            lambda: anytime.Martingale(
                stream=anytime.Upper(low=0.0, high=1.0, null=0.5)
            ).crossed(1.0),
        ],
    )
    def test_bad_inputs_are_refused(self, call):
        with pytest.raises(ValueError):
            call()

    # --- centred pseudo-outcomes -------------------------------------------------

    def test_the_running_centre_uses_only_earlier_outcomes(self):
        y = numpy.array([1.0, 0.0, 1.0, 1.0])
        centres = design.Allocation.centers(y, prior=0.5, strength=2.0)
        # (0.5 * 2 + sum so far) / (2 + units so far)
        assert centres.tolist() == pytest.approx([0.5, 2 / 3, 0.5, 0.6])
        later = design.Allocation.centers(y[2:], carry=(1.0, 2))
        assert later.tolist() == pytest.approx(centres[2:].tolist())
        changed = y.copy()
        changed[3] = 0.0
        assert design.Allocation.centers(changed)[:3].tolist() == pytest.approx(
            centres[:3].tolist()
        )

    def test_a_centred_pseudo_outcome_keeps_the_mean_difference_exactly(self):
        q, length = 0.4, 6
        cells = numpy.array(
            list(itertools.product([0.0, 1.0], repeat=2 * length)), dtype=float
        )
        arm, y = cells[:, :length], cells[:, length:]
        p_arm, p_y = (0.4, 0.3)
        weight = (q ** arm.sum(1) * (1 - q) ** (length - arm.sum(1))) * (
            p_y ** y.sum(1) * (1 - p_y) ** (length - y.sum(1))
        )
        z = design.Allocation(probability=q).transform(
            arm, y, design.Allocation.centers(y)
        )
        # arm and outcome independent: the difference in means is zero
        assert float((weight * z[:, -1]).sum()) == pytest.approx(0.0, abs=1e-12)
        assert p_arm == q
        assert z.min() >= -max(1 / q, 1 / (1 - q)) - 1e-12
        assert z.max() <= max(1 / q, 1 / (1 - q)) + 1e-12

    def test_the_centred_e_process_has_mean_one_at_the_boundary_null(self):
        q, length, p0 = 0.5, 5, 0.3
        effect = 0.1
        cells = numpy.array(
            list(itertools.product([0.0, 1.0], repeat=2 * length)), dtype=float
        )
        arm, y = cells[:, :length], cells[:, length:]
        p_y = p0 + effect * arm
        like = numpy.prod(numpy.where(y == 1, p_y, 1 - p_y), axis=1) * (
            q ** arm.sum(1) * (1 - q) ** (length - arm.sum(1))
        )
        paths = design.Allocation(probability=q).recentre(arm, y, effect)
        assert float(like @ numpy.exp(paths[:, -1])) == pytest.approx(
            1.0, abs=1e-9
        )

    def test_centring_shortens_the_time_to_find_an_effect_on_a_high_mean_metric(
        self,
    ):
        rng = numpy.random.default_rng(10)
        runs, n = 200, 6000
        arm = (rng.random((runs, n)) < 0.5).astype(float)
        y = numpy.where(
            arm == 1,
            rng.beta(2.4, 7.6, arm.shape),
            rng.beta(2.0, 8.0, arm.shape),
        )
        target = math.log(50)
        plain = anytime.Upper.contrasts(0.5, 0.02).accumulate(
            design.Allocation(probability=0.5).transform(arm, y)
        )
        centred = design.Allocation(probability=0.5).recentre(arm, y, 0.02)
        assert (centred.max(axis=1) >= target).mean() > (
            (plain.max(axis=1) >= target).mean() + 0.3
        )

    def test_the_difference_stream_refuses_an_assignment_probability_outside_0_1(
        self,
    ):
        for q in (0.0, 1.0, -0.2, float("nan")):
            with pytest.raises(ValueError, match="assignment_prob"):
                anytime.Upper.contrasts(q, 0.0)

    def test_a_direction_is_found_by_name_or_by_itself(self):
        assert anytime.Direction.of("greater") is anytime.GREATER
        assert anytime.Direction.of(anytime.LESS) is anytime.LESS
        assert (anytime.GREATER.sign, anytime.LESS.sign) == (1.0, -1.0)
        assert anytime.Upper.direction is anytime.GREATER
        assert anytime.Lower.direction is anytime.LESS
        with pytest.raises(errors.InputError, match="direction must be one of"):
            anytime.Direction.of("sideways")
