"""C15 harness: the power simulation and design search (lifecycle.power)."""

import pytest
from scipy import stats

from benchmarks import acceptance
from benchmarks.evidence.lifecycle import power
from benchmarks.evidence.lifecycle import settings

# c15.md, Sample size: the joint null chance at lifecycle_projects and the
# condition-3 pass chance wanted, power over it.
JOINT = 0.850
TARGET = 0.80 / JOINT
# Project counts checked by brute force against `Floor.chance`.
COUNTS = (5, 37, 66, 67, 76, 154)


class TestSizing:
    """The fast sizing equals the exact arithmetic of benchmarks.acceptance."""

    @pytest.fixture
    def simulation(self) -> power.Power:
        """The simulation at the registered settings."""
        return power.Power(settings.Settings.load())

    def test_thresholds_are_the_passing_counts(self, simulation):
        """Each threshold is the smallest count `Floor.passes` admits."""
        floor = acceptance.Floor(simulation.config.signal)
        least = simulation.thresholds()
        for count in COUNTS:
            passing = [
                k
                for k in range(count + 1)
                if floor.passes(k, count, simulation.config.alpha)
            ]
            assert least[count] == min(passing, default=count + 1)

    def test_registered_signal_projects(self, simulation):
        """67 projects are the stable size at signal_truth = 0.70."""
        floor = acceptance.Floor(simulation.config.signal)
        alpha = simulation.config.alpha
        assert simulation.stable(0.70, TARGET) == simulation.config.signals
        assert floor.chance(0.70, 67, alpha) == pytest.approx(0.953, abs=5e-4)
        assert floor.chance(0.70, 66, alpha) < TARGET

    def test_stable_against_brute_force(self, simulation):
        """The vectorised chance equals `Floor.chance` count by count."""
        floor = acceptance.Floor(simulation.config.signal)
        alpha = simulation.config.alpha
        least = simulation.thresholds()
        for count in COUNTS:
            exact = floor.chance(0.632, count, alpha)
            fast = float(stats.binom.sf(least[count] - 1, count, 0.632))
            assert fast == pytest.approx(exact, abs=1e-12)

    def test_no_size_powers_a_rate_at_the_floor(self, simulation):
        """A rate at or under true_promotion_min is never powered."""
        assert simulation.stable(simulation.config.signal, TARGET) is None

    def test_joint_null_chance(self, simulation):
        """The joint null chance is the registered 0.850."""
        assert simulation.joint() == pytest.approx(JOINT, abs=5e-4)

    def test_cost_bound(self, simulation):
        """568 CPU-hours at run_budget, 2840 at wall_limit (Amendment 3)."""
        config = simulation.config
        assert simulation.cost(config.signals, config.budget) == 568
        assert simulation.cost(config.signals, config.wall) == 2840


class TestSearch:
    """The search runs every design at every size and reports each."""

    def test_one_line_per_size_and_design(self):
        """A one-replicate search prints every size and design once."""
        simulation = power.Power(settings.Settings.load())
        lines = simulation.search(0.5, TARGET, depth=1, workers=1)
        assert len(lines) == len(power.LADDER) * len(power.SEARCH)
        assert lines[0].startswith("0.5 | 300 | ")
