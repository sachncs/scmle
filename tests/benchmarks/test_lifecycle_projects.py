"""C15 harness: the null and signal generators (benchmarks.evidence.lifecycle)."""

import dataclasses

import numpy
import pytest
from scipy import stats

from benchmarks.evidence import nulls
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings
from scmle.contracts import errors

# Null draws whose association test is counted. Under independence the
# count of p < LEVEL is Binomial(DRAWS, LEVEL); MOST is its 0.999 quantile
# (stats.binom.ppf(0.999, 100, 0.05) = 13), so a correct generator fails
# with chance at most 0.001.
DRAWS = 100
LEVEL = 0.05
MOST = int(stats.binom.ppf(0.999, DRAWS, LEVEL))
# A planted standardised effect of 0.5 (`secondary_effect`) at 300 rows
# gives a rank correlation near 0.2 (binary, d = 0.5), and 1.0
# (`positive_effect`) one near 0.4; either p-value is far under LEVEL.
PLANTED = 0.001


class TestNulls:
    """Null projects have a target independent of the features."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    def test_simulated_target_ignores_the_world(self, config):
        """The same seed gives the same target in every world."""
        catalog = projects.Catalog(config, settings.STREAM)
        project = catalog.simulated(0)
        targets = [
            dataclasses.replace(project, source=world).draw()[nulls.TARGET]
            for world in nulls.WORLDS
        ]
        for other in targets[1:]:
            assert other.tolist() == targets[0].tolist()

    def test_real_target_is_a_seeded_permutation(self, config):
        """A real table's target is the original permuted by its seed only."""
        catalog = projects.Catalog(config, settings.STREAM)
        project = catalog.real(1)
        original = nulls.Permuted.original(int(project.source))
        name = project.target()
        order = numpy.random.default_rng(project.seed).permutation(
            len(original)
        )
        drawn = project.draw()
        assert drawn[name].tolist() == original[name].to_numpy()[order].tolist()
        assert drawn.drop(columns=[name]).equals(original.drop(columns=[name]))

    def test_simulated_nulls_show_no_association(self, config):
        """Across draws, x0 is associated with the target at the null rate."""
        catalog = projects.Catalog(config, settings.STREAM)
        cells = catalog.cells()
        small = [i for i, c in enumerate(cells) if c[2] == nulls.ROWS[0]]
        found = 0
        for draw in range(DRAWS):
            index = small[draw % len(small)] + len(cells) * (draw // len(small))
            project = catalog.simulated(index)
            frame = project.draw()
            target = frame[nulls.TARGET]
            values = frame["x0"].to_numpy(float)
            codes = (
                target.to_numpy(float)
                if project.kind == "regression"
                else target.astype("category").cat.codes.to_numpy(float)
            )
            keep = numpy.isfinite(values)
            found += stats.spearmanr(values[keep], codes[keep]).pvalue < LEVEL
        assert found <= MOST

    @pytest.mark.parametrize(
        "population", [projects.SIGNAL, projects.SECONDARY]
    )
    def test_signal_carries_the_planted_effect(self, config, population):
        """A signal or secondary project's x0 is associated with its target."""
        catalog = projects.Catalog(config, settings.STREAM)
        project = catalog.planted(0, population)
        frame = project.draw()
        codes = frame[nulls.TARGET].astype("category").cat.codes.to_numpy(float)
        values = frame["x0"].to_numpy(float)
        keep = numpy.isfinite(values)
        assert not project.null
        assert stats.spearmanr(values[keep], codes[keep]).pvalue < PLANTED


class TestCatalog:
    """The catalog follows c15.md's counts, strata and custody."""

    @pytest.fixture
    def config(self) -> settings.Settings:
        """The registered settings."""
        return settings.Settings.load()

    def test_registered_real_count(self, config):
        """225 of the 434 null projects are real, whole rounds of 15."""
        assert config.real(config.projects) == 225
        assert len(settings.TABLES) == 15

    def test_drift_alternates_within_a_cell(self, config):
        """Alternate projects of a cell carry drift."""
        catalog = projects.Catalog(config, settings.STREAM)
        cells = len(catalog.cells())
        flags = [catalog.simulated(k * cells).drifted for k in range(4)]
        assert flags == [False, True, False, True]

    def test_drifted_batch_is_shifted(self, config):
        """A drifted batch moves its column by about one standard deviation."""
        catalog = projects.Catalog(config, settings.STREAM)
        project = catalog.simulated(len(catalog.cells()))
        assert project.drifted
        batch = project.sample(0)
        column = project.moved()
        table = project.draw()[column].to_numpy(float)
        shift = numpy.nanmean(batch[column]) - numpy.nanmean(table)
        assert len(batch) == config.batch
        assert shift > config.shift / 2

    def test_the_planted_populations_carry_their_effects(self, config):
        """Deciding signals carry positive_effect, secondaries the smaller.

        The secondary projects come after the deciding ones, with seeds of
        their own, and neither counts as null.
        """
        catalog = projects.Catalog(config, settings.STREAM)
        chosen = catalog.build(1, 2, 2)
        planted = [p for p in chosen if not p.null]
        assert [p.population for p in planted] == [
            projects.SIGNAL,
            projects.SIGNAL,
            projects.SECONDARY,
            projects.SECONDARY,
        ]
        effects = {p.population: p.effect for p in planted}
        assert effects == {
            projects.SIGNAL: config.effect,
            projects.SECONDARY: config.secondary,
        }
        assert config.secondary < config.effect
        assert planted[0].seed != planted[2].seed

    def test_acceptance_tables_are_refused(self):
        """A table whose custody split is not validation is never read."""
        splits = projects.Custody.splits()
        sealed = next(int(k) for k, v in splits.items() if v == "acceptance")
        with pytest.raises(errors.InputError, match="custody split"):
            projects.Custody().require(sealed)

    def test_short_draw_is_excluded_and_listed(self, config):
        """A draw under rows_min is excluded with its reason."""
        strict = dataclasses.replace(config, rows=nulls.ROWS[0] + 1)
        catalog = projects.Catalog(strict, settings.STREAM)
        project = projects.Project(
            "short",
            projects.SIMULATED,
            "gaussian",
            "binary",
            1,
            rows=nulls.ROWS[0],
        )
        assert not catalog.usable(project)
        assert catalog.exclusions[0]["project"] == "short"
        assert "labelled rows" in catalog.exclusions[0]["reason"]
