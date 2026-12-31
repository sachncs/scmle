"""The declared grid: enumeration, subsets, caching and the time budget."""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.robustness import multiverse
from scmle.contracts import qualification
from tests.unit.test_charter_contracts import CharterContracts


class TestRobustnessMultiverse:
    """The robustness multiverse tests."""

    @staticmethod
    def choices():
        return (
            contracts.Choice(
                name="imputation",
                options=("median", "mean", "zero"),
                default="median",
            ),
            contracts.Choice(
                name="outlier_rule",
                options=("none", "winsorize"),
                default="none",
            ),
        )

    def test_the_full_grid_is_the_product_with_the_default_first(self):
        grid = multiverse.Grid.universe(self.choices(), seed=0, limit=100)
        assert grid.total == 6 and len(grid.specs) == 6 and not grid.subset
        assert grid.default.encode() == {
            "imputation": "median",
            "outlier_rule": "none",
        }
        assert len({s.sha256 for s in grid.specs}) == 6

    def test_a_large_grid_becomes_a_seeded_subset_of_fixed_size(self):
        first = multiverse.Grid.universe(self.choices(), seed=1, limit=3)
        again = multiverse.Grid.universe(self.choices(), seed=1, limit=3)
        others = [
            multiverse.Grid.universe(self.choices(), seed=k, limit=3)
            for k in range(2, 8)
        ]
        assert first == again
        assert first.subset and len(first.specs) == 3 and first.total == 6
        assert first.specs[0] == first.default
        mine = {s.sha256 for s in first.specs}
        assert any(mine != {s.sha256 for s in o.specs} for o in others)

    def test_enumeration_is_independent_of_the_order_of_the_declaration(self):
        forward = multiverse.Grid.universe(self.choices(), 0)
        backward = multiverse.Grid.universe(tuple(reversed(self.choices())), 0)
        assert forward == backward

    def test_repeated_names_and_an_empty_budget_are_refused(self):
        with pytest.raises(ValueError, match="distinct"):
            multiverse.Grid.universe(self.choices() + self.choices()[:1], 0)
        with pytest.raises(ValueError, match="limit"):
            multiverse.Grid.universe(self.choices(), 0, limit=0)

    def test_no_choices_give_a_single_default_specification(self):
        grid = multiverse.Grid.universe((), 0)
        assert grid.total == 1 and grid.default.values == ()

    def test_a_specification_added_later_changes_both_hashes_and_the_tier(self):
        base = CharterContracts.make_charter()
        amended = CharterContracts.make_charter(
            multiverse=(
                contracts.Choice(
                    name="imputation",
                    options=("median", "mice", "mean"),
                    default="median",
                ),
            )
        )
        assert base.digest != amended.digest
        declared = multiverse.Grid.fingerprint(base.multiverse)
        used = multiverse.Grid.fingerprint(amended.multiverse)
        assert declared != used
        keep = qualification.Tier.ATTESTED
        assert (
            multiverse.Grid(
                specs=(), total=0, digest=declared, subset=False
            ).downgrade(declared, keep)
            is keep
        )
        assert (
            multiverse.Grid(
                specs=(), total=0, digest=declared, subset=False
            ).downgrade(used, keep)
            is qualification.Tier.UNVERIFIED
        )

    def test_the_declaration_hash_ignores_the_order_of_choices(self):
        assert multiverse.Grid.fingerprint(
            self.choices()
        ) == multiverse.Grid.fingerprint(tuple(reversed(self.choices())))

    def test_results_are_cached_by_finding_specification_and_seed(
        self, tmp_path
    ):
        grid = multiverse.Grid.universe(self.choices(), 0)
        cache = multiverse.Memo()
        calls = []

        def evaluate(spec):
            calls.append(spec.sha256)
            return {"effect": 0.5}

        first = multiverse.Sweep.run(
            grid, evaluate, finding="a", seed=0, cache=cache
        )
        assert len(calls) == 6 and first.cached == 0
        second = multiverse.Sweep.run(
            grid, evaluate, finding="a", seed=0, cache=cache
        )
        assert len(calls) == 6 and second.cached == 6
        multiverse.Sweep.run(grid, evaluate, finding="b", seed=0, cache=cache)
        multiverse.Sweep.run(grid, evaluate, finding="a", seed=1, cache=cache)
        assert len(calls) == 18
        path = tmp_path / "cache.json"
        cache.save(path)
        assert json.loads(path.read_text())
        resumed = multiverse.Memo.load(path)
        assert resumed.items == cache.items
        assert multiverse.Memo.load(tmp_path / "missing.json").items == {}

    def test_the_time_budget_skips_and_records_the_rest(self):
        grid = multiverse.Grid.universe(self.choices(), 0)
        ticks = iter(range(100))
        run = multiverse.Sweep.run(
            grid,
            lambda spec: {"effect": 1.0},
            finding="a",
            seed=0,
            budget=2.5,
            clock=lambda: float(next(ticks)),
        )
        assert 0 < len(run.results) < 6
        assert len(run.results) + len(run.skipped) == 6
        assert all(item[1] == "time budget spent" for item in run.skipped)

    def test_the_run_is_deterministic_under_a_fixed_seed(self):
        grid = multiverse.Grid.universe(self.choices(), 3)
        a = multiverse.Sweep.run(
            grid, lambda s: {"v": 1.0}, finding="x", seed=3
        )
        b = multiverse.Sweep.run(
            grid, lambda s: {"v": 1.0}, finding="x", seed=3
        )
        assert a.results == b.results and a.skipped == ()
