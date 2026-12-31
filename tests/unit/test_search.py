"""Tests for search-space contracts and tunable adapters."""

import os
import random

import pytest

from scmle.contracts import errors
from scmle.contracts import search
from scmle.contracts import tasks
from scmle.models import conformance
import scmle.models.registry

LICENSED = {"tabpfn": "TABPFN_TOKEN"}
"""Adapters whose fit downloads weights behind a licence, by the environment
variable holding the token: without it the library refuses to download in a
non-interactive session, so conformance cannot fit them (as the golden
adapter records keep only their metadata, `tests/golden/models`)."""


class TestSearch:
    """The search tests."""

    def test_parameters_sample_inside_their_domains(self):
        rng = random.Random(0)
        floats = search.Real(name="x", low=0.1, high=10.0, log=True)
        ints = search.Integer(name="n", low=2, high=9)
        logs = search.Integer(name="m", low=1, high=100, log=True)
        choices = search.Choice(name="c", choices=("a", "b"))
        rounds = range(200)
        assert all(0.1 <= floats.sample(rng) <= 10.0 for index in rounds)
        assert all(2 <= ints.sample(rng) <= 9 for index in rounds)
        assert all(1 <= logs.sample(rng) <= 100 for index in rounds)
        assert all(choices.sample(rng) in ("a", "b") for index in rounds)

    def test_log_sampling_covers_orders_of_magnitude(self):
        rng = random.Random(1)
        draws = [
            search.Real(name="x", low=1e-3, high=1e3, log=True).sample(rng)
            for index in range(400)
        ]
        assert (
            sum(d < 1 for d in draws) > 100 and sum(d > 1 for d in draws) > 100
        )

    def test_space_sampling_is_deterministic_per_seed(self):
        space = search.Space(
            parameters=(
                search.Real(name="x", low=0, high=1),
                search.Integer(name="n", low=1, high=5),
            )
        )
        assert space.sample(random.Random(3)) == space.sample(random.Random(3))
        assert space.names() == ("x", "n")

    def test_parameters_are_immutable_and_comparable(self):
        param = search.Integer(name="n", low=1, high=3)
        with pytest.raises(AttributeError):
            param.low = 2
        assert param == search.Integer(name="n", low=1, high=3)

    def test_adapters_apply_sampled_params(self):
        registry = scmle.models.registry.Catalog.stock()
        forest = registry.get("random_forest")
        sampled = forest.space.sample(random.Random(0))
        estimator = forest.build(tasks.Task.BINARY, 0, sampled)
        for key, value in sampled.items():
            assert estimator.get_params()[key] == value
        assert registry.get("dummy").space is None

    def test_every_tunable_builtin_samples_valid_configurations(self):
        registry = scmle.models.registry.Catalog.stock()
        for adapter in registry.adapters.values():
            if not adapter.available():
                continue  # Optional library not installed in this environment.
            token = LICENSED.get(adapter.name)
            if token is not None and not os.environ.get(token):
                continue  # Its weights need a licence this machine lacks.
            conformance.Audit(adapter).comply()
            assert adapter.space is None or len(adapter.space.names()) > 0

    def test_conformance_rejects_ignored_search_parameter(self):
        from sklearn import dummy

        from scmle.contracts import models

        class Ignoring(models.Model):
            name = "ignoring"
            family = "x"
            capabilities = models.Capabilities(
                tasks=frozenset({tasks.Task.BINARY})
            )
            space = search.Space(
                parameters=(search.Real(name="alpha", low=0.1, high=1.0),)
            )

            def build(self, task, seed, params=None):
                return dummy.DummyClassifier(strategy="prior")

        with pytest.raises(errors.ConfigError, match="not applied"):
            conformance.Audit(Ignoring()).comply()

    def test_search_spec_defaults_and_hash_sensitivity(self):
        base = tasks.Config(data=tasks.Dataset(uri="x", target="y"))
        off = tasks.Config(
            data=tasks.Dataset(uri="x", target="y"),
            search=tasks.Search(leaders=0),
        )
        assert base.search.leaders == 2 and base.search.optimizer == "random"
        assert base.digest() != off.digest()
