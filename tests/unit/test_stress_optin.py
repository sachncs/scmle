"""Tests for the opt-in shift and stress probes (I3, I4, I5, I7, I12, M5).

- I3: evaluation labels following a moved rule fail (the concept part);
  the clean twin and a covariate-only shift pass; missing target labels
  are refused with that reason;
- I5: one site whose label follows the reversed rule fails at that site;
  homogeneous sites pass; no declared domain is unassessable;
- I7: a proxy that matched the label in development and is independent at
  evaluation fails when the model relies on it; the clean twin, and a
  model that ignores the proxy, pass;
- I12: a stump that can split on either of two redundant columns, one
  fragile under noise, spreads under stress (fail); the single-cause
  control passes;
- I4 and M5: skipped, deferred to the baseline-last phase.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from scmle.evaluation import diagnostics
from scmle.evaluation.stress import concept
from scmle.evaluation.stress import deferred
from scmle.evaluation.stress import domains
from scmle.evaluation.stress import spread
from scmle.evaluation.stress import spurious
from tests import planted


class Ticking:
    """Replaces the deadline clock with a counter."""

    @pytest.fixture
    def ticking(self, monkeypatch):
        """Makes every clock read one tick later than the last."""
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestConcept(Ticking):
    @staticmethod
    def moved(seed: int) -> planted.Planted:
        """The clean problem with evaluation labels from a moved rule.

        Args:
            seed: The seed.

        Returns:
            The clean model and inputs; each evaluation label is
            `signal` - 1 + noise > 0, so P(Y | X) shifted.
        """
        clean = planted.Planted.binary(seed)
        rng = numpy.random.default_rng(seed)
        noise = rng.normal(0, 0.5, len(clean.features))
        target = (clean.features.signal - 1.0 + noise > 0).astype(int)
        return dataclasses.replace(clean, target=target, defect="concept")

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_moved_rule_fails(self, seed):
        found = concept.Concept().compute(self.moved(seed).inputs())
        assert found["status"] == "fail"
        assert found["statistic"] > found["detail"]["covariate"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes(self, seed):
        found = concept.Concept().compute(planted.Planted.binary(seed).inputs())
        assert found["status"] == "pass"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_covariate_shift_is_not_called_concept(self, seed):
        found = concept.Concept().compute(
            planted.Planted.shifted(seed).inputs()
        )
        assert found["status"] == "pass"

    def test_missing_target_labels_are_refused(self):
        problem = planted.Planted.binary()
        unlabelled = problem.target.astype(float) * numpy.nan
        found = concept.Concept().compute(problem.inputs(target=unlabelled))
        assert found["status"] == "unassessable"
        assert "no target labels" in found["reason"]

    def test_no_development_rows_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(labels=None)
        assert concept.Concept().compute(inputs)["status"] == "unassessable"

    @pytest.mark.usefixtures("ticking")
    def test_a_passed_deadline_truncates(self):
        inputs = planted.Planted.binary().inputs(deadline=3.0)
        assert concept.Concept().compute(inputs)["status"] == "truncated"


class TestDomains:
    @staticmethod
    def sited(seed: int, flipped: bool) -> diagnostics.Input:
        """Four sites; optionally site 3's label follows the reversed rule.

        Args:
            seed: The seed.
            flipped: Whether site 3's label is -`signal` + noise > 0.

        Returns:
            The input, the sites as groups; the model a forest that reads
            the site column, so it learns each site's rule when it sees it.
        """
        draw = planted.Draw(seed, planted.ROWS)
        total = len(draw.frame)
        site = draw.rng.integers(0, 4, total)
        draw.frame["site"] = site
        sign = numpy.where((site == 3) & flipped, -1.0, 1.0)
        noise = draw.rng.normal(0, 0.5, total)
        target = pandas.Series(
            (sign * draw.frame.signal + noise > 0).astype(int)
        )
        model = ensemble.RandomForestClassifier(
            n_estimators=30, min_samples_leaf=5, random_state=seed
        )
        problem = planted.Planted.split(draw, target, model)
        return problem.inputs(groups=problem.features.site)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_reversed_site_fails_there(self, seed):
        found = domains.Domains().compute(self.sited(seed, True))
        assert found["status"] == "fail"
        gaps = found["detail"]["gaps"]
        assert found["statistic"] == max(gaps)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_homogeneous_sites_pass(self, seed):
        found = domains.Domains().compute(self.sited(seed, False))
        assert found["status"] == "pass"

    @staticmethod
    def entities(seed: int) -> diagnostics.Input:
        """Many customers with strong own effects and no domain shift.

        Args:
            seed: The seed.

        Returns:
            The input, 100 customers as groups (more than `domains`, so
            they are merged); the model one-hot encodes the customer, so it
            memorises the customers it saw and knows nothing of the rest.
        """
        draw = planted.Draw(seed, 1000)
        total = len(draw.frame)
        customer = draw.rng.integers(0, 100, total)
        effect = draw.rng.normal(0.0, 2.0, 100)
        draw.frame["customer"] = customer
        noise = draw.rng.normal(0, 0.5, total)
        target = pandas.Series(
            (draw.frame.signal + effect[customer] + noise > 0).astype(int)
        )
        model = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [
                    (
                        "customer",
                        preprocessing.OneHotEncoder(handle_unknown="ignore"),
                        ["customer"],
                    )
                ],
                remainder="passthrough",
            ),
            linear_model.LogisticRegression(max_iter=1000),
        )
        problem = planted.Planted.split(draw, target, model)
        return problem.inputs(groups=problem.features.customer)

    def test_in_domain_refits_never_see_the_scored_rows_group(
        self, monkeypatch
    ):
        # Merged domains must not let the in-domain refit see the held-out
        # row's own customer, or the gap measures memorised entities (K8's
        # question), not domain shift.
        inputs = self.entities(0)
        codes = inputs.groups.reset_index(drop=True).to_numpy()
        labels = domains.Domains().label(inputs, len(codes))
        fitted = []
        original = domains.Domains.fit

        def record(inputs, frame, target, rows):
            fitted.append(rows)
            return original(inputs, frame, target, rows)

        monkeypatch.setattr(domains.Domains, "fit", staticmethod(record))
        domains.Domains().compute(inputs)
        partial = 0
        for rows in fitted:
            seen = numpy.zeros(len(codes), dtype=bool)
            seen[rows] = True
            for domain in numpy.unique(labels):
                inside = labels == domain
                if seen[inside].all() or not seen[inside].any():
                    continue
                partial += 1
                trained = set(codes[inside & seen])
                scored = set(codes[inside & ~seen])
                assert not trained & scored
        assert partial == domains.Domains.domains * domains.Domains.folds

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_merged_entities_without_a_domain_shift_show_no_large_gap(
        self, seed
    ):
        # With no domain shift the worst gap is the in-domain refit's extra
        # rows alone. Before the fix it read 0.17-0.34 on seeds 0-5 (every
        # one failing); after it, at most 0.05 over seeds 0-29, two of
        # which (1 and 14) still fail, about the family-wise size 0.05, so
        # the status is not asserted per seed.
        found = domains.Domains().compute(self.entities(seed))
        assert found["statistic"] < 0.1

    def test_the_bootstrap_draws_whole_groups(self):
        # Two groups of 50 rows, each constant: drawing whole groups gives
        # means of 0, 0.5 or 1 only; drawing rows would cluster near 0.5.
        differences = numpy.r_[numpy.zeros(50), numpy.ones(50)]
        members = numpy.r_[numpy.zeros(50, int), numpy.ones(50, int)]
        means = domains.Domains.resample(
            numpy.random.default_rng(0), differences, members
        )
        assert set(numpy.round(means, 9)) <= {0.0, 0.5, 1.0}

    def test_no_domain_is_unassessable(self):
        found = domains.Domains().compute(planted.Planted.binary().inputs())
        assert found["status"] == "unassessable"
        assert "no domain declared" in found["reason"]

    def test_a_series_is_cut_into_periods(self):
        inputs = planted.Planted.binary().inputs(temporal=True)
        found = domains.Domains().compute(inputs)
        assert found["detail"]["design"] == "periods"
        assert found["detail"]["domains"] == domains.Domains.domains


class TestSpurious:
    @staticmethod
    def proxy(seed: int, model: object = None) -> planted.Planted:
        """A binary proxy matching the label 95% in development only.

        Args:
            seed: The seed.
            model: The unfitted model; a logistic regression on every
                column when None.

        Returns:
            The problem; at evaluation the proxy is a fair coin.
        """
        draw = planted.Draw(seed, planted.ROWS)
        total = len(draw.frame)
        target = draw.label(0.5)
        agree = draw.rng.random(total) < 0.95
        early = numpy.where(agree, target, 1 - target)
        late = draw.rng.integers(0, 2, total)
        draw.frame["proxy"] = numpy.where(
            numpy.arange(total) < draw.rows, early, late
        )
        chosen = model or linear_model.LogisticRegression()
        return planted.Planted.split(
            draw, target, chosen, defect="proxy", columns=("proxy",)
        )

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_relied_on_proxy_fails(self, seed):
        found = spurious.Spurious().compute(self.proxy(seed).inputs())
        assert found["status"] == "fail"
        assert found["detail"]["candidates"] == ["proxy"]

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_clean_twin_passes_without_candidates(self, seed):
        found = spurious.Spurious().compute(
            planted.Planted.binary(seed).inputs()
        )
        assert found["status"] == "pass"
        assert found["detail"]["candidates"] == []

    def test_a_model_ignoring_the_proxy_passes(self):
        ignoring = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [("drop", "drop", ["proxy"])], remainder="passthrough"
            ),
            linear_model.LogisticRegression(),
        )
        found = spurious.Spurious().compute(self.proxy(0, ignoring).inputs())
        assert found["status"] == "pass"
        assert found["detail"]["candidates"] == ["proxy"]


class TestSpread:
    @staticmethod
    def stumps(seed: int, redundant: bool) -> planted.Planted:
        """A seeded stump over `signal` and a second column.

        Args:
            seed: The seed.
            redundant: Whether the second column is the sign of `signal`
                (redundant, and robust to noise) rather than pure noise.

        Returns:
            The problem; the stump picks one column at random per seed.
        """
        draw = planted.Draw(seed, planted.ROWS)
        total = len(draw.frame)
        target = draw.label(0.2)
        second = (
            numpy.sign(draw.frame.signal) + draw.rng.normal(0, 0.05, total)
            if redundant
            else draw.rng.normal(size=total)
        )
        draw.frame = pandas.DataFrame(
            {"signal": draw.frame.signal, "second": second}
        )
        model = tree.DecisionTreeClassifier(
            max_depth=1, max_features=1, random_state=seed
        )
        return planted.Planted.split(draw, target, model)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_redundant_columns_spread_under_stress(self, seed):
        found = spread.Spread().compute(self.stumps(seed, True).inputs())
        assert found["status"] == "fail"

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_single_cause_control_passes(self, seed):
        found = spread.Spread().compute(self.stumps(seed, False).inputs())
        assert found["status"] == "pass"

    def test_refits_that_never_differ_are_unassessable(self):
        found = spread.Spread().compute(planted.Planted.binary().inputs())
        assert found["status"] == "unassessable"
        assert "changes nothing" in found["reason"]

    def test_a_model_without_a_seed_is_unassessable(self):
        problem = planted.Planted.binary()
        model = neighbors.KNeighborsClassifier().fit(
            problem.reference, problem.labels
        )
        found = spread.Spread().compute(problem.inputs(estimator=model))
        assert found["status"] == "unassessable"
        assert "random_state" in found["reason"]


class TestDeferred:
    @pytest.mark.parametrize("kind", [deferred.Benchmarks, deferred.Placement])
    def test_benchmarks_are_skipped_until_baseline_last(self, kind):
        found = kind().compute(planted.Planted.binary().inputs())
        assert found["status"] == "skipped"
        assert (
            "deferred by the owner to the baseline-last phase"
            in found["reason"]
        )
