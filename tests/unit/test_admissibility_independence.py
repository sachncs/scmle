"""Conditional-independence tests that falsify but never confirm."""

import math

import numpy
import pandas
import pytest
from scipy import stats

from scmle.assurance.admissibility import dag
from scmle.assurance.admissibility import independence
from scmle.contracts.qualification import Decision
from scmle.contracts.qualification import Subset
from scmle.contracts.qualification import Tier

CHAIN = dag.Dag.build([("a", "b"), ("b", "c"), ("a", "d")], "expert")


class TestAdmissibilityIndependence:
    """The admissibility independence tests."""

    @staticmethod
    def sem_frame(n, seed, extra_edge=False):
        """Linear Gaussian data from a -> b -> c, a -> d (optionally a -> c)."""
        rng = numpy.random.default_rng(seed)
        a = rng.normal(size=n)
        b = 0.8 * a + rng.normal(size=n)
        c = 0.8 * b + (0.7 * a if extra_edge else 0.0) + rng.normal(size=n)
        dd = 0.6 * a + rng.normal(size=n)
        return pandas.DataFrame({"a": a, "b": b, "c": c, "d": dd})

    @staticmethod
    def precision_partial(frame, x, y, given):
        cols = [x, y, *given]
        cov = numpy.cov(frame[cols].to_numpy().T)
        prec = numpy.linalg.inv(cov)
        return -prec[0, 1] / math.sqrt(prec[0, 0] * prec[1, 1])

    @pytest.mark.parametrize("given", [[], ["a"], ["a", "d"]])
    def test_partial_correlation_matches_precision_matrix_and_scipy(
        self, given
    ):
        frame = self.sem_frame(300, 1, extra_edge=True)
        r = independence.Independence.correlate(frame, "b", "c", given)
        assert r == pytest.approx(
            self.precision_partial(frame, "b", "c", given), abs=1e-10
        )
        if given:
            z = frame[given].to_numpy()
            design = numpy.column_stack([numpy.ones(len(frame)), z])
            rb = (
                frame["b"]
                - design @ numpy.linalg.lstsq(design, frame["b"], rcond=None)[0]
            )
            rc = (
                frame["c"]
                - design @ numpy.linalg.lstsq(design, frame["c"], rcond=None)[0]
            )
            assert r == pytest.approx(
                stats.pearsonr(rb, rc).statistic, abs=1e-10
            )
        else:
            assert r == pytest.approx(
                stats.pearsonr(frame["b"], frame["c"]).statistic
            )

    @pytest.mark.parametrize("given", [[], ["a"], ["a", "d"]])
    def test_fisher_z_p_value_follows_the_published_formula(self, given):
        frame = self.sem_frame(200, 2, extra_edge=True)
        result = independence.Independence.fisher(frame, "b", "c", given)
        r = self.precision_partial(frame, "b", "c", given)
        z = math.sqrt(200 - len(given) - 3) * 0.5 * math.log((1 + r) / (1 - r))
        assert result.statistic == pytest.approx(z, abs=1e-9)
        assert result.p_value == pytest.approx(
            2 * (1 - stats.norm.cdf(abs(z))), abs=1e-12
        )
        assert result.effect == pytest.approx(r, abs=1e-10)
        assert result.n == 200

    def test_fisher_z_needs_enough_rows(self):
        frame = self.sem_frame(6, 0)
        independence.Independence.fisher(
            frame, "a", "b", ["c", "d"]
        )  # 6 - 2 - 3 = 1 is enough
        with pytest.raises(ValueError, match="too few"):
            independence.Independence.fisher(
                frame.iloc[:5], "a", "b", ["c", "d"]
            )  # 0 is not

    def test_perfect_correlation_gives_a_zero_p_value(self):
        frame = pandas.DataFrame(
            {"x": numpy.arange(20.0), "y": 2 * numpy.arange(20.0) + 1}
        )
        result = independence.Independence.fisher(frame, "x", "y", [])
        assert result.p_value == 0.0
        assert math.isinf(result.statistic)

    def test_a_constant_column_is_an_error(self):
        frame = pandas.DataFrame({"x": numpy.arange(20.0), "y": numpy.ones(20)})
        with pytest.raises(ValueError, match="no spread"):
            independence.Independence.correlate(frame, "x", "y", [])

    @staticmethod
    def discrete_frame(seed=0, n=600):
        rng = numpy.random.default_rng(seed)
        s = rng.integers(0, 3, n)
        x = (rng.random(n) < 0.1 + 0.4 * s).astype(int)
        y = (rng.random(n) < 0.1 + 0.4 * s).astype(int)
        return pandas.DataFrame({"x": x, "y": y, "s": s})

    def test_stratified_chi_square_equals_the_sum_of_scipy_per_stratum_statistics(
        self,
    ):
        frame = self.discrete_frame()
        result = independence.Independence.stratified(frame, "x", "y", ["s"])
        total = 0.0
        df = 0
        for key, rows in frame.groupby("s"):
            assert key in (0, 1, 2)
            table = pandas.crosstab(rows["x"], rows["y"])
            total += stats.chi2_contingency(table, correction=False)[0]
            df += 1
        assert result.statistic == pytest.approx(total, rel=1e-10)
        assert result.df == df
        assert result.p_value == pytest.approx(
            stats.chi2.sf(total, df), rel=1e-9
        )
        assert result.strata == 0
        # x and y are related only through s, so conditioning removes it
        assert result.p_value > 0.001
        marginal = independence.Independence.stratified(frame, "x", "y", [])
        assert marginal.p_value < 1e-6

    def test_degenerate_strata_are_skipped_and_counted(self):
        frame = pandas.DataFrame(
            {
                "x": [0, 1, 0, 1, 0, 0, 0, 0],
                "y": [0, 1, 1, 0, 1, 1, 1, 1],
                "s": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        )
        result = independence.Independence.stratified(frame, "x", "y", ["s"])
        assert result.strata == 1
        assert result.df == 1
        nothing = independence.Independence.stratified(
            frame.iloc[4:], "x", "y", ["s"]
        )
        assert nothing.df == 0 and nothing.p_value == 1.0

    def test_dispatch_and_refusals(self):
        num = self.sem_frame(100, 0)
        assert (
            independence.Independence.test(num, "a", "b", []).kind
            is independence.Procedure.FISHER_Z
        )
        disc = self.discrete_frame().astype("category")
        assert (
            independence.Independence.test(disc, "x", "y", ["s"]).kind
            is independence.Procedure.STRATIFIED_CHI2
        )
        mixed = disc.assign(w=numpy.arange(len(disc), dtype=float))
        with pytest.raises(ValueError, match="mixed"):
            independence.Independence.test(mixed, "x", "w", [])
        with pytest.raises(ValueError, match="complete"):
            independence.Independence.test(
                num.assign(a=numpy.where(num.index == 0, numpy.nan, num["a"])),
                "a",
                "b",
                [],
            )
        wide = pandas.DataFrame(
            {
                "x": numpy.arange(30).astype(str),
                "y": numpy.arange(30).astype(str),
            }
        )
        with pytest.raises(ValueError, match="too many levels"):
            independence.Independence.test(wide, "x", "y", [])

    def test_implied_statements_of_the_chain(self):
        statements, skipped = independence.Statement.entail(CHAIN)
        texts = {s.text() for s in statements}
        assert "c is independent of a given b" in texts
        assert "c is independent of d given b" in texts
        assert "b is independent of d given a" in texts
        assert len(texts) == 4 and len(statements) == 4
        assert skipped == []
        for s in statements:  # every statement is a true d-separation
            assert CHAIN.separated([s.x], [s.y], s.given)

    def test_latent_parents_skip_the_node(self):
        graph = dag.Dag.build(
            [("U", "a"), ("a", "b"), ("b", "c")], "expert", latent=["U"]
        )
        skipped = independence.Statement.entail(graph)[1]
        assert skipped == ["a"]

    def test_a_true_graph_is_rarely_falsified(self):
        hits = 0
        runs = 200
        for seed in range(runs):
            report = independence.Falsification.falsify(
                CHAIN, self.sem_frame(300, seed)
            )
            hits += bool(report.falsified)
        # family-wise level 0.05; 99% band for 200 runs is about 0.05 + 0.04
        assert hits / runs <= 0.05 + 2.576 * math.sqrt(0.05 * 0.95 / runs)

    def test_a_wrong_graph_is_falsified_when_data_contradict_it(self):
        hits = sum(
            bool(
                independence.Falsification.falsify(
                    CHAIN, self.sem_frame(500, s, extra_edge=True)
                ).falsified
            )
            for s in range(40)
        )
        assert hits >= 38

    def test_report_never_confirms_and_records_every_test(self):
        report = independence.Falsification.falsify(
            CHAIN, self.sem_frame(300, 3), seed=7
        )
        assert report.digest == CHAIN.digest()
        assert report.level == pytest.approx(0.05 / len(report.outcomes))
        assert len(report.checks) == len(report.outcomes)
        assert all(o.verdict.value != "confirmed" for o in report.outcomes)
        assert {v.value for v in independence.Verdict} == {
            "falsified",
            "not_falsified",
            "skipped",
        }
        summary = report.describe()
        assert summary["status"] == "hypothesis"
        assert "confirm" not in " ".join(k for k in summary if k != "note")
        for check in report.checks:
            assert check.subset is Subset.EXPLORATION
            assert check.tier is Tier.UNVERIFIED
            assert check.decision in (Decision.PASS, Decision.WARN)
            assert check.seeds[0] == 7
        assert len({c.identifier for c in report.checks}) == len(report.checks)
        assert len({c.seeds for c in report.checks}) == len(report.checks)

    def test_falsification_threshold_is_inclusive(self, monkeypatch):
        def fake(frame, x, y, given):
            return independence.Independence(
                kind=independence.Procedure.FISHER_Z,
                statistic=1.0,
                p_value=level,
                effect=0.1,
                n=len(frame),
                df=0,
                strata=0,
            )

        statements = independence.Statement.entail(CHAIN)[0]
        level = 0.05 / len(statements)
        monkeypatch.setattr(
            independence.Independence, "test", staticmethod(fake)
        )
        report = independence.Falsification.falsify(
            CHAIN, self.sem_frame(50, 0)
        )
        assert len(report.falsified) == len(statements)
        level = level * 1.0001
        report = independence.Falsification.falsify(
            CHAIN, self.sem_frame(50, 0)
        )
        assert len(report.falsified) == 0

    def test_untestable_statements_are_skipped_not_passed(self):
        frame = self.sem_frame(100, 0)
        frame.loc[0, "b"] = numpy.nan
        report = independence.Falsification.falsify(CHAIN, frame)
        skipped = [
            o
            for o in report.outcomes
            if o.verdict is independence.Verdict.SKIPPED
        ]
        assert skipped and all(o.check is None and o.reason for o in skipped)
        assert report.describe()["skipped"] == len(skipped)

    def test_arguments_are_validated(self):
        frame = self.sem_frame(50, 0)
        for alpha in (0.0, 1.0, float("nan")):
            with pytest.raises(ValueError):
                independence.Falsification.falsify(CHAIN, frame, alpha=alpha)
        with pytest.raises(ValueError, match="not in the data"):
            independence.Falsification.falsify(CHAIN, frame.drop(columns="d"))
