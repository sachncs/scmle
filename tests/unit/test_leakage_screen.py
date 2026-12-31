"""The leakage screen: references, error control, plants and gating."""

import dataclasses
from fractions import Fraction
import math
import os
import pathlib
import subprocess  # nosec B404
import sys

import numpy
import pandas
import pytest
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.metrics import roc_auc_score

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen import association
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import permutation
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import values
from scmle.assurance.admissibility.screen import vetting
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.report import Screen
from scmle.assurance.admissibility.screen.settings import DETECTORS
from scmle.assurance.admissibility.screen.settings import DUPLICATION
from scmle.assurance.admissibility.screen.settings import ECHO
from scmle.assurance.admissibility.screen.settings import ENCODING
from scmle.assurance.admissibility.screen.settings import MAX_ROWS
from scmle.assurance.admissibility.screen.settings import MECHANISM_DEFECTS
from scmle.assurance.admissibility.screen.settings import MISSING
from scmle.assurance.admissibility.screen.settings import PURITY
from scmle.assurance.admissibility.screen.settings import RIDGE
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import multiplicity
import scmle.assurance.ledger.budget

CLS = "classification"
FAST = leakage.Config(
    skill=0.95,
    ceiling=0.9,
    permutations=199,
    bootstrap=100,
)


class TestLeakageScreen:
    """The leakage screen tests."""

    @staticmethod
    def world(seed, n=300, columns=4):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {f"x{i}": rng.normal(size=n) for i in range(columns)}
        )
        frame["y"] = rng.integers(0, 2, n)
        return frame

    @staticmethod
    def run(frame, **options):
        return scanner.Scanner(target="y", task=CLS, cfg=FAST).screen(
            frame, **options
        )

    @staticmethod
    def suspects(report):
        return {(f.feature, f.mechanism) for f in report.suspects}

    # ---- building blocks against references ------------------------------------

    @pytest.mark.parametrize("seed", range(4))
    def test_within_fold_auc_matches_sklearn_per_fold(self, seed):
        # Enforces docs/ARCHITECTURE.md:147.
        rng = numpy.random.default_rng(seed)
        n = 120
        truth = rng.integers(0, 2, n)
        score = numpy.round(rng.normal(size=n) + truth, 1)
        tests = [numpy.arange(0, 60), numpy.arange(60, 120)]
        wins, pairs = fitting.Folds(tests=tests).concordance(
            score[None, :], (truth == 1)[None, :]
        )
        expected = [roc_auc_score(truth[t], score[t]) for t in tests]
        sizes = [(truth[t] == 1).sum() * (truth[t] == 0).sum() for t in tests]
        assert wins[0] / pairs[0] == pytest.approx(
            numpy.average(expected, weights=sizes), abs=1e-12
        )

    def test_a_pooled_auc_would_differ_from_the_within_fold_one(self):
        rng = numpy.random.default_rng(0)
        truth = rng.integers(0, 2, 200)
        score = rng.normal(size=200) + numpy.repeat([0.0, 3.0], 100)
        tests = [numpy.arange(100), numpy.arange(100, 200)]
        within = fitting.Folds(tests=tests).aucs(
            score[None, :], (truth == 1)[None, :]
        )[0]
        assert within != pytest.approx(roc_auc_score(truth, score), abs=1e-3)

    def test_auc_is_nan_when_no_fold_has_both_classes(self):
        out = fitting.Folds(tests=[numpy.arange(2), numpy.arange(2, 4)]).aucs(
            numpy.arange(4.0)[None, :], numpy.ones((1, 4), dtype=bool)
        )
        assert math.isnan(out[0])

    def test_the_ridge_fit_matches_numpy_least_squares_on_a_fold(self):
        rng = numpy.random.default_rng(1)
        n = 80
        x = rng.normal(size=n)
        y = 2 * x + rng.normal(scale=0.1, size=n)
        phi = fitting.Column(series=pandas.Series(x)).basis()
        splits = [
            (numpy.arange(40), numpy.arange(40, 80)),
            (numpy.arange(40, 80), numpy.arange(40)),
        ]
        pred = fitting.Folds(tests=[test for train, test in splits]).fit(
            y[None, :], phi
        )[0]
        train, test = splits[0]
        centred = y[train] - y[train].mean()
        gram = phi[train].T @ phi[train] + RIDGE * numpy.eye(phi.shape[1])
        beta = numpy.linalg.solve(gram, phi[train].T @ centred)
        expected = y[train].mean() + phi[test] @ beta
        assert pred[test] == pytest.approx(expected, abs=1e-9)

    def test_a_linear_relation_is_inside_the_numeric_basis(self):
        x = pandas.Series(numpy.linspace(-3, 3, 200))
        phi = fitting.Column(series=x).basis()
        beta = numpy.linalg.lstsq(phi, x.to_numpy(), rcond=None)[0]
        assert phi @ beta == pytest.approx(x.to_numpy(), abs=1e-9)

    def test_basis_keeps_missing_and_categories_apart(self):
        numeric = pandas.Series(
            numpy.r_[numpy.linspace(0, 1, 30), [numpy.nan] * 5]
        )
        phi = fitting.Column(series=numeric).basis()
        assert phi[-1, -1] == 1.0 and phi[:30, -1].sum() == 0.0
        assert phi.sum(axis=1) == pytest.approx(numpy.ones(35))
        codes = fitting.Column(
            series=pandas.Series([*list("abcab"), None])
        ).basis()
        assert codes.shape == (6, 4)
        assert codes.sum(axis=1).tolist() == [1.0] * 6

    def test_constant_column_has_a_single_basis_column(self):
        assert (
            fitting.Column(series=pandas.Series([1.0] * 50)).basis().shape[1]
            == 1
        )
        assert (
            fitting.Column(series=pandas.Series(["a"] * 50)).basis().shape[1]
            == 1
        )

    def test_permutations_stay_inside_their_strata(self):
        # Enforces docs/LEAKAGE.md:241.
        # Enforces website/src/learn/leakage.html:69-70.
        strata = numpy.repeat([0, 1, 2], [5, 7, 3])
        rng = numpy.random.default_rng(0)
        index = fitting.Strata(labels=strata).permute(50, rng)
        assert index.shape == (50, 15)
        for row in index:
            assert sorted(row) == list(range(15))
            assert (strata[row] == strata).all()
        assert len({tuple(r) for r in index}) > 40

    def test_permutations_are_global_with_one_stratum(self):
        index = fitting.Strata(labels=numpy.zeros(30, dtype=int)).permute(
            20, numpy.random.default_rng(1)
        )
        assert (index != numpy.arange(30)).any(axis=1).all()

    def test_strata_follow_groups_blocks_or_nothing(self):
        # Enforces docs/ARCHITECTURE.md:147.
        assert fitting.Strata.assign(6, None, None).labels.tolist() == [0] * 6
        assert fitting.Strata.assign(6, None, 2).labels.tolist() == [
            0,
            0,
            1,
            1,
            2,
            2,
        ]
        groups = numpy.array(["b", "a", "b", "a"])
        assert fitting.Strata.assign(4, groups, None).labels.tolist() == [
            0,
            1,
            0,
            1,
        ]

    def test_required_permutations_reach_the_by_threshold(self):
        alpha = Fraction(1, 20)
        for family in (1, 2, 10, 30):
            need = permutation.Permutations(alpha=alpha).resamples(family)
            h = multiplicity.Yekutieli().factor(family)
            assert Fraction(1, need + 1) <= alpha / (family * h)
            assert Fraction(1, need) >= alpha / (family * h)
        assert permutation.Permutations(alpha=alpha).resamples(0) == 0

    def test_purity_bound_is_clopper_pearson(self):
        classes = numpy.array([0] * 40 + [1] * 60)
        recorded = numpy.zeros(100, dtype=bool)
        recorded[:30] = True
        bound = association.Recorded(flags=recorded).dominance(
            classes, FAST, None
        )
        low = 0.05 ** (1 / 30)
        assert bound == pytest.approx(1 - (1 - low) * 0.5 / 0.6, abs=1e-12)
        mixed = numpy.zeros(100, dtype=bool)
        mixed[35:65] = True
        expected = 1 - (1 - stats.beta.ppf(0.05, 25, 6)) * 0.5 / 0.4
        assert association.Recorded(flags=mixed).dominance(
            classes, FAST, None
        ) == pytest.approx(expected)

    def test_purity_bound_counts_groups_not_rows_when_grouped(self):
        classes = numpy.repeat([0, 1], 40)
        recorded = classes == 0
        groups = numpy.repeat(numpy.arange(8), 10)
        one_per_group = association.Recorded(flags=recorded).dominance(
            classes, FAST, groups
        )
        assert one_per_group == pytest.approx(0.05 ** (1 / 4))
        assert one_per_group < association.Recorded(flags=recorded).dominance(
            classes, FAST, None
        )

    def test_chi_square_rows_match_scipy(self):
        # Enforces docs/ARCHITECTURE.md:147.
        rng = numpy.random.default_rng(3)
        missing = rng.random(90) < 0.3
        labels = rng.integers(0, 3, 90)
        totals = numpy.bincount(labels).astype(float)
        table = pandas.crosstab(missing, labels).to_numpy()
        expected = stats.chi2_contingency(table, correction=False)[0]
        got = association.Missing(flags=missing).chisquare(
            labels[None, :], totals
        )[0]
        assert got == pytest.approx(expected, rel=1e-12)

    # ---- the screen ------------------------------------------------------------

    def test_a_clean_table_has_no_suspect_and_a_planted_copy_has_one(self):
        frame = self.world(0)
        assert self.run(frame).suspects == ()
        leaky = frame.assign(leak=frame.y * 3.0 + 1)
        report = self.run(leaky)
        assert self.suspects(report) == {("leak", "skill")}
        (found,) = report.suspects
        assert found.statistic == pytest.approx(1.0)
        assert found.lower > FAST.skill
        assert found.adjusted_p <= 0.05 and found.significant

    def test_a_strong_legitimate_predictor_below_the_ceiling_is_not_a_suspect(
        self,
    ):
        frame = self.world(1, n=600)
        frame["strong"] = frame.y + numpy.random.default_rng(1).normal(
            scale=1.0, size=600
        )
        report = self.run(frame)
        (finding,) = [
            f
            for f in report.findings
            if f.feature == "strong" and f.mechanism == SKILL
        ]
        assert 0.6 < finding.statistic < FAST.skill
        # It cannot be a suspect, so it draws no permutations (`sift`).
        assert finding.p_value == 1.0 and not finding.complete
        assert not finding.significant and not finding.suspect
        assert report.suspects == ()

    def test_sift_stops_only_hypotheses_at_or_below_their_ceiling(self):
        frame = self.world(1, n=600)
        frame["strong"] = frame.y + numpy.random.default_rng(101).normal(
            scale=1.0, size=600
        )
        frame["leak"] = frame.y * 3.0
        report = self.run(frame)
        ceilings = Pending.caps(FAST)
        analytic = (ENCODING, DUPLICATION)
        for f in report.findings:
            if f.mechanism in analytic:
                continue
            drawn = f.complete or f.p_value < 1.0
            assert drawn == (f.statistic > ceilings[f.mechanism]), f
        assert self.suspects(report) == {("leak", SKILL)}

    @staticmethod
    def strong(seed, n=600):
        """Two measurements of one case, each above the skill ceiling alone."""
        frame = TestLeakageScreen.world(seed, n=n)
        rng = numpy.random.default_rng(seed + 100)
        case = frame.y * 3.2 + rng.normal(size=n)
        frame["first"] = case + rng.normal(scale=0.2, size=n)
        frame["second"] = case + rng.normal(scale=0.2, size=n)
        return frame

    def test_a_strong_column_the_other_columns_match_is_not_a_suspect(self):
        # Real tables (iris petals, breast cancer radius and perimeter,
        # mushroom odor) hold legitimate columns above the ceiling; each is
        # matched by the other columns together, which no leak is.
        report = self.run(self.strong(3))
        ceilings = Pending.caps(FAST)
        above = [
            f for f in report.findings if f.mechanism == SKILL and f.significant
        ]
        assert {f.feature for f in above} == {"first", "second"}
        assert all(f.lower > ceilings[SKILL] for f in above)
        assert report.suspects == ()

    def test_a_leak_beside_strong_legitimate_columns_is_the_only_suspect(self):
        # A planted copy next to a strong real column: the real column is
        # matched by the rest (the copy), the copy beats the rest.
        frame = self.strong(4)
        frame["leak"] = frame.y * 3.0
        assert {f.feature for f in self.run(frame).suspects} == {"leak"}

    def test_columns_left_out_of_the_rest_cannot_match_a_leak(self):
        # The probe screens its five plants together; each plant is judged
        # against the real columns only, never against another plant.
        frame = self.world(5, n=1500)
        names = ("first", "second", "third")
        noise = numpy.random.default_rng(105).normal(scale=0.38, size=(3, 1500))
        for name, row in zip(names, noise, strict=True):
            frame[name] = frame.y + row
        assert self.suspects(self.run(frame)) == set()
        left = scanner.Scanner(target="y", task=CLS, cfg=FAST).screen(
            frame, apart=names
        )
        assert self.suspects(left) == {(name, SKILL) for name in names}

    def test_leaks_that_each_predict_the_target_perfectly_are_all_suspects(
        self,
    ):
        # A tie with the rest counts: two perfect leaks do not hide each other.
        frame = self.world(5, n=600)
        frame["copy"] = frame.y * 3.0 + 0.01 * frame.x0
        frame["twin"] = frame.y * 3.0 - 0.01 * frame.x1
        assert {f.feature for f in self.run(frame).suspects} == {"copy", "twin"}

    def test_the_family_counts_every_column_and_every_mechanism(self):
        # Enforces docs/ARCHITECTURE.md:147.
        frame = self.world(2, columns=3)
        frame.loc[::4, "x0"] = numpy.nan
        report = self.run(frame)
        mechanisms = [f.mechanism for f in report.findings]
        assert report.family == len(report.findings) == 6
        assert mechanisms.count(SKILL) == 3
        assert mechanisms.count(MISSING) == 1
        assert mechanisms.count(PURITY) == 1
        assert mechanisms.count(DUPLICATION) == 1
        assert report.permutations >= permutation.Permutations(
            alpha=Fraction(1, 20)
        ).resamples(report.family)

    def test_by_decisions_equal_the_exact_adjustment_of_the_reported_p_values(
        self,
    ):
        # Enforces docs/ARCHITECTURE.md:159.
        frame = self.world(3).assign(leak=lambda f: f.y + 0.0)
        report = self.run(frame)
        ps = [f.p_value if f.complete else 1.0 for f in report.findings]
        adjustment = multiplicity.Adjustment.compute(
            ps, scmle.assurance.ledger.budget.Correction.BY, Fraction(1, 20)
        )
        assert [f.significant for f in report.findings] == list(
            adjustment.rejected
        )

    def test_early_stopping_leaves_the_decisions_unchanged(self, monkeypatch):
        frame = self.world(4).assign(leak=lambda f: f.y + 0.0)
        frame["weak"] = frame.y * 0.3 + numpy.random.default_rng(4).normal(
            size=300
        )
        early = self.run(frame)
        original = permutation.Permutations.draw

        def never_stop(self, pending, labels, binned, strata, total, seed):
            # A huge level puts the stopping ceiling out of reach.
            wide = dataclasses.replace(self, alpha=Fraction(10**9))
            return original(wide, pending, labels, binned, strata, total, seed)

        monkeypatch.setattr(permutation.Permutations, "draw", never_stop)
        full = self.run(frame)
        assert any(not f.complete for f in early.findings)
        ceilings = Pending.caps(FAST)
        assert all(
            f.complete
            for f in full.findings
            if f.statistic > ceilings[f.mechanism]
        )
        assert [f.significant for f in early.findings] == [
            f.significant for f in full.findings
        ]
        assert self.suspects(early) == self.suspects(full)

    def test_the_screen_is_deterministic_in_the_seed(self):
        frame = self.world(5).assign(leak=lambda f: f.y * 1.0)
        one, two = self.run(frame), self.run(frame)
        assert one == two
        other = scanner.Scanner(
            target="y", task=CLS, cfg=dataclasses.replace(FAST, seed=9)
        ).screen(frame)
        assert self.suspects(other) == self.suspects(one)

    def test_a_noisy_copy_and_a_threshold_rule_are_suspects(self):
        rng = numpy.random.default_rng(6)
        frame = self.world(6, n=500)
        flip = rng.random(500) < 0.02
        frame["noisy"] = numpy.where(flip, 1 - frame.y, frame.y)
        frame["threshold"] = frame.y + rng.normal(scale=0.25, size=500)
        # Two leaks of one target match each other's skill (`rival`): the
        # threshold rule still beats the noisy copy, and the noisy copy, read
        # as the target, is an echo.
        assert self.suspects(self.run(frame)) == {
            ("noisy", ECHO),
            ("threshold", SKILL),
        }

    def test_a_value_recorded_only_for_one_class_is_a_suspect(self):
        # Enforces docs/ARCHITECTURE.md:147.
        rng = numpy.random.default_rng(7)
        frame = self.world(7, n=400)
        frame["body"] = numpy.where(
            (frame.y == 0) & (rng.random(400) < 0.3),
            rng.normal(size=400),
            numpy.nan,
        )
        report = self.run(frame)
        assert ("body", PURITY) in self.suspects(report)
        found = next(f for f in report.suspects if f.mechanism == PURITY)
        assert found.statistic == 1.0
        low = 0.05 ** (1 / int(frame.body.notna().sum()))
        base = float((frame.y == 0).mean())
        assert found.lower == pytest.approx(1 - (1 - low) * 0.5 / (1 - base))

    def test_missing_only_for_one_class_is_a_missingness_suspect(self):
        rng = numpy.random.default_rng(8)
        frame = self.world(8, n=400)
        frame["boat"] = numpy.where(
            frame.y == 1, rng.normal(size=400), numpy.nan
        )
        report = self.run(frame)
        assert ("boat", MISSING) in self.suspects(report)
        found = next(f for f in report.suspects if f.mechanism == MISSING)
        assert found.statistic == pytest.approx(1.0)

    def test_random_gaps_are_not_a_suspect(self):
        frame = self.world(9, n=400)
        frame.loc[numpy.random.default_rng(9).random(400) < 0.3, "x0"] = (
            numpy.nan
        )
        assert self.run(frame).suspects == ()

    def test_classification_with_more_than_two_classes(self):
        rng = numpy.random.default_rng(10)
        frame = self.world(10, n=450)
        frame["y"] = rng.integers(0, 3, 450)
        frame["leak"] = frame.y * 2.0
        report = self.run(frame)
        assert self.suspects(report) == {("leak", SKILL)}

    def test_regression_copy_and_a_strong_but_noisy_predictor(self):
        rng = numpy.random.default_rng(111)
        frame = self.world(11, n=300)
        frame["y"] = rng.normal(size=300)
        frame["leak"] = frame.y * 2.0 + 1.0
        frame["x1"] = frame.y + rng.normal(scale=1.0, size=300)
        report = scanner.Scanner(
            target="y", task="regression", cfg=FAST
        ).screen(frame)
        assert self.suspects(report) == {("leak", SKILL)}
        strong = next(f for f in report.findings if f.feature == "x1")
        assert strong.statistic < FAST.skill and not strong.suspect

    def test_groups_keep_entities_whole_and_still_find_a_leak(self):
        frame = self.world(12, n=400)
        groups = pandas.Series(numpy.arange(400) // 8)
        frame["leak"] = frame.y + 0.0
        report = self.run(frame, groups=groups)
        assert self.suspects(report) == {("leak", SKILL), ("leak", ECHO)}
        assert report.findings

    def test_time_blocks_run_and_flag_a_leak(self):
        frame = self.world(13, n=400)
        frame["leak"] = frame.y + 0.0
        report = self.run(frame, block_size=20)
        assert self.suspects(report) == {("leak", SKILL), ("leak", ECHO)}

    def test_a_null_outcome_inside_groups_is_not_flagged(self):
        rng = numpy.random.default_rng(14)
        n = 400
        groups = pandas.Series(numpy.arange(n) // 8)
        frame = pandas.DataFrame(
            {
                "x0": numpy.repeat(rng.normal(size=n // 8), 8)
                + rng.normal(size=n)
            }
        )
        base = numpy.repeat(rng.integers(0, 2, n // 8), 8)
        frame["y"] = base
        report = self.run(frame, groups=groups)
        assert report.suspects == ()

    def test_few_rows_or_a_constant_target_say_why_and_flag_nothing(self):
        small = self.run(self.world(15, n=40))
        assert small.suspects == () and small.unchecked == ()
        assert any("low power" in note for note in small.notes)
        lone = self.run(self.world(15, n=40).assign(y=[0] * 39 + [1]))
        assert lone.suspects == () and "too few rows" in lone.notes[0]
        constant = self.world(15).assign(y=1)
        report = self.run(constant)
        assert report.suspects == () and "screen not run" in report.notes[0]
        flat = scanner.Scanner(target="y", task="regression", cfg=FAST).screen(
            self.world(15).assign(y=2.0)
        )
        assert flat.suspects == () and "constant" in flat.notes[0]

    def test_a_family_too_large_to_resolve_is_reported_not_guessed(
        self, monkeypatch
    ):
        monkeypatch.setattr(scanner, "MAX_PERMUTATIONS", 300)
        frame = self.world(16, columns=12).assign(leak=lambda f: f.y + 0.0)
        report = self.run(frame)
        assert report.suspects == () and report.permutations == 0
        assert "permutations" in report.notes[0]

    def test_unknown_columns_and_both_scopes_are_refused(self):
        frame = self.world(17)
        with pytest.raises(ValueError, match="not feature columns"):
            self.run(frame, features=["ghost"])
        with pytest.raises(ValueError, match="not both"):
            self.run(
                frame, groups=pandas.Series(numpy.arange(300)), block_size=5
            )
        with pytest.raises(ValueError, match="same length"):
            self.run(frame, groups=pandas.Series([1, 2]))

    def test_large_tables_are_subsampled_without_losing_the_leak(self):
        frame = self.world(18, n=MAX_ROWS + 500, columns=2)
        frame["leak"] = frame.y + 0.0
        report = self.run(frame)
        assert report.rows == MAX_ROWS
        assert self.suspects(report) == {("leak", SKILL), ("leak", ECHO)}

    def test_subsample_keeps_groups_whole_and_time_order(self):
        n = MAX_ROWS * 2
        groups = numpy.repeat(numpy.arange(n // 4), 4)
        rows = planning.Subsample.draw(n, groups, None, 0).rows
        assert len(rows) >= MAX_ROWS
        kept = groups[rows]
        for g in numpy.unique(kept):
            assert (kept == g).sum() == 4
        drawn = planning.Subsample.draw(n, None, 40, 0)
        rows, block = drawn.rows, drawn.block
        assert (numpy.diff(rows) > 0).all() and block == 20
        drawn = planning.Subsample.draw(100, None, 7, 0)
        all_rows, same = drawn.rows, drawn.block
        assert all_rows.tolist() == list(range(100)) and same == 7

    # ---- size ------------------------------------------------------------------

    def test_the_global_null_is_flagged_no_more_often_than_alpha(self):
        # Enforces docs/ARCHITECTURE.md:159.
        # Enforces docs/LEAKAGE.md:241.
        # Enforces website/src/learn/leakage.html:69-70.
        significant = 0
        worlds = 60
        for seed in range(worlds):
            frame = self.world(1000 + seed, n=200, columns=5)
            report = scanner.Scanner(
                target="y",
                task=CLS,
                cfg=dataclasses.replace(FAST, bootstrap=20, seed=seed),
            ).screen(frame)
            assert report.suspects == ()
            significant += any(f.significant for f in report.findings)
        # BY at 0.05: expect at most about 3 of 60 worlds; 9 would be p < 0.001.
        assert significant <= 8

    # ---- gating ----------------------------------------------------------------

    @staticmethod
    def probed(frame, seed=0):
        """Screens as a run does: certified settings, gates from the probe."""
        names = [c for c in frame.columns if c != "y"]
        return vetting.Vetting.certified("y", CLS, seed).vet(frame, names)

    def test_the_shipped_certificates_are_current_for_every_kind(self):
        store = planning.Certificates().load()
        for detector in DETECTORS.values():
            state = store.state(detector, vetting.Vetting.fingerprint())
            assert state is certificates.Freshness.CURRENT, detector

    def test_the_certificate_key_is_the_same_in_every_process(self):
        # The certificate is written in worker processes and read in others, so
        # its key must not depend on string hashing or on what a process has
        # imported (it once hashed the text of `sys.modules`).
        code = (
            "import sys\n"
            "if sys.argv[1] == 'late':\n"
            "    import benchmarks.qualification.f4_certify\n"
            "from scmle.assurance.admissibility.screen import vetting\n"
            "print(vetting.Vetting.fingerprint())\n"
        )
        keys = set()
        for seed, order in (("1", "early"), ("2", "late")):
            found = subprocess.run(
                [sys.executable, "-c", code, order],
                capture_output=True,
                check=True,
                cwd=pathlib.Path(__file__).resolve().parents[2],
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
            keys.add(found.stdout.split()[-1])
        assert keys == {vetting.Vetting.fingerprint()}

    def test_a_table_where_every_plant_is_found_gates_every_mechanism(self):
        # Enforces docs/LEAKAGE.md:243.
        # Enforces website/src/learn/leakage.html:69.
        report = self.probed(self.world(20))
        assert report.probe == dict.fromkeys(plants.KINDS, True)
        assert set(report.gates) == set(MECHANISM_DEFECTS)
        assert set(report.gates.values()) == {certificates.Authority.GATING}

    def test_few_rows_are_screened_and_say_what_the_screen_would_miss(self):
        report = self.probed(self.world(20, n=30))
        assert report.unchecked == ()
        assert report.probe["leak_copy"] and False in report.probe.values()
        assert any("low power" in n for n in report.notes)
        assert any("may remain undetected" in n for n in report.notes)

    def test_a_missed_plant_is_reported_and_a_suspect_still_blocks(
        self, monkeypatch
    ):
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:166.
        # Enforces website/src/learn/what-scmle-cannot-do.html:36-37.
        found = {**dict.fromkeys(plants.KINDS, True), "leak_threshold": False}
        monkeypatch.setattr(vetting.Vetting, "probe", lambda *a, **k: found)
        report = self.probed(self.world(20).assign(leak=lambda f: f.y + 0.0))
        assert {f.feature for f in report.blocking} == {"leak"}
        assert any("leak_threshold" in n for n in report.notes)

    def test_a_stale_certificate_is_reported_and_does_not_decide(
        self, monkeypatch
    ):
        # Enforces docs/LEAKAGE.md:241.
        # Enforces website/src/learn/leakage.html:69-70.
        monkeypatch.setattr(
            vetting.Vetting, "fingerprint", staticmethod(lambda: "0" * 64)
        )
        report = self.probed(self.world(20))
        assert "published certificate for binary targets: stale" in report.notes
        assert set(report.gates.values()) == {certificates.Authority.GATING}

    def test_the_probe_never_reaches_the_real_report(self):
        report = self.probed(self.world(20))
        assert not {f.feature for f in report.findings} & set(plants.DEFECTS)

    def test_a_column_named_like_a_plant_is_screened_beside_the_plants(self):
        frame = self.world(20).assign(leak_copy=0.0)
        report = self.probed(frame)
        assert set(report.probe) == set(plants.KINDS)

    def test_without_gates_a_suspect_warns_and_cannot_block(self):
        # Enforces docs/ARCHITECTURE.md:176.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:140.
        # Enforces website/src/learn/when-things-go-wrong.html:66.
        frame = self.world(19).assign(leak=lambda f: f.y + 0.0)
        report = self.run(frame)
        found = report.suspects[0]
        assert (
            found.gate is certificates.Authority.DESCRIPTIVE
            and not found.blocking
        )
        assert report.blocking == ()
        assert "warning only" in report.sentences()[0]

    def test_with_probed_gates_a_suspect_blocks(self):
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:140.
        # Enforces website/src/learn/when-things-go-wrong.html:66.
        frame = self.world(20).assign(leak=lambda f: f.y + 0.0)
        report = self.probed(frame)
        assert {f.feature for f in report.blocking} == {"leak"}
        text = report.sentences()[0]
        assert "may block" in text and "not proof" in text

    def test_the_report_is_json_ready_and_says_it_is_not_proof(self):
        import json

        frame = self.world(21).assign(leak=lambda f: f.y + 0.0)
        document = self.run(frame).encode()
        assert "not proof" in document["note"]
        assert document["rule"] == "benjamini-yekutieli"
        assert document["suspects"] == ["leak"]
        assert document["blocking"] == []
        assert json.loads(json.dumps(document)) == document

    def test_screen_table_orders_by_time_and_respects_groups(self):
        frame = self.world(22, n=300).assign(leak=lambda f: f.y + 0.0)
        frame["t"] = numpy.random.default_rng(22).permutation(300)
        frame["g"] = numpy.arange(300) % 30
        by_time = vetting.Vetting.certified("y", CLS, 0).vet(
            frame, ["x0", "leak"], time_column="t"
        )
        by_group = vetting.Vetting.certified("y", CLS, 0).vet(
            frame, ["x0", "leak"], "g", "t"
        )
        assert {f.feature for f in by_time.suspects} == {"leak"}
        assert {f.feature for f in by_group.suspects} == {"leak"}
        assert by_time.rows == by_group.rows == 300

    def test_r2_matches_sklearn_for_the_observed_regression_fit(self):
        # Enforces docs/ARCHITECTURE.md:147.
        rng = numpy.random.default_rng(23)
        n = 200
        x = rng.normal(size=n)
        y = x + rng.normal(size=n)
        folds = leakage.Blocks(groups=None, block=None).carve(
            numpy.zeros(n), leakage.Continuous(), 5, 0
        )
        problem = values.Values(
            y=y,
            classes=0,
            splits=folds,
            total=float(((y - y.mean()) ** 2).sum()),
        )
        phi = fitting.Column(series=pandas.Series(x)).basis()
        got = problem.quantify(phi)(y[None, :])[0]
        pred = fitting.Folds(tests=[test for train, test in folds]).fit(
            y[None, :], phi
        )[0]
        assert got == pytest.approx(r2_score(y, pred), abs=1e-12)

    def test_a_wide_multiclass_table_is_declined_quickly_and_says_so(self):
        import time

        import numpy
        import pandas

        from scmle.assurance.admissibility.screen import vetting

        rng = numpy.random.default_rng(0)
        codes = rng.integers(0, 10, 600)
        # Near copies of the class: every column is above the ceiling, so every
        # one needs permutations (`sift`) and the work exceeds the budget.
        frame = pandas.DataFrame(
            codes[:, None] + rng.normal(scale=0.05, size=(600, 64)),
            columns=[f"c{i}" for i in range(64)],
        )
        frame["y"] = codes
        started = time.monotonic()
        report = vetting.Vetting.certified("y", "classification", 0).vet(
            frame, [c for c in frame if c != "y"], time_budget_seconds=120
        )
        assert time.monotonic() - started < 20
        assert not [f for f in report.findings if f.suspect]
        assert any("limit is" in note for note in report.notes)
        assert len(report.unchecked) == 64

    # ---- a screen that did not run is never clean (ERR-2) ----------------------

    def test_few_rows_are_screened_and_a_lone_class_row_is_unchecked(self):
        report = self.run(self.world(30, n=12))
        assert report.unchecked == () and report.warning == ""
        lone = self.run(self.world(30, n=12).assign(y=[0] * 11 + [1]))
        assert lone.findings == ()
        assert lone.unchecked == ("x0", "x1", "x2", "x3")
        assert "NOT RUN for 4 columns" in lone.warning
        assert "add rows" in lone.warning

    def test_a_degenerate_target_lists_every_column_as_unchecked(self):
        frame = self.world(31).assign(y=0)
        report = self.run(frame)
        assert report.unchecked == ("x0", "x1", "x2", "x3")
        assert report.rationale.startswith("screen not run")

    def test_columns_that_cannot_be_tested_are_unchecked_not_clean(self):
        frame = self.world(32).assign(x0=1.0, x1=1.0, x2=1.0, x3=1.0)
        report = self.run(frame)
        assert report.family == 0
        assert report.unchecked == ("x0", "x1", "x2", "x3")
        assert "no column could be tested" in report.warning

    def test_the_budget_remedy_is_kept_for_a_declined_screen(self):
        declined = Screen(
            findings=(),
            rows=10,
            family=0,
            permutations=0,
            alpha=0.05,
            gates={},
            ceilings={},
            notes=(),
            unchecked=("a",),
            rationale="work limit for a 2 s budget",
        )
        assert declined.remedy == "raise --budget or screen fewer columns"
