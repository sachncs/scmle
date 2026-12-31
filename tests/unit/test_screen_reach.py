"""The tie bound of a column's skill, and what it lets the screen skip.

A score read from one column gives equal values equal scores inside a fold,
so the pairs of a positive and a negative row that share a value can only
tie: their count bounds every such score's AUC from above (`fitting.reach`).
A column whose bound is at or below the skill ceiling cannot be a suspect,
so the screen fits nothing for it, and a wide table of sparse counts with
many classes (OpenML 1457, 10,000 word counts and 50 authors, which the
screen declined for its time budget) is screened within its share.
"""

import dataclasses
import math

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import qualify
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import hypotheses
from scmle.assurance.admissibility.screen import mechanisms
from scmle.assurance.admissibility.screen import outcome
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import records
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting


class TestScreenReach:
    """The screen reach tests."""

    @staticmethod
    def table(
        rows: int, classes: int, seed: int
    ) -> tuple[pandas.DataFrame, str]:
        """A table of mixed columns beside a class target."""
        rng = numpy.random.default_rng(seed)
        target = rng.integers(0, classes, rows)
        noisy = target + rng.normal(0, 0.8, rows)
        gappy = rng.normal(size=rows)
        gappy[rng.random(rows) < 0.2] = numpy.nan
        frame = pandas.DataFrame(
            {
                "noisy": noisy,
                "levels": rng.choice(list("abcdefghijklmn"), rows),
                "counts": rng.poisson(0.3, rows) + (target == 1),
                "gappy": gappy,
                "copy": target.astype(float),
                "y": target,
            }
        )
        return frame, "y"

    @staticmethod
    def problem(frame: pandas.DataFrame, target: str) -> outcome.Problem:
        """The encoded outcome with the certified folds."""
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=3)
        return outcome.Problem.form(
            frame[target], "classification", cfg, None, None
        )

    def test_reach_bounds_every_column_skill(self) -> None:
        """The tie bound is never below the column's cross-fitted skill."""
        for classes in (2, 3, 7):
            for seed in range(4):
                frame, target = self.table(240, classes, seed)
                encoded = self.problem(frame, target)
                for name in ("noisy", "levels", "counts", "gappy", "copy"):
                    series = frame[name]
                    phi = fitting.Column(series=series).basis()
                    skill = encoded.quantify(phi)(encoded.y[None, :])[0]
                    most = encoded.reach(series)
                    assert most >= skill - 1e-12, (classes, seed, name)

    def test_reach_of_a_copy_is_one(self) -> None:
        """A column that spells the class ties no positive with a negative."""
        frame, target = self.table(200, 4, 1)
        assert self.problem(frame, target).reach(frame["copy"]) == 1.0

    def test_capped_column_is_not_fitted_and_draws_nothing(self) -> None:
        """A column bounded under the ceiling keeps its bound and stays inactive."""
        frame, target = self.table(300, 5, 2)
        encoded = self.problem(frame, target)
        cfg = leakage.CERTIFIED
        rng = numpy.random.default_rng(0)
        sparse = pandas.Series((rng.random(300) < 0.02).astype(float))
        most = encoded.reach(sparse)
        assert most <= cfg.skill
        [found] = hypotheses.Skill(problem=encoded).gauge(
            "sparse",
            fitting.Column(series=sparse).basis(),
            most=most,
            ceiling=cfg.skill,
        )
        assert found.capped
        assert found.observed == most
        assert mechanisms.Pending.sift([found], cfg) == 0
        [fitted] = hypotheses.Skill(problem=encoded).gauge(
            "copy",
            fitting.Column(series=frame["copy"]).basis(),
            most=encoded.reach(frame["copy"]),
            ceiling=cfg.skill,
        )
        assert not fitted.capped

    @staticmethod
    def wide(rows: int, columns: int, classes: int) -> pandas.DataFrame:
        """Sparse word counts beside many authors, as OpenML 1457 holds.

        Half of the words appear at most once in a review (a 0/1 column,
        as 2,473 of 1457's 10,000 are on its development rows); the rest may
        repeat.
        """
        rng = numpy.random.default_rng(7)
        present = rng.random((rows, columns)) < 0.01
        repeats = rng.integers(1, 6, (rows, columns))
        repeats[:, : columns // 2] = 1
        counts = (present * repeats).astype("float64")
        frame = pandas.DataFrame(
            counts, columns=[f"w{i}" for i in range(columns)]
        )
        frame["author"] = numpy.arange(rows) % classes
        return frame

    def test_wide_sparse_multiclass_table_fits_its_share(self) -> None:
        """Sparse counts with 50 classes are not declined for a 1800 s budget."""
        frame = self.wide(1000, 6000, 50)
        names = [c for c in frame.columns if c != "author"]
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=0)
        limit = settings.Budget(seconds=1800.0).share()
        # Fitting every column's skill for each of the 50 classes would not fit,
        # nor would grouping the 0/1 columns along every other column's order.
        whole = (len(names), 0, 0)
        assert settings.Cost.prepare(whole, len(names), 50, (0, 0, 0)) > limit
        flags = 1000 * (len(names) // 2) * len(names)
        assert settings.Cost.prepare(whole, 0, 50, (0, flags, 0)) > limit
        declined = planning.Scope(
            frame=frame,
            target="author",
            task="classification",
            cfg=cfg,
            names=names,
            groups=None,
            block=None,
        ).admit(limit)
        assert declined is None

    def test_two_ended_flag_is_never_more_precise_than_noise(self) -> None:
        """A 0/1 column has R >= 1 on any grouping constant in it."""
        rng = numpy.random.default_rng(11)
        for trial in range(300):
            rows = int(rng.integers(6, 80))
            values = (rng.random(rows) < rng.random()).astype("float64")
            outcome = (rng.random(rows) < rng.random()).astype("float64")
            # Groups constant in the column: its levels split further at random.
            labels = pandas.factorize(
                values * 1000 + rng.integers(0, 1 + trial % 7, rows)
            )[0]
            found = records.Mean.precision(labels, outcome, values)
            if found is not None:
                assert found[0] >= 1.0 - 1e-12, trial

    def test_two_ended_flags_are_not_target_mean_candidates(self) -> None:
        """Flags at the class indicators' ends are left out; rates are not."""
        rng = numpy.random.default_rng(5)
        frame = pandas.DataFrame(
            {
                "flag": (rng.random(200) < 0.3).astype("float64"),
                "rate": rng.random(200),
                "y": rng.integers(0, 3, 200),
            }
        )
        encoded = self.problem(frame, "y")
        assert records.Encodings(
            frame=frame, names=["flag", "rate"], problem=encoded
        ).candidates() == [1]

    def test_best_other_column_is_chosen_by_fitted_skill(self) -> None:
        """A capped column's bound does not stand in for its skill in a rest."""
        frame, target = self.table(300, 2, 4)
        encoded = self.problem(frame, target)
        noisy = fitting.Column(series=frame["noisy"]).basis()
        levels = fitting.Column(series=frame["levels"]).basis()
        skill = encoded.quantify(noisy)(encoded.y[None, :])[0]
        weak = encoded.quantify(levels)(encoded.y[None, :])[0]
        assert weak < skill
        # The weak column's bound is above the strong column's skill.
        others = [
            (float(skill), noisy, False),
            (float(skill) + 0.05, levels, True),
        ]
        found, design = hypotheses.Skill(problem=encoded).best(others)
        assert found == skill
        assert design is noisy

    @staticmethod
    def noise() -> pandas.DataFrame:
        """A binary target, one real predictor and two noise columns."""
        rng = numpy.random.default_rng(0)
        rows = 600
        x = rng.normal(size=rows)
        return pandas.DataFrame(
            {
                "x": x,
                "flag": rng.integers(0, 2, rows),
                "three": rng.integers(0, 3, rows),
                "y": (x + rng.normal(size=rows) > 0).astype(int),
            }
        )

    def test_capped_skill_is_not_reported_as_the_observed_statistic(
        self,
    ) -> None:
        """A tie bound is published as a bound, never as the observed skill.

        Reported as the statistic, the bounds of two noise columns read 0.75
        and 0.83, close to the real predictor's fitted 0.86, though their own
        fitted skills are near 0.5.
        """
        frame = self.noise()
        report = vetting.Vetting.certified("y", "classification", 1).vet(
            frame, ["x", "flag", "three"]
        )
        skills = {
            f.feature: f for f in report.findings if f.mechanism == "skill"
        }
        for name in ("flag", "three"):
            finding = skills[name]
            assert math.isnan(finding.statistic), name
            assert finding.cap is not None
            assert finding.cap <= leakage.CERTIFIED.skill
        fitted = skills["x"]
        assert math.isfinite(fitted.statistic)
        assert fitted.cap is None

    def test_capped_skill_is_recorded_without_an_effect(self) -> None:
        """The ledger records no effect for a capped skill, and names its bound."""
        frame = self.noise()
        report = vetting.Vetting.certified("y", "classification", 1).vet(
            frame, ["x", "flag", "three"]
        )
        [finding] = [
            f
            for f in report.findings
            if f.feature == "flag" and f.mechanism == "skill"
        ]
        check = qualify.Diagnosis(rows=report.rows, seed=1).screened(finding, 0)
        assert check.statistic == 0.0
        assert check.effect == 0.0
        assert f"{finding.cap:.3f}" in check.null
