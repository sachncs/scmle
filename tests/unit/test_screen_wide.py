"""The screen's preparation scales with width and decides as before."""

import dataclasses

import numpy
import pandas
import pytest

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import fitting
from scmle.assurance.admissibility.screen import ordering
from scmle.assurance.admissibility.screen import outcome
from scmle.assurance.admissibility.screen import pairing
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import records
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import spelling


class TestScreenWide:
    """The screen wide tests."""

    @staticmethod
    def sorted_runs(values, orders):
        """`records.Grouping.runs` as it was: one stable sort along every order."""
        codes, levels = pandas.factorize(values)
        shares = numpy.bincount(codes, minlength=len(levels)) / len(values)
        best = 1.0 - float((shares**2).sum())
        ranks = pandas.factorize(values, sort=True)[0]
        first = numpy.argsort(ranks, kind="stable")
        ranked = ranks[first]
        labels = None
        for key in orders:
            then = numpy.argsort(key[first], kind="stable")
            held = ranked[then]
            changed = held[1:] != held[:-1]
            moved = key[first][then]
            moved = moved[1:] != moved[:-1]
            found = (numpy.count_nonzero(changed) + 1) / (
                numpy.count_nonzero(changed | moved) + 1
            )
            if found < best:
                best = found
                steps = numpy.concatenate(([True], changed))
                labels = numpy.empty(len(values), dtype="int64")
                labels[first[then]] = numpy.cumsum(steps) - 1
        return labels

    @staticmethod
    def table(rng, rows, width):
        """A column and orders of every kind: binned copies, noise, ties, gaps."""
        source = rng.normal(size=rows)
        bins = numpy.digitize(source, numpy.quantile(source, [0.25, 0.5, 0.75]))
        values = numpy.round(rng.random(4)[bins], 2)
        orders = []
        for index in range(width):
            kind = index % 4
            if kind == 0:
                key = rng.integers(0, rng.integers(1, 6), size=rows)
            elif kind == 1:
                key = rng.permutation(rows)
            elif kind == 2:
                key = numpy.digitize(source, numpy.sort(rng.normal(size=3)))
            else:
                key = rng.integers(0, rows // 3 + 1, size=rows)
            orders.append(pandas.factorize(key, sort=True)[0].astype("int64"))
        return values, orders

    @pytest.mark.parametrize("seed", range(40))
    def test_counted_runs_equal_one_sort_along_every_order(self, seed):
        rng = numpy.random.default_rng(seed)
        values, orders = self.table(rng, int(rng.integers(5, 300)), 9)
        expected = self.sorted_runs(values, orders)
        found = records.Grouping(values=values, orders=orders).runs()
        if expected is None:
            assert found is None
        else:
            assert numpy.array_equal(found, expected)

    @pytest.mark.parametrize("seed", range(20))
    def test_runs_with_gaps_and_wider_block_counts_choose_as_before(self, seed):
        # A column with gaps sees its orders on the recorded rows only, so some
        # key codes are absent there; its block counts come from all rows.
        rng = numpy.random.default_rng(100 + seed)
        values, orders = self.table(rng, 200, 8)
        held = rng.random(200) < 0.6
        stacked = numpy.stack(orders)
        blocks = stacked.max(axis=1) + 1
        expected = self.sorted_runs(values[held], stacked[:, held])
        found = records.Grouping(
            values=values[held], orders=stacked[:, held], blocks=blocks
        ).runs()
        if expected is None:
            assert found is None
        else:
            assert numpy.array_equal(found, expected)

    def test_the_floor_is_below_every_exact_share(self):
        rng = numpy.random.default_rng(7)
        for ignored in range(200):
            rows = int(rng.integers(2, 60))
            values = rng.integers(0, rng.integers(1, 8), size=rows)
            key = rng.integers(0, rng.integers(1, 12), size=rows)
            key = pandas.factorize(key, sort=True)[0]
            ranks, levels = pandas.factorize(values, sort=True)
            blocks = numpy.array([key.max() + 1])
            exact = ordering.Ranks(codes=ranks, levels=len(levels)).shares(
                key[None, :], blocks
            )
            low = ordering.Orders.floor(len(levels), blocks, rows)
            assert low[0] <= exact[0] + 1e-12

    def test_a_binned_copy_is_found_among_many_unrelated_orders(self):
        rng = numpy.random.default_rng(3)
        values, orders = self.table(rng, 400, 4)
        noise = [rng.permutation(400) for ignored in range(300)]
        labels = records.Grouping(
            values=values, orders=[*noise, orders[2]]
        ).runs()
        assert labels is not None
        assert numpy.array_equal(
            labels, self.sorted_runs(values, [*noise, orders[2]])
        )

    @pytest.mark.parametrize("seed", range(20))
    def test_shared_key_sorts_restricted_to_held_rows_choose_as_before(
        self, seed
    ):
        rng = numpy.random.default_rng(200 + seed)
        values, orders = self.table(rng, 240, 8)
        held = rng.random(240) < 0.7
        stacked = numpy.stack(orders)
        sorts = ordering.Orders.restrict(
            ordering.Orders(keys=stacked).arrange(), held
        )
        assert numpy.array_equal(
            sorts, ordering.Orders(keys=stacked[:, held]).arrange()
        )
        expected = self.sorted_runs(values[held], stacked[:, held])
        found = records.Grouping(
            values=values[held],
            orders=stacked[:, held],
            blocks=stacked.max(axis=1) + 1,
            sorts=sorts,
        ).runs()
        if expected is None:
            assert found is None
        else:
            assert numpy.array_equal(found, expected)

    @staticmethod
    def columns(rng, rows):
        """Columns of every kind a screen proposes: numbers, gaps, text, dates."""
        whole = rng.integers(0, 4, size=rows).astype("float64")
        gaps = whole.copy()
        gaps[rng.random(rows) < 0.2] = numpy.nan
        return [
            pandas.Series(whole),
            pandas.Series(gaps),
            pandas.Series(numpy.round(rng.random(rows) * 3, 1)),
            pandas.Series(rng.integers(0, 3, size=rows)),
            pandas.Series(rng.integers(0, 3, size=rows)).astype("Int64"),
            pandas.Series(rng.choice(["a", "b", "1", None], size=rows)),
            pandas.Series(
                rng.choice([1, 1.0, True, "1", 2], size=rows), dtype=object
            ),
            pandas.Series(rng.random(rows) < 0.5),
            pandas.Series(rng.choice(["x", "y", "2"], size=rows)).astype(
                "category"
            ),
            pandas.Series(
                pandas.to_datetime(rng.integers(0, 3, size=rows), unit="D")
            ),
            pandas.Series(numpy.where(rng.random(rows) < 0.5, -0.0, 1.0)),
        ]

    @pytest.mark.parametrize("seed", range(5))
    def test_spelling_distinct_values_codes_every_row_as_spelling_each(
        self, seed
    ):
        rng = numpy.random.default_rng(seed)
        lookup = {"0": 0, "1": 1, "2": 2, "a": 3, "True": 4, "nan": 5}
        for series in self.columns(rng, 60):
            expected = (
                series.map(spelling.Spelling.write).map(lookup).fillna(-1)
            )
            found = spelling.Spelling(lookup=lookup).recode(series)
            assert numpy.array_equal(found, expected.to_numpy("int64"))

    @staticmethod
    def written(values):
        """The indicators of a few-valued column built through its text."""
        raw = pandas.Series(values).astype("object")
        labels = raw.where(raw.notna(), "<missing>").astype(str)
        return pandas.get_dummies(labels).to_numpy(dtype="float64")

    @pytest.mark.parametrize("seed", range(10))
    def test_numeric_indicators_equal_those_built_through_text(self, seed):
        rng = numpy.random.default_rng(seed)
        values = rng.choice([0.0, 1.0, 2.5, 10.0, 100.0, 3.0], size=80)
        values[rng.random(80) < 0.3 * (seed % 2)] = numpy.nan
        assert numpy.array_equal(
            fitting.Column(series=pandas.Series(values)).basis(),
            self.written(values),
        )

    def test_a_negative_zero_keeps_its_own_indicator(self):
        values = numpy.array([0.0, -0.0, 1.0, 0.0, -0.0, 1.0])
        assert fitting.Column(series=pandas.Series(values)).basis().shape == (
            6,
            3,
        )

    @staticmethod
    def textual(series):
        """`fitting.basis` as it was for a column it gives indicators."""
        if pandas.api.types.is_datetime64_any_dtype(series):
            series = (series - series.min()) / pandas.Timedelta(days=1)
        numeric = pandas.api.types.is_numeric_dtype(
            series
        ) and not pandas.api.types.is_bool_dtype(series)
        if numeric:
            values = series.to_numpy(dtype="float64")
            labels = pandas.Series(values).astype("object")
        else:
            labels = series.reset_index(drop=True).astype("object")
        labels = labels.where(labels.notna(), "<missing>").astype(str)
        return pandas.get_dummies(labels).to_numpy(dtype="float64")

    @pytest.mark.parametrize("seed", range(5))
    def test_indicators_of_every_kind_of_column_are_those_of_its_text(
        self, seed
    ):
        rng = numpy.random.default_rng(seed)
        kinds = [
            *self.columns(rng, 70),
            pandas.Series(rng.choice(["p", "q", "r"], size=70), dtype=object),
            pandas.Series(rng.choice(["p", "q", "r"], size=70), dtype="str"),
        ]
        for series in kinds:
            if series.nunique(dropna=False) > 10:
                continue
            assert numpy.array_equal(
                fitting.Column(series=series).basis(), self.textual(series)
            )

    @pytest.mark.parametrize("seed", range(10))
    def test_groupings_leave_out_the_column_own_order(self, seed):
        rng = numpy.random.default_rng(300 + seed)
        values, orders = self.table(rng, 150, 6)
        own = pandas.factorize(values, sort=True)[0]
        stacked = numpy.stack([*orders[:3], own, *orders[3:]])
        found = records.Grouping(values=values, orders=stacked).groups(3)
        expected = self.sorted_runs(values, numpy.delete(stacked, 3, axis=0))
        assert len(found) == (1 if expected is None else 2)
        if expected is not None:
            assert numpy.array_equal(found[1], expected)

    @staticmethod
    def problem(labels, rows, folds=5, seed=0):
        """The encoded outcome of `labels` with folds fixed apart from it."""
        splits = leakage.Blocks(groups=None, block=None).carve(
            numpy.zeros(rows), leakage.Continuous(), folds, seed
        )
        classes = int(labels.max()) + 1
        return outcome.Classes(
            y=labels,
            classes=classes,
            splits=splits,
            total=0.0,
        )

    @staticmethod
    def pairings(rng, column, labels, count):
        """Random and adversarial pairings: a class put on a column's rarest rows."""
        order = numpy.argsort(
            pandas.Series(column)
            .map(pandas.Series(column).value_counts())
            .to_numpy(),
            kind="stable",
        )
        found = [rng.permutation(labels) for ignored in range(count)]
        for target in numpy.unique(labels):
            moved = numpy.empty_like(labels)
            ranked = numpy.concatenate(
                [labels[labels == target], labels[labels != target]]
            )
            moved[order] = ranked
            found.append(moved)
        return found

    @pytest.mark.parametrize("seed", range(12))
    def test_the_peak_bounds_the_tie_bound_under_every_pairing(self, seed):
        rng = numpy.random.default_rng(seed)
        rows = int(rng.integers(60, 240))
        classes = int(rng.integers(2, 8))
        labels = rng.integers(0, classes, size=rows)
        labels[:classes] = numpy.arange(classes)
        sparse = numpy.where(
            rng.random(rows) < rng.uniform(0.01, 0.4),
            rng.integers(1, 5, size=rows),
            0,
        )
        for column in (sparse, rng.integers(0, 3, size=rows)):
            series = pandas.Series(column)
            for paired in self.pairings(rng, column, labels, 30):
                encoded = self.problem(paired, rows)
                orbit = pairing.Orbit.survey(encoded)
                top = orbit.peak(series, encoded)
                assert encoded.reach(series) <= top + 1e-12

    def test_the_peak_is_the_same_for_every_pairing(self):
        rng = numpy.random.default_rng(5)
        labels = rng.integers(0, 6, size=300)
        column = pandas.Series(numpy.where(rng.random(300) < 0.05, 1, 0))
        tops = {
            pairing.Orbit.survey(encoded).peak(column, encoded)
            for encoded in (
                self.problem(rng.permutation(labels), 300)
                for ignored in range(20)
            )
        }
        assert len(tops) == 1

    def test_sparse_flags_leave_the_family_and_a_planted_copy_stays(self):
        # A wide table of rare flags (Internet Advertisements: 1,558 columns, 28
        # able to pass the skill ceiling under any pairing) and one copy of the
        # class: the flags leave the family, the copy stays and is a suspect.
        rng = numpy.random.default_rng(11)
        rows = 600
        target = rng.random(rows) < 0.15
        frame = pandas.DataFrame(
            {
                f"flag{k}": (rng.random(rows) < 0.02).astype("int64")
                for k in range(120)
            }
        )
        frame["copy"] = numpy.where(
            rng.random(rows) < 0.97, target, ~target
        ).astype("int64")
        frame["y"] = target.astype("int64")
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=3)
        report = scanner.Scanner(
            target="y", task="classification", cfg=cfg
        ).screen(frame)
        assert report.family < 30
        assert any(f.suspect and f.feature == "copy" for f in report.findings)
        assert not any(
            f.feature.startswith("flag") and f.suspect for f in report.findings
        )
        left = [n for n in report.notes if "under any pairing" in n]
        assert len(left) == 1 and int(left[0].split()[0]) > 90

    def test_numbers_spell_classes_written_as_numbers_only(self):
        lookup = {"0.1": 0, "3": 1, "1e-05": 2, "-inf": 3, "x": 4}
        for series in (
            pandas.Series([0.1, 3.0, 1e-05, -numpy.inf, 0.2, 3.5] * 5),
            pandas.Series(numpy.array([0.1, 3.0, 0.2] * 5, dtype="float32")),
            pandas.Series([3, 4, -1] * 5),
            pandas.Series([3, 4, 9] * 5, dtype="uint8"),
        ):
            expected = (
                series.map(spelling.Spelling.write).map(lookup).fillna(-1)
            )
            found = spelling.Spelling(lookup=lookup).recode(series)
            assert numpy.array_equal(found, expected.to_numpy("int64"))

    @staticmethod
    def openml(identifier, target):
        """A cached OpenML table and its candidate columns, or a skip."""
        cache = pytest.importorskip("benchmarks.evidence.refusal.cache")
        if not cache.cached(identifier):
            pytest.skip(f"OpenML {identifier} is not cached")
        frame = cache.fetch(identifier)
        return frame, [c for c in frame.columns if c != target]

    @pytest.mark.parametrize(
        ("identifier", "target", "budget"),
        [
            # Internet-Advertisements (3,279 x 1,558) was predicted 5.18 s
            # against the 4.5 s share of 30 s; Bioresponse (3,751 x 1,776)
            # 62.6 s, now 8.4 s, inside the 9 s share of 60 s.
            (40978, "class", 30.0),
            (4134, "target", 60.0),
        ],
    )
    def test_a_wide_table_is_predicted_inside_its_share(
        self, identifier, target, budget
    ):
        frame, names = self.openml(identifier, target)
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=0)
        before = planning.Scope(
            frame=frame,
            target=target,
            task="classification",
            cfg=cfg,
            names=names,
            groups=None,
            block=None,
        ).foresee()
        assert before <= settings.Budget(seconds=budget).share()

    @pytest.mark.parametrize("seed", range(4))
    def test_the_shape_floor_is_below_every_prediction(self, seed):
        # `undercut` is what a caller that sees only the shape may assume the
        # scan predicts at least; it must hold whatever the columns hold.
        rng = numpy.random.default_rng(seed)
        rows = 300
        labels = rng.integers(0, 2 + seed, rows)
        frame = pandas.DataFrame(
            {
                "flag": rng.random(rows) < 0.01,
                "number": rng.normal(size=rows),
                "copy": labels + rng.normal(scale=0.01, size=rows),
                "word": rng.choice(["a", "b", "c"], rows),
                "gap": numpy.where(rng.random(rows) < 0.2, numpy.nan, 1.0),
                "y": labels,
            }
        )
        names = [c for c in frame.columns if c != "y"]
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=seed)
        found = planning.Scope(
            frame=frame,
            target="y",
            task="classification",
            cfg=cfg,
            names=names,
            groups=None,
            block=None,
        ).foresee()
        assert settings.Cost.undercut(len(names)) <= found
        assert settings.Cost.undercut(0) == settings.SCAN_SECONDS

    def test_the_shape_floor_holds_on_a_table_whose_columns_leave_the_family(
        self,
    ):
        # Internet-Advertisements: most columns leave the family (`pairing`)
        # and are never fitted, so a floor charging every column a fit's
        # WAY_SECONDS (3.61 s) is above the 2.72 s predicted.
        frame, names = self.openml(40978, "class")
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=0)
        found = planning.Scope(
            frame=frame,
            target="class",
            task="classification",
            cfg=cfg,
            names=names,
            groups=None,
            block=None,
        ).foresee()
        assert settings.Cost.undercut(len(names)) <= found
        assert found < settings.SCAN_SECONDS + len(names) * (
            settings.COLUMN_SECONDS + settings.WAY_SECONDS
        )
