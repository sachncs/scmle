"""Each planted leak is what its type says, for classes and for numbers."""

import numpy
import pandas
import pytest

from scmle.assurance.admissibility import plants


class TestPlants:
    """The plants tests."""

    @staticmethod
    def numbers(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.Series(rng.normal(size=rows) * 3 + 10, name="y")

    @staticmethod
    def classes(rows=400, seed=0, count=3):
        rng = numpy.random.default_rng(seed)
        return pandas.Series(
            rng.choice(["a", "b", "c"][:count], rows), name="y"
        )

    def test_number_plants_are_derived_from_the_target(self):
        target = self.numbers()
        assert (
            plants.Plants(seed=0, continuous=True)
            .plant(target, "leak_copy")
            .equals(target.astype(float))
        )
        assert (
            plants.Plants(seed=0, continuous=True)
            .plant(target, "leak_noisy_copy")
            .corr(target)
            > 0.99
        )
        assert (
            plants.Plants(seed=0, continuous=True)
            .plant(target, "leak_threshold")
            .corr(target)
            > 0.9
        )
        gated = plants.Plants(seed=0, continuous=True).plant(
            target, "leak_missing_for_class"
        )
        assert (target[gated.notna()] <= target.median()).all()
        rare = plants.Plants(seed=0, continuous=True).plant(
            target, "leak_rare_record"
        )
        assert (target[rare.notna()] >= target.quantile(0.9)).all()
        assert 0.05 < rare.notna().mean() < 0.15

    def test_class_plants_are_derived_from_the_target(self):
        target = self.classes()
        codes = pandas.Series(pandas.factorize(target)[0].astype(float))
        assert (
            plants.Plants(seed=0, continuous=False)
            .plant(target, "leak_copy")
            .equals(codes)
        )
        noisy = plants.Plants(seed=0, continuous=False).plant(
            target, "leak_noisy_copy"
        )
        moved = (noisy != target).mean()
        assert 0 < moved < 0.06
        assert set(noisy.unique()) <= set(target.unique())
        assert (
            plants.Plants(seed=0, continuous=False)
            .plant(target, "leak_threshold")
            .corr(codes)
            > 0.9
        )
        first = target == target.iloc[0]
        gated = plants.Plants(seed=0, continuous=False).plant(
            target, "leak_missing_for_class"
        )
        assert gated[first].isna().all() and gated[~first].notna().all()
        rare = plants.Plants(seed=0, continuous=False).plant(
            target, "leak_rare_record"
        )
        assert set(target[rare.notna()]) == {target.iloc[0]}
        assert 0.04 < rare.notna().mean() < 0.15

    def test_a_two_class_noisy_copy_moves_labels_to_the_other_class(self):
        # The label written again with errors spells the target's own labels,
        # so the screen's echo reads it as the target whatever the class order.
        target = self.classes(count=2)
        noisy = plants.Plants(seed=0, continuous=False).plant(
            target, "leak_noisy_copy"
        )
        changed = noisy != target
        assert changed.any()
        assert set(noisy.unique()) == {"a", "b"}
        assert (noisy[changed] != target[changed]).all()

    def test_plants_are_reproducible_and_seeded(self):
        target = self.numbers()
        one = plants.Plants(seed=3, continuous=True).plant(
            target, "leak_noisy_copy"
        )
        assert one.equals(
            plants.Plants(seed=3, continuous=True).plant(
                target, "leak_noisy_copy"
            )
        )
        assert not one.equals(
            plants.Plants(seed=4, continuous=True).plant(
                target, "leak_noisy_copy"
            )
        )

    def test_the_table_adds_one_column_per_type_and_keeps_the_rows(self):
        frame = pandas.DataFrame({"x": range(50), "y": self.numbers(50)})
        planted = plants.Plants(seed=0, continuous=True).table(frame, "y")
        assert list(planted.columns) == ["x", "y", *plants.DEFECTS]
        assert planted[["x", "y"]].equals(frame)

    def test_unknown_types_are_refused(self):
        with pytest.raises(KeyError):
            plants.Plants(seed=0, continuous=True).plant(
                self.numbers(), "leak_unknown"
            )

    def test_a_plant_never_takes_the_name_of_a_user_column(self):
        columns = ["y", "leak_copy", "leak_copy (1)", "leak_threshold"]
        labels = plants.Plants.names(columns)
        assert list(labels) == list(plants.DEFECTS)
        assert labels["leak_copy"] == "leak_copy (2)"
        assert labels["leak_threshold"] == "leak_threshold (1)"
        assert labels["leak_noisy_copy"] == "leak_noisy_copy"
        assert not set(labels.values()) & set(columns)
        assert len(set(labels.values())) == len(labels)

    def test_the_table_keeps_a_user_column_named_as_a_plant(self):
        frame = pandas.DataFrame({"y": self.numbers(20), "leak_copy": 0.0})
        planted = plants.Plants(seed=0, continuous=True).table(frame, "y")
        assert planted["leak_copy"].eq(0.0).all()
        assert planted["leak_copy (1)"].equals(frame["y"].astype(float))
        assert len(planted.columns) == 2 + len(plants.DEFECTS)

    def test_a_target_mean_holds_each_rows_own_outcome(self):
        target = self.numbers(20)
        mean = plants.Plants(seed=0, continuous=True).plant(
            target, "leak_target_mean"
        )
        first = target.iloc[: plants.LEVEL].mean()
        assert mean.iloc[: plants.LEVEL].tolist() == [first] * plants.LEVEL
        share = plants.Plants(seed=0, continuous=False).plant(
            self.classes(20), "leak_target_mean"
        )
        assert share.between(0, 1).all() and share.min() < share.max()

    def test_copies_repeat_a_share_of_the_rows_once(self):
        frame = pandas.DataFrame({"x": range(100), "y": self.numbers(100)})
        copied = plants.Plants(seed=0).copy(frame)
        assert len(copied) == 100 + round(100 * plants.COPIES)
        counts = copied["x"].value_counts()
        assert set(counts) == {1, 2} and (counts == 2).sum() == 30
        assert (*plants.DEFECTS, plants.DUPLICATES) == plants.KINDS
