"""Tests added to kill surviving mutants in the manifest, carve and pipeline.

Messages are compared whole: a mutant that wraps a message in extra
characters still contains the original as a substring.
"""

import dataclasses
from functools import partial

import numpy
import pandas
import pytest

from scmle.assurance.custody import carve
from scmle.assurance.custody import pipeline
from scmle.assurance.custody import sealed
import scmle.assurance.custody.manifest
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.contracts.tasks
from scmle.data.splitting import splitters
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_custody_manifest import CustodyManifest
from tests.unit.test_custody_pipeline import CustodyPipeline
from tests.unit.test_custody_pipeline import DATA_HASH

SETS = ["sets.exploration", "sets.confirmation", "sets.embargo", "sets.final"]


class TestCustodyMutantsData:
    """The custody mutants data tests."""

    @staticmethod
    def message(call):
        with pytest.raises((ValueError, errors.ArtifactError)) as caught:
            call()
        return str(caught.value)

    @staticmethod
    def nested(field, value):
        """`make` keyword arguments that set one field, nested or not."""
        if "." not in field:
            return {field: value}
        group, leaf = field.split(".")
        return {group: {leaf: value}}

    @pytest.mark.parametrize(
        "field", ["strategy", "digests.charter", "digests.data"]
    )
    def test_an_empty_text_field_is_named_in_the_error(self, field):
        assert self.message(
            lambda: CustodyManifest.make(**self.nested(field, " "))
        ) == (f"{field} must not be empty")

    @pytest.mark.parametrize("field", ["seed", "embargo"])
    def test_a_bad_count_is_named_in_the_error(self, field):
        assert self.message(lambda: CustodyManifest.make(**{field: -1})) == (
            f"{field} must be non-negative"
        )
        assert self.message(lambda: CustodyManifest.make(**{field: True})) == (
            f"{field} must be an integer"
        )

    @pytest.mark.parametrize(
        "field", [*SETS, "folds", "isolation", "notes", "roots"]
    )
    def test_a_list_instead_of_a_tuple_is_named_in_the_error(self, field):
        assert self.message(
            lambda: CustodyManifest.make(**self.nested(field, []))
        ) == (f"{field} must be a tuple")

    @pytest.mark.parametrize("field", SETS)
    def test_non_integer_ids_are_refused_by_name(self, field):
        for bad in ((1.5,), (True,), ("a",)):
            assert self.message(
                partial(CustodyManifest.make, **self.nested(field, bad))
            ) == (f"{field} must hold integers")

    @pytest.mark.parametrize("field", SETS)
    def test_a_repeated_row_is_named_by_its_set(self, field):
        assert self.message(
            lambda: CustodyManifest.make(**self.nested(field, (9, 9)))
        ) == (f"{field} repeats a row")

    def test_an_overlap_is_named_by_the_later_set(self):
        assert self.message(
            lambda: CustodyManifest.make(sets={"confirmation": (3, 4)})
        ) == ("sets.confirmation overlap another set")
        assert self.message(
            lambda: CustodyManifest.make(sets={"embargo": (0,)})
        ) == ("sets.embargo overlap another set")
        assert self.message(
            lambda: CustodyManifest.make(sets={"final": (1,)})
        ) == ("sets.final overlap another set")

    def test_scope_error_lists_the_allowed_scopes(self):
        assert self.message(lambda: CustodyManifest.make(scope="x")) == (
            f"scope must be one of {scmle.assurance.custody.manifest.SCOPES}"
        )

    def test_verify_rows_messages_are_exact(self):
        frame = pandas.DataFrame({"a": [float(i) for i in range(8)]})
        assert self.message(lambda: CustodyManifest.make().verify(frame)) == (
            "manifest holds no row content roots"
        )

    def test_hash_and_version_errors_are_exact_and_a_missing_hash_is_an_error(
        self,
    ):
        record = CustodyManifest.make().encode()
        record["strategy"] = "other"
        assert self.message(
            lambda: scmle.assurance.custody.manifest.Manifest.decode(record)
        ) == ("split manifest hash mismatch: the manifest was edited")
        del record["sha256"]
        assert self.message(
            lambda: scmle.assurance.custody.manifest.Manifest.decode(record)
        ) == ("split manifest hash mismatch: the manifest was edited")
        assert self.message(
            lambda: scmle.assurance.custody.manifest.Manifest.decode({})
        ) == ("unsupported split manifest version")

    def test_a_v1_record_is_refused_as_an_unsupported_version(self):
        v1 = splitters.Manifest(
            strategy="random",
            seed=3,
            training=(0, 1),
            test=(2,),
            folds=(((0,), (1,)),),
        )
        assert self.message(
            lambda: scmle.assurance.custody.manifest.Manifest.decode(
                v1.encode()
            )
        ) == ("unsupported split manifest version")

    def test_a_manifest_without_roots_loads_with_empty_roots(self):
        record = CustodyManifest.make().encode()
        assert "roots" not in record
        assert scmle.assurance.custody.manifest.Manifest.decode(
            record
        ).roots == (())

    def test_pairs_of_a_root_are_stored_as_tuples_after_a_round_trip(self):
        manifest = CustodyManifest.make(roots=(("exploration", "a" * 64),))
        loaded = scmle.assurance.custody.manifest.Manifest.decode(
            manifest.encode()
        )
        assert loaded.roots == (("exploration", "a" * 64),)
        assert loaded == manifest

    # carve ---------------------------------------------------------------------

    def test_pick_units_takes_the_target_and_never_every_unit(self):
        rng = numpy.random.default_rng(0)
        units = numpy.arange(10)
        strata = numpy.zeros(10, dtype=str)
        assert carve.Units(labels=units).pick(strata, 0.3, rng).sum() == 3
        assert carve.Units(labels=units).pick(strata, 0.5, rng).sum() == 5
        assert carve.Units(labels=units).pick(strata, 1.0, rng).sum() == 9

    def test_pick_blocks_sizes_and_cap_are_exact(self):
        times = numpy.arange(40)
        rng = numpy.random.default_rng(1)
        mask, order = carve.Times(values=times).choose(0.5, 0, rng)
        assert mask.sum() == 20 and list(order) == list(range(40))
        mask, ignored = carve.Times(values=times).choose(
            0.425, 0, numpy.random.default_rng(2)
        )
        assert mask.sum() == 18
        mask, ignored = carve.Times(values=times).choose(
            1.0, 0, numpy.random.default_rng(3)
        )
        assert mask.sum() == 38
        mask, ignored = carve.Times(values=numpy.arange(100)).choose(
            0.3, 3, numpy.random.default_rng(4)
        )
        assert mask.sum() == 36

    def test_pick_blocks_has_a_block_of_at_least_one_row(self):
        mask, order = carve.Times(values=numpy.array([])).choose(
            0.3, 0, numpy.random.default_rng(0)
        )
        assert len(mask) == 0 and len(order) == 0
        mask, ignored = carve.Times(values=numpy.arange(10)).choose(
            0.3, 0, numpy.random.default_rng(0)
        )
        assert mask.sum() == 3

    def test_pick_blocks_orders_ties_by_position(self):
        times = numpy.array([5, 5, 5, 5, 1, 1, 1, 1] * 4)
        ignored, order = carve.Times(values=times).choose(
            0.3, 0, numpy.random.default_rng(0)
        )
        assert list(order) == [
            int(i) for i in numpy.argsort(times, kind="stable")
        ]

    def test_a_unit_split_between_c_and_the_rest_leaves_c_entirely(self):
        in_c = numpy.array([True, False, True, True])
        units = numpy.array([0, 0, 2, 2])
        assert carve.Units(labels=units).enclose(in_c).tolist() == [
            False,
            False,
            True,
            True,
        ]

    def test_embargo_mask_window_is_exactly_rows_on_each_side(self):
        in_c = numpy.zeros(11, dtype=bool)
        in_c[5] = True
        order = numpy.arange(11)
        one = carve.Times.quarantine(in_c, order, 1)
        two = carve.Times.quarantine(in_c, order, 2)
        assert numpy.flatnonzero(one).tolist() == [4, 6]
        assert numpy.flatnonzero(two).tolist() == [3, 4, 6, 7]
        assert not carve.Times.quarantine(in_c, order, 0).any()

    def test_acf_embargo_boundaries(self):
        alternating = numpy.array([1.0, -1.0] * 4)
        assert carve.Dependence(values=alternating).embargo() == 2
        assert (
            carve.Dependence(
                values=numpy.array([1.0, -1.0] * 3 + [1.0])
            ).embargo()
            == 0
        )
        flip = numpy.array([1.0, -1.0] * 20)
        assert carve.Dependence(values=flip).embargo(limit=1000) == 20
        assert (
            carve.Dependence(values=numpy.array([1.0, -1.0] * 2200)).embargo(
                limit=5000
            )
            == 1000
        )

    def test_carve_defaults_and_input_messages(self):
        ids = numpy.arange(40)
        folds = [(numpy.arange(20), numpy.arange(20, 40))]
        result = carve.Carve.divide(
            ids,
            folds,
            fraction=0.3,
            seed=1,
            charter="c",
            data="d",
            times=numpy.arange(40),
        )
        assert len(result.embargo) == 0
        for name in ("labels", "groups", "times", "duplicates"):
            with pytest.raises(ValueError) as caught:
                carve.Carve.divide(
                    ids,
                    folds,
                    fraction=0.3,
                    seed=1,
                    charter="c",
                    data="d",
                    **{name: numpy.arange(3)},
                )
            assert str(caught.value) == (
                f"{name} must have one entry per development row"
            )

    def test_string_labels_stratify_and_two_units_can_still_be_split(self):
        ids = numpy.arange(40)
        folds = [(numpy.arange(1, 40, 2), numpy.arange(0, 40, 2))]
        labels = numpy.array(["a", "b"] * 20)
        result = carve.Carve.divide(
            ids,
            folds,
            fraction=0.3,
            seed=1,
            charter="c",
            data="d",
            labels=labels,
        )
        assert len(result.confirmation) > 0
        groups = numpy.repeat([0, 1], 20)
        two = carve.Carve.divide(
            ids,
            folds,
            fraction=0.5,
            seed=1,
            charter="c",
            data="d",
            groups=groups,
        )
        assert len(two.confirmation) == 20 and len(two.exploration) == 20

    def test_an_empty_draw_is_reported_with_its_exact_note(self):
        ids = numpy.arange(40)
        folds = [(numpy.arange(20), numpy.arange(20, 40))]
        result = carve.Carve.divide(
            ids, folds, fraction=0.01, seed=1, charter="c", data="d"
        )
        assert len(result.confirmation) == 0
        assert result.notes == (
            "no confirmation set carved: too few units to separate",
        )

    def test_a_validation_fold_left_empty_is_refused_in_full(self):
        with pytest.raises(errors.ConfigError) as caught:
            carve.Carve.restrict(
                [(numpy.array([0, 1]), numpy.array([2, 3]))],
                numpy.arange(4),
                numpy.array([0, 1]),
            )
        assert str(caught.value) == (
            "carving the confirmation set left a validation fold empty"
        )

    # pipeline ------------------------------------------------------------------

    def test_minority_rows_counts_the_smaller_class_share(self):
        labels = numpy.array([0] * 8 + [1] * 2)
        ids = numpy.arange(10)
        rows = pipeline.Development(
            ids=ids,
            folds=[],
            labels=labels,
            groups=None,
            times=None,
            copies=ids,
        )
        assert rows.scarce(0.5) == 1
        assert rows.scarce(0.25) == 0
        assert dataclasses.replace(rows, labels=None).scarce(0.5) is None
        other = numpy.array([0] * 6 + [1] * 4)
        assert dataclasses.replace(rows, labels=other).scarce(0.5) == 2

    def test_an_infeasible_set_reports_the_reason_in_the_manifest_notes(self):
        frame = CustodyPipeline.make_frame(rows=120)
        ran = CustodyPipeline.run(frame)
        assert ran.outcome.manifest.notes == (
            "24 confirmation rows is below the 30 needed for a normal approximation",
        )
        ran.vault.close()

    def test_the_view_and_split_carry_what_the_manifest_says(self):
        frame = CustodyPipeline.make_frame()
        ran = CustodyPipeline.run(frame)
        outcome, original = ran.outcome, ran.original
        manifest, view, split = outcome.manifest, outcome.view, outcome.split
        assert split.manifest.strategy == original.manifest.strategy
        assert split.manifest.seed == original.manifest.seed
        assert split.manifest.test == original.manifest.test
        assert split.manifest.notes == manifest.notes
        assert split.test is original.test
        assert isinstance(split.features.index, pandas.RangeIndex)
        assert isinstance(split.target.index, pandas.RangeIndex)
        assert list(split.features.columns) == ["x", "z"]
        assert isinstance(split.target, pandas.Series)
        assert view.target.equals(split.target)
        assert view.folds == manifest.folds
        assert view.digest == manifest.sha256
        ran.vault.close()

    def test_sealed_rows_have_a_fresh_index_and_their_own_labels(self):
        frame = CustodyPipeline.make_frame()
        ran = CustodyPipeline.run(frame)
        held = ran.vault.sets["C"]
        held.commit("c", "l")
        features, target = held.open(
            held.mint(), "test", claims="c", ledger="l"
        )
        assert isinstance(features.index, pandas.RangeIndex)
        assert isinstance(target.index, pandas.RangeIndex)
        assert list(features.columns) == ["x", "z"]
        ids = list(held.ids)
        assert numpy.allclose(
            target.to_numpy(), frame["y"].iloc[ids].to_numpy()
        )
        ran.vault.close()

    def test_a_time_column_does_not_make_a_stratified_split_temporal(self):
        frame = CustodyPipeline.make_frame()
        frame["t"] = numpy.arange(len(frame))
        spec = CustodyPipeline.make_spec(time="t")
        ran = CustodyPipeline.run(frame, spec=spec)
        assert not any(
            "time blocks" in note for note in ran.outcome.manifest.notes
        )
        ran.vault.close()

    def test_copies_of_a_record_land_on_one_side(self):
        frame = CustodyPipeline.make_frame(rows=1000)
        frame.loc[500:549, ["x", "z", "y"]] = frame.loc[
            0:49, ["x", "z", "y"]
        ].to_numpy()
        ran = CustodyPipeline.run(frame)
        manifest = ran.outcome.manifest
        c = set(manifest.sets.confirmation)
        x = set(manifest.sets.exploration)
        for i in range(50):
            pair = {i, 500 + i}
            assert pair <= c | set(manifest.sets.final) | x
            assert not (pair & c and pair & x)
        ran.vault.close()

    def test_a_missing_class_in_c_means_no_confirmation_set(self):
        frame = CustodyPipeline.make_frame(rows=1600)
        frame["g"] = numpy.arange(len(frame)) // 100
        frame["y"] = 0
        frame.loc[frame["g"] == 3, "y"] = 1
        spec = CustodyPipeline.make_spec(group="g")
        split = splitters.Splitter(
            spec, scmle.contracts.tasks.Task.BINARY
        ).split(frame)
        vault = sealed.Vault(sealed.Journal(), process=False)
        outcome = pipeline.Sealing(
            charter=CharterContracts.make_charter(effect=0.3, quota=5),
            split=split,
            frame=frame,
            spec=spec,
            task=scmle.contracts.tasks.Task.BINARY,
            digest=DATA_HASH,
            vault=vault,
        ).sequester()
        if not outcome.manifest.sets.confirmation:
            assert any("not carved" in n for n in outcome.manifest.notes)
        else:
            labels = frame["y"].to_numpy()
            in_c = set(labels[list(outcome.manifest.sets.confirmation)])
            in_x = set(labels[list(outcome.manifest.sets.exploration)])
            assert in_x <= in_c

    def test_a_classification_target_is_measured_through_its_codes(self):
        rng = numpy.random.default_rng(0)
        runs = numpy.repeat(rng.integers(0, 2, size=60), 25)
        frame = pandas.DataFrame(
            {"t": numpy.arange(len(runs)), "x": rng.normal(size=len(runs))}
        )
        frame["y"] = numpy.where(runs == 1, "yes", "no")
        dev = numpy.arange(len(frame))
        data = tasks.Dataset(uri="m", target="y", time="t")
        rows = pipeline.Development(
            ids=dev,
            folds=[],
            labels=None,
            groups=None,
            times=frame["t"].to_numpy(),
            copies=dev,
        )
        binary = scmle.contracts.tasks.Task.BINARY
        assert rows.gap(frame, data, binary) > 5
        assert (
            dataclasses.replace(rows, times=None).gap(frame, data, binary) == 0
        )

    def test_a_text_target_in_a_regression_gives_no_measured_embargo(self):
        frame = pandas.DataFrame(
            {
                "t": numpy.arange(40),
                "y": ["a", "b"] * 20,
                "x": numpy.arange(40.0),
            }
        )
        data = tasks.Dataset(uri="m", target="y", time="t")
        ids = numpy.arange(40)
        rows = pipeline.Development(
            ids=ids,
            folds=[],
            labels=None,
            groups=None,
            times=frame["t"].to_numpy(),
            copies=ids,
        )
        got = rows.gap(frame, data, tasks.Task.REGRESSION)
        assert got == 0
