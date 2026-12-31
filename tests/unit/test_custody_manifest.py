"""Split manifest v2: full hash, round trip, corruption and v1 reading."""

import dataclasses
import json

import pandas
import pytest

from scmle.assurance.custody import merkle
import scmle.assurance.custody.manifest
from scmle.contracts import errors
from scmle.data.splitting import splitters

DIGESTS = {"charter": "a" * 64, "data": "b" * 64}
SETS = {
    "exploration": (0, 1, 2, 3),
    "confirmation": (4, 5),
    "embargo": (),
    "final": (6, 7),
}


class CustodyManifest:
    """Fixtures and helpers the custody manifest tests share."""

    @staticmethod
    def make(digests=None, sets=None, **overrides):
        """A manifest; `digests` and `sets` override single nested fields."""
        values = {
            "strategy": "stratified",
            "seed": 1,
            "embargo": 0,
            "digests": scmle.assurance.custody.manifest.Digests(
                **{**DIGESTS, **(digests or {})}
            ),
            "sets": scmle.assurance.custody.manifest.Sets(
                **{**SETS, **(sets or {})}
            ),
            "folds": (((0, 1), (2, 3)), ((2, 3), (0, 1))),
            "isolation": (
                ("C", "vault process"),
                ("final_test", "vault process"),
            ),
            "scope": "confirmatory",
            "notes": ("note",),
        }
        values.update(overrides)
        return scmle.assurance.custody.manifest.Manifest(**values)


class TestCustodyManifest:
    """The custody manifest tests."""

    def test_hash_is_a_full_sha256_and_deterministic(self):
        assert len(CustodyManifest.make().sha256) == 64
        assert CustodyManifest.make().sha256 == CustodyManifest.make().sha256

    @pytest.mark.parametrize(
        "change",
        [
            {"seed": 2},
            {"embargo": 3},
            {"digests": {"charter": "c" * 64}},
            {"digests": {"data": "d" * 64}},
            {"sets": {"exploration": (0, 1, 2)}},
            {"sets": {"confirmation": (4,)}},
            {"sets": {"final": (6,)}},
            {"folds": (((0, 1), (2, 3)),)},
            {"scope": "exploratory_unconfirmed"},
            {"isolation": (("C", "in-process protocol"),)},
        ],
    )
    def test_every_field_changes_the_hash(self, change):
        assert (
            CustodyManifest.make(**change).sha256
            != CustodyManifest.make().sha256
        )

    def test_round_trip_through_json(self):
        manifest = CustodyManifest.make()
        record = json.loads(json.dumps(manifest.encode()))
        assert record["manifest_version"] == 2
        assert (
            scmle.assurance.custody.manifest.Manifest.decode(record) == manifest
        )

    def test_corrupting_any_id_fails_the_hash_check(self):
        record = CustodyManifest.make().encode()
        record["sets"]["confirmation"][0] = 99
        with pytest.raises(errors.ArtifactError, match="hash"):
            scmle.assurance.custody.manifest.Manifest.decode(record)

    def test_overlapping_sets_are_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            CustodyManifest.make(sets={"confirmation": (3, 4)})
        with pytest.raises(ValueError, match="overlap"):
            CustodyManifest.make(sets={"final": (0,)})
        with pytest.raises(ValueError, match="overlap"):
            CustodyManifest.make(sets={"embargo": (5,)})

    def test_unknown_version_is_refused(self):
        record = CustodyManifest.make().encode()
        record["manifest_version"] = 3
        with pytest.raises(errors.ArtifactError, match="version"):
            scmle.assurance.custody.manifest.Manifest.decode(record)

    def test_unknown_field_is_refused(self):
        record = CustodyManifest.make().encode()
        record["extra"] = 1
        with pytest.raises((errors.ArtifactError, ValueError)):
            scmle.assurance.custody.manifest.Manifest.decode(record)

    def test_v1_manifest_is_refused(self):
        v1 = splitters.Manifest(
            strategy="random",
            seed=3,
            training=(0, 1, 2),
            test=(3,),
            folds=(((0, 1), (2,)),),
            notes=("n",),
        )
        with pytest.raises(errors.ArtifactError, match="version"):
            scmle.assurance.custody.manifest.Manifest.decode(
                json.loads(json.dumps(v1.encode()))
            )

    def test_manifest_is_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            CustodyManifest.make().seed = 5

    def test_scope_is_a_closed_set(self):
        with pytest.raises(ValueError, match="scope"):
            CustodyManifest.make(scope="whatever")

    @staticmethod
    def table():
        return pandas.DataFrame(
            {"a": [float(i) for i in range(8)], "y": [0, 1] * 4}
        )

    @staticmethod
    def rooted(frame=None):
        frame = TestCustodyManifest.table() if frame is None else frame
        manifest = CustodyManifest.make()
        roots = tuple(
            (name, merkle.Tree(frame=frame).root(members))
            for name, members in manifest.rowids().items()
        )
        return CustodyManifest.make(roots=roots)

    def test_a_manifest_without_roots_keeps_its_hash_and_body(self):
        assert "roots" not in CustodyManifest.make().body()
        assert (
            CustodyManifest.make().sha256
            == CustodyManifest.make(roots=()).sha256
        )

    def test_the_roots_are_hashed_and_round_trip(self):
        manifest = self.rooted()
        assert manifest.sha256 != CustodyManifest.make().sha256
        record = json.loads(json.dumps(manifest.encode()))
        assert (
            scmle.assurance.custody.manifest.Manifest.decode(record) == manifest
        )
        record["roots"][0][1] = "0" * 64
        with pytest.raises(errors.ArtifactError, match="hash"):
            scmle.assurance.custody.manifest.Manifest.decode(record)

    def test_verify_rows_passes_on_the_original_rows(self):
        self.rooted().verify(self.table())

    @pytest.mark.parametrize(
        ("row", "name"), [(1, "exploration"), (4, "confirmation")]
    )
    def test_a_changed_value_inside_a_row_is_caught_though_ids_are_equal(
        self, row, name
    ):
        manifest = self.rooted()
        edited = self.table()
        edited.loc[row, "a"] += 0.001
        assert manifest.sha256 == self.rooted().sha256
        with pytest.raises(errors.ArtifactError, match=name):
            manifest.verify(edited)

    def test_a_change_in_the_embargo_rows_is_not_covered(self):
        # Embargo rows belong to no set and carry no root: stated limit.
        manifest = CustodyManifest.make(
            sets={"embargo": (), "confirmation": (4, 5)}
        )
        assert "embargo" not in manifest.rowids()

    def test_verify_rows_refuses_a_manifest_with_no_roots(self):
        with pytest.raises(errors.ArtifactError, match="no row content"):
            CustodyManifest.make().verify(self.table())
