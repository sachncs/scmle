"""Stage products: what is kept, what is derived again, and what is refused."""

import dataclasses
import types

import pytest

from scmle.contracts import errors
from scmle.contracts import experiments
from scmle.contracts import signing
from scmle.pipeline import products
from scmle.pipeline.stages import ingestion
from scmle.pipeline.stages import training

KEY = "a test signing key that is long enough"


@dataclasses.dataclass(frozen=True)
class Profiled(products.Derived):
    seconds: float
    rows: int

    def summary(self):
        return {"profile": [{"rows": self.rows, "fit_seconds": self.seconds}]}


class TestProducts:
    """The products tests."""

    @pytest.fixture
    def keyed(self, monkeypatch):
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)

    @staticmethod
    def search():
        return training.Search(
            trials=[{"trial_id": "trial_001"}],
            outcomes=[],
            counter=1,
            skipped=[{"work": "tuning", "reason": "late"}],
        )

    def test_a_kept_product_loads_back_equal_and_applies_only_to_a_run(
        self, keyed, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        made = self.search()
        digest = made.save(path)
        loaded = training.Search.load(path, digest)
        assert loaded == made
        with pytest.raises(errors.KindError, match="run's board"):
            loaded.apply(types.SimpleNamespace(made={}))

    def test_an_unsigned_product_is_never_unpickled(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)
        path = tmp_path / "04-trainstage.product"

        @dataclasses.dataclass(frozen=True)
        class Opaque(products.Kept):
            """A kept product with no JSON form (`record` is None)."""

            value: list

        digest = Opaque([1]).save(path)
        assert isinstance(digest, str)
        assert Opaque.load(path, digest) is None
        # A search has a JSON form: unsigned, it is written as JSON and rebuilt
        # from it, never unpickled.
        made = training.Search(
            trials=[
                experiments.Trial("trial_001", "m", experiments.Termination.OK)
            ],
            outcomes=[],
            counter=1,
            skipped=[],
        )
        digest = made.save(path)
        assert path.read_bytes().startswith(products.JSON)
        # an unset score is NaN, which never equals itself: compare the text
        assert training.Search.load(path, digest).text() == made.text()

    def test_a_product_whose_digest_or_kind_differs_is_not_loaded(
        self, keyed, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        digest = self.search().save(path)
        assert training.Search.load(path, "0" * 64) is None
        assert training.Search.load(tmp_path / "missing", digest) is None

        @dataclasses.dataclass(frozen=True)
        class Other(products.Kept):
            trials: list
            outcomes: list
            trial_counter: int
            skipped: list

        assert Other.load(path, digest) is None

    def test_an_unpicklable_product_has_no_digest_and_leaves_no_file(
        self, keyed, tmp_path
    ):
        path = tmp_path / "04-trainstage.product"
        self.search().save(path)
        made = training.Search(
            trials=[lambda: None], outcomes=[], counter=0, skipped=[]
        )
        assert made.save(path) is None
        assert not path.exists()

    def test_a_derived_product_is_digested_by_its_identity_and_never_loaded(
        self,
        tmp_path,
    ):
        def intake(seconds, data="d1"):
            return ingestion.Intake(
                frame=None,
                manifest=types.SimpleNamespace(
                    digests={"data": data, "schema": "s"}
                ),
                notes=[],
                read=seconds,
                stream=None,
            )

        path = tmp_path / "00-ingeststage.product"
        first = intake(0.1).save(path)
        assert first == intake(9.0).save(path)
        assert first != intake(0.1, "d2").save(path)
        assert not path.exists()
        assert ingestion.Intake.load(path, first) is None

    def test_a_derived_digest_leaves_out_measured_durations(self, tmp_path):
        path = tmp_path / "02-profilestage.product"
        assert Profiled(0.1, 3).save(path) == Profiled(0.2, 3).save(path)
        assert Profiled(0.1, 3).save(path) != Profiled(0.1, 4).save(path)
