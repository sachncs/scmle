"""The charter's ingest block: format 7 and hash compatibility."""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import ingest
from scmle.assurance.charter import sealing
from scmle.contracts import errors
from tests.unit.test_charter_contracts import CharterContracts

# Hash of make_charter() with no new field, pinned so that adding the
# ingest block can never change the hash or signature of an older charter.
PINNED_HASH = "9fedfb8e6f63106c9f7d709b59d2d095044b366543377a1ec90493b8153d7270"


# Hash and signature (key "k") of an ingest charter written under format 7,
# before the entity block existed; both must survive the block.
FORMAT_SEVEN_HASH = (
    "3b85c981a0607b6632353e6288a64cd332b0380f6829b35eeceaa117f4c14809"
)
FORMAT_SEVEN_SIGNATURE = (
    "61e54a965123f980f44dc455bede71adc1103b7b984c3eb2ed6f240028186bac"
)


class TestCharterIngest:
    """The charter ingest tests."""

    def test_a_charter_without_the_block_keeps_its_hash_and_format(self):
        charter = CharterContracts.make_charter()
        assert charter.digest == PINNED_HASH
        assert "ingest" not in charter.encode()
        assert charter.edition == 2
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record).digest == PINNED_HASH

    def test_a_signed_older_charter_still_verifies(self, tmp_path):
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(
            CharterContracts.make_charter(), signing_key="k"
        )
        assert sealing.File(path=path).read(signing_key="k").signed

    def test_the_block_changes_the_hash_round_trips_and_needs_format_seven(
        self,
    ):
        charter = CharterContracts.make_charter(
            ingest=ingest.Ingestion(features=50, lag=1.0)
        )
        assert charter.digest != PINNED_HASH
        assert charter.edition == 7
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter

    def test_the_block_in_an_older_format_is_refused(self, tmp_path):
        charter = CharterContracts.make_charter(ingest=ingest.Ingestion())
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(charter, signing_key="k")
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 6
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="ingest"):
            sealing.File(path=path).read(signing_key="k")

    @pytest.mark.parametrize(
        "bad",
        [
            {"features": 0},
            {"windows": ()},
            {"windows": (7.0, 7.0)},
            {"windows": (-1.0,)},
            {"lag": -1.0},
            {"reconciliation": -0.1},
            {"seconds": -1.0},
        ],
    )
    def test_invalid_blocks_are_refused(self, bad):
        with pytest.raises(ValueError):
            ingest.Ingestion(**bad)

    def test_a_negative_key_tolerance_is_refused(self):
        with pytest.raises(ValueError, match="link"):
            ingest.Tolerances(link=-0.1)

    @staticmethod
    def entity_block():
        return ingest.Entity(
            fields=(
                ingest.Attribute(name="name"),
                ingest.Attribute(name="email", fuzzy=False),
            ),
            passes=(
                ingest.Pass(field="email"),
                ingest.Pass(field="name", kind="soundex"),
            ),
        )

    def test_a_format_seven_ingest_charter_keeps_hash_and_signature(self):
        # Enforces docs/API_STABILITY.md:88.
        charter = CharterContracts.make_charter(
            ingest=ingest.Ingestion(features=50, lag=1.0)
        )
        assert charter.digest == FORMAT_SEVEN_HASH
        assert charter.edition == 7
        assert "entity" not in charter.encode()["ingest"]
        assert (
            sealing.File.envelope(charter, "k")["signature"]
            == FORMAT_SEVEN_SIGNATURE
        )

    def test_the_entity_block_needs_format_eight_and_round_trips(self):
        # Enforces docs/API_STABILITY.md:88.
        # Enforces website/src/pages/docs/api-stability.astro:52.
        spec = ingest.Ingestion(
            features=50, lag=1.0, entity=self.entity_block()
        )
        charter = CharterContracts.make_charter(ingest=spec)
        assert charter.edition == 8
        assert charter.digest != FORMAT_SEVEN_HASH
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter

    def test_the_entity_block_in_format_seven_is_refused(self, tmp_path):
        charter = CharterContracts.make_charter(
            ingest=ingest.Ingestion(entity=self.entity_block())
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(charter, signing_key="k")
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 7
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="entity"):
            sealing.File(path=path).read(signing_key="k")

    @pytest.mark.parametrize(
        "build",
        [
            lambda: ingest.Entity(fields=(), passes=(ingest.Pass(field="a"),)),
            lambda: ingest.Entity(
                fields=(ingest.Attribute(name="a"),), passes=()
            ),
            lambda: ingest.Entity(
                fields=(ingest.Attribute(name="a"),),
                passes=(ingest.Pass(field="a"),),
                column="",
            ),
            lambda: ingest.Entity(
                fields=(ingest.Attribute(name="a"), ingest.Attribute(name="a")),
                passes=(ingest.Pass(field="a"),),
            ),
            lambda: ingest.Pass(field="a", kind="metaphone"),
        ],
    )
    def test_an_invalid_entity_block_is_refused(self, build):
        with pytest.raises(ValueError):
            build()

    @staticmethod
    def reconcile_block():
        return ingest.Expectation(
            tables=(
                ingest.Totals(
                    view="orders",
                    rows=100,
                    sums=(ingest.Total(column="amount", total=5000.0),),
                    column="order_id",
                    checksum="ab" * 32,
                ),
            )
        )

    def test_the_reconcile_block_needs_format_eight_and_round_trips(self):
        # Enforces docs/API_STABILITY.md:88.
        # Enforces website/src/pages/docs/api-stability.astro:52.
        spec = ingest.Ingestion(reconcile=self.reconcile_block())
        charter = CharterContracts.make_charter(ingest=spec)
        assert charter.edition == 8
        assert charter.digest != FORMAT_SEVEN_HASH
        record = json.loads(json.dumps(charter.encode()))
        assert contracts.Charter.decode(record) == charter
        plain = CharterContracts.make_charter(
            ingest=ingest.Ingestion(features=50, lag=1.0)
        )
        assert "reconcile" not in plain.encode()["ingest"]
        assert plain.digest == FORMAT_SEVEN_HASH

    def test_the_reconcile_block_in_format_seven_is_refused(self, tmp_path):
        charter = CharterContracts.make_charter(
            ingest=ingest.Ingestion(reconcile=self.reconcile_block())
        )
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(charter, signing_key="k")
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 7
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="reconcile"):
            sealing.File(path=path).read(signing_key="k")

    @pytest.mark.parametrize(
        "build",
        [
            lambda: ingest.Expectation(tables=()),
            lambda: ingest.Totals(view="t"),
            lambda: ingest.Totals(view="t", rows=-1),
            lambda: ingest.Totals(view="t", column="k"),
            lambda: ingest.Totals(view="t", checksum="ab" * 32),
            lambda: ingest.Totals(view="t", column="k", checksum="zz"),
            lambda: ingest.Total(column="a", total=float("nan")),
            lambda: ingest.Expectation(
                tables=(
                    ingest.Totals(view="t", rows=1),
                    ingest.Totals(view="t", rows=2),
                )
            ),
        ],
    )
    def test_an_invalid_reconcile_block_is_refused(self, build):
        with pytest.raises(ValueError):
            build()
