"""The charter's uncertainty block: format 10 and hash compatibility."""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.assurance.charter import uncertainty
from scmle.contracts import errors
from scmle.pipeline.stages import packaging
from tests.unit.test_charter_contracts import CharterContracts
from tests.unit.test_charter_ingest import PINNED_HASH

# Hash and signature (key "k") of a charter that carries the block, pinned
# so that later optional fields cannot change them.
FORMAT_TEN_HASH = (
    "954f1d90af835bb03da74ccc4489dd927bfd87ef388e775a085c6793b73a0115"
)
FORMAT_TEN_SIGNATURE = (
    "da499ba7c75fc45c28858c28aba281d7cb5907fa0390199eb8c514facff3621c"
)


class TestCharterUncertainty:
    """The charter uncertainty tests."""

    @staticmethod
    def with_cap(size=5_000_000):
        return CharterContracts.make_charter(
            uncertainty=uncertainty.Uncertainty(limit=size)
        )

    def test_a_charter_without_the_block_keeps_its_hash_and_format(self):
        # Enforces docs/API_STABILITY.md:102.
        charter = CharterContracts.make_charter()
        assert charter.digest == PINNED_HASH
        assert "uncertainty" not in charter.encode()
        assert charter.edition == 2
        assert contracts.FORMAT_VERSION == 12

    def test_an_empty_block_is_an_empty_record_and_still_format_ten(self):
        charter = CharterContracts.make_charter(
            uncertainty=uncertainty.Uncertainty()
        )
        record = json.loads(json.dumps(charter.encode()))
        assert record["uncertainty"] == {}
        assert charter.edition == 10
        assert contracts.Charter.decode(record) == charter

    def test_the_block_changes_the_hash_round_trips_and_needs_format_ten(self):
        # Enforces docs/API_STABILITY.md:102.
        # Enforces website/src/pages/docs/api-stability.astro:54.
        charter = self.with_cap()
        assert charter.digest != PINNED_HASH
        assert charter.edition == 10
        record = json.loads(json.dumps(charter.encode()))
        assert record["uncertainty"] == {"limit": 5_000_000}
        assert contracts.Charter.decode(record) == charter

    def test_a_format_ten_charter_keeps_its_hash_and_signature(self):
        # Enforces docs/API_STABILITY.md:107.
        # Enforces website/src/pages/docs/api-stability.astro:50.
        # Enforces website/src/pages/docs/qualification.astro:67.
        charter = self.with_cap()
        assert charter.digest == FORMAT_TEN_HASH
        assert (
            sealing.File.envelope(charter, "k")["signature"]
            == FORMAT_TEN_SIGNATURE
        )

    def test_the_block_in_an_older_format_is_refused(self, tmp_path):
        # Enforces website/src/pages/docs/api-stability.astro:50.
        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(self.with_cap(), signing_key="k")
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 9
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="needs format 10"):
            sealing.File(path=path).read(signing_key="k")

    @pytest.mark.parametrize("bad", [0, -5, 1.5, True])
    def test_a_cap_must_be_a_positive_integer(self, bad):
        with pytest.raises((ValueError, TypeError)):
            uncertainty.Uncertainty(limit=bad)

    def test_unknown_fields_are_refused(self):
        with pytest.raises(ValueError, match="unknown"):
            uncertainty.Uncertainty.decode({"limit": 5, "x": 1})

    @staticmethod
    def stage_context(path):
        from types import SimpleNamespace

        return SimpleNamespace(
            services=SimpleNamespace(spec=SimpleNamespace(charter=path))
        )

    def test_the_stage_reads_the_cap_from_the_charter(self, tmp_path):
        from scmle.evaluation import cv_plus

        path = tmp_path / "charter.json"
        sealing.File(path=path).inscribe(self.with_cap(1234), signing_key="k")
        plain = tmp_path / "plain.json"
        sealing.File(path=plain).inscribe(
            CharterContracts.make_charter(), signing_key="k"
        )
        package = packaging.Packaging()

        assert package.allowance(self.stage_context(str(path))) == 1234
        assert (
            package.allowance(self.stage_context(str(plain)))
            == cv_plus.MAX_BYTES
        )
        assert package.allowance(self.stage_context(None)) == cv_plus.MAX_BYTES

    def test_slice_columns_round_trip_and_leave_a_cap_only_charter_alone(self):
        spec = uncertainty.Uncertainty(
            limit=5_000_000, slices=("grp", "region")
        )
        charter = CharterContracts.make_charter(uncertainty=spec)
        record = json.loads(json.dumps(charter.encode()))
        assert record["uncertainty"]["slices"] == ["grp", "region"]
        assert contracts.Charter.decode(record) == charter
        assert charter.digest != FORMAT_TEN_HASH
        assert "slices" not in self.with_cap().encode()["uncertainty"]
        assert self.with_cap().digest == FORMAT_TEN_HASH

    @pytest.mark.parametrize("bad", [("a", "a"), ("",), (" ",), ["a"]])
    def test_slice_columns_are_distinct_non_blank_names(self, bad):
        with pytest.raises((ValueError, TypeError)):
            uncertainty.Uncertainty(limit=None, slices=bad)

    def test_the_confirmation_coverage_flag_needs_format_eleven_and_round_trips(
        self,
    ):
        # Enforces docs/API_STABILITY.md:107.
        # Enforces website/src/pages/docs/api-stability.astro:55.
        spec = uncertainty.Uncertainty(limit=None, slices=(), confirmatory=True)
        charter = CharterContracts.make_charter(uncertainty=spec)
        assert charter.edition == 11
        record = json.loads(json.dumps(charter.encode()))
        assert record["uncertainty"] == {"confirmatory": True}
        assert contracts.Charter.decode(record) == charter
        assert (
            charter.digest
            != CharterContracts.make_charter(
                uncertainty=uncertainty.Uncertainty()
            ).digest
        )

    def test_without_the_flag_a_format_ten_charter_keeps_its_hash(self):
        # Enforces docs/API_STABILITY.md:107.
        # Enforces website/src/pages/docs/api-stability.astro:55.
        off = uncertainty.Uncertainty(
            limit=5_000_000, slices=(), confirmatory=False
        )
        charter = CharterContracts.make_charter(uncertainty=off)
        assert charter.edition == 10
        assert charter.digest == FORMAT_TEN_HASH
        assert "confirmatory" not in charter.encode()["uncertainty"]

    def test_the_flag_in_an_older_format_is_refused(self, tmp_path):
        path = tmp_path / "charter.json"
        on = CharterContracts.make_charter(
            uncertainty=uncertainty.Uncertainty(
                limit=None, slices=(), confirmatory=True
            )
        )
        sealing.File(path=path).inscribe(on, signing_key="k")
        wrapper = json.loads(path.read_text())
        wrapper["format"] = 10
        path.write_text(json.dumps(wrapper))
        with pytest.raises(errors.ConfigError, match="needs format 11"):
            sealing.File(path=path).read(signing_key="k")

    @pytest.mark.parametrize("bad", [1, "yes", None])
    def test_the_flag_must_be_a_bool(self, bad):
        with pytest.raises(ValueError):
            uncertainty.Uncertainty(limit=None, slices=(), confirmatory=bad)
