"""The charter's uncertainty block: format 10 and hash compatibility."""

import json

import pytest

from scmle.assurance.charter import contracts
from scmle.assurance.charter import sealing
from scmle.assurance.charter import uncertainty
from scmle.contracts import errors
from scmle.pipeline.stages import packaging
from tests.unit.test_charter_contracts import make_charter
from tests.unit.test_charter_ingest import PINNED_HASH

# Hash and signature (key "k") of a charter that carries the block, pinned
# so that later optional fields cannot change them.
FORMAT_TEN_HASH = (
    "954f1d90af835bb03da74ccc4489dd927bfd87ef388e775a085c6793b73a0115"
)
FORMAT_TEN_SIGNATURE = (
    "da499ba7c75fc45c28858c28aba281d7cb5907fa0390199eb8c514facff3621c"
)


def with_cap(size=5_000_000):
    return make_charter(uncertainty=uncertainty.Uncertainty(limit=size))


def test_a_charter_without_the_block_keeps_its_hash_and_format():
    # Enforces docs/API_STABILITY.md:102.
    charter = make_charter()
    assert charter.digest == PINNED_HASH
    assert "uncertainty" not in charter.encode()
    assert charter.edition == 2
    assert contracts.FORMAT_VERSION == 12


def test_an_empty_block_is_an_empty_record_and_still_format_ten():
    charter = make_charter(uncertainty=uncertainty.Uncertainty())
    record = json.loads(json.dumps(charter.encode()))
    assert record["uncertainty"] == {}
    assert charter.edition == 10
    assert contracts.Charter.decode(record) == charter


def test_the_block_changes_the_hash_round_trips_and_needs_format_ten():
    # Enforces docs/API_STABILITY.md:102.
    # Enforces website/src/pages/docs/api-stability.astro:54.
    charter = with_cap()
    assert charter.digest != PINNED_HASH
    assert charter.edition == 10
    record = json.loads(json.dumps(charter.encode()))
    assert record["uncertainty"] == {"limit": 5_000_000}
    assert contracts.Charter.decode(record) == charter


def test_a_format_ten_charter_keeps_its_hash_and_signature():
    # Enforces docs/API_STABILITY.md:107.
    # Enforces website/src/pages/docs/api-stability.astro:50.
    # Enforces website/src/pages/docs/qualification.astro:67.
    charter = with_cap()
    assert charter.digest == FORMAT_TEN_HASH
    assert (
        sealing.File.envelope(charter, "k")["signature"] == FORMAT_TEN_SIGNATURE
    )


def test_the_block_in_an_older_format_is_refused(tmp_path):
    # Enforces website/src/pages/docs/api-stability.astro:50.
    path = tmp_path / "charter.json"
    sealing.File(path=path).inscribe(with_cap(), signing_key="k")
    wrapper = json.loads(path.read_text())
    wrapper["format"] = 9
    path.write_text(json.dumps(wrapper))
    with pytest.raises(errors.ConfigError, match="needs format 10"):
        sealing.File(path=path).read(signing_key="k")


@pytest.mark.parametrize("bad", [0, -5, 1.5, True])
def test_a_cap_must_be_a_positive_integer(bad):
    with pytest.raises((ValueError, TypeError)):
        uncertainty.Uncertainty(limit=bad)


def test_unknown_fields_are_refused():
    with pytest.raises(ValueError, match="unknown"):
        uncertainty.Uncertainty.decode({"limit": 5, "x": 1})


def stage_context(path):
    from types import SimpleNamespace

    return SimpleNamespace(
        services=SimpleNamespace(spec=SimpleNamespace(charter=path))
    )


def test_the_stage_reads_the_cap_from_the_charter(tmp_path):
    from scmle.evaluation import cv_plus

    path = tmp_path / "charter.json"
    sealing.File(path=path).inscribe(with_cap(1234), signing_key="k")
    plain = tmp_path / "plain.json"
    sealing.File(path=plain).inscribe(make_charter(), signing_key="k")
    package = packaging.Packaging()

    assert package.allowance(stage_context(str(path))) == 1234
    assert package.allowance(stage_context(str(plain))) == cv_plus.MAX_BYTES
    assert package.allowance(stage_context(None)) == cv_plus.MAX_BYTES


def test_slice_columns_round_trip_and_leave_a_cap_only_charter_alone():
    spec = uncertainty.Uncertainty(limit=5_000_000, slices=("grp", "region"))
    charter = make_charter(uncertainty=spec)
    record = json.loads(json.dumps(charter.encode()))
    assert record["uncertainty"]["slices"] == ["grp", "region"]
    assert contracts.Charter.decode(record) == charter
    assert charter.digest != FORMAT_TEN_HASH
    assert "slices" not in with_cap().encode()["uncertainty"]
    assert with_cap().digest == FORMAT_TEN_HASH


@pytest.mark.parametrize("bad", [("a", "a"), ("",), (" ",), ["a"]])
def test_slice_columns_are_distinct_non_blank_names(bad):
    with pytest.raises((ValueError, TypeError)):
        uncertainty.Uncertainty(limit=None, slices=bad)


def test_the_confirmation_coverage_flag_needs_format_eleven_and_round_trips():
    # Enforces docs/API_STABILITY.md:107.
    # Enforces website/src/pages/docs/api-stability.astro:55.
    spec = uncertainty.Uncertainty(limit=None, slices=(), confirmatory=True)
    charter = make_charter(uncertainty=spec)
    assert charter.edition == 11
    record = json.loads(json.dumps(charter.encode()))
    assert record["uncertainty"] == {"confirmatory": True}
    assert contracts.Charter.decode(record) == charter
    assert (
        charter.digest
        != make_charter(uncertainty=uncertainty.Uncertainty()).digest
    )


def test_without_the_flag_a_format_ten_charter_keeps_its_hash():
    # Enforces docs/API_STABILITY.md:107.
    # Enforces website/src/pages/docs/api-stability.astro:55.
    off = uncertainty.Uncertainty(
        limit=5_000_000, slices=(), confirmatory=False
    )
    charter = make_charter(uncertainty=off)
    assert charter.edition == 10
    assert charter.digest == FORMAT_TEN_HASH
    assert "confirmatory" not in charter.encode()["uncertainty"]


def test_the_flag_in_an_older_format_is_refused(tmp_path):
    path = tmp_path / "charter.json"
    on = make_charter(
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
def test_the_flag_must_be_a_bool(bad):
    with pytest.raises(ValueError):
        uncertainty.Uncertainty(limit=None, slices=(), confirmatory=bad)
