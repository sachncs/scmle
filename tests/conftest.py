"""Shared fixtures."""

import logging
import pathlib
import sys

import numpy
import pandas
import pytest

# Opt-in only: a file requests `certified` with
# `pytestmark = pytest.mark.usefixtures("certified")`. It is not autouse,
# because some tests read the shipped certificate folder itself.
pytest_plugins = ["tests.support_certificates"]


@pytest.fixture(autouse=True)
def orphans():
    """Every test ends without the submodules a failed import left behind.

    A golden that hides an extra (`extras.Extras.hide`) can make a library
    fail halfway through its import: matplotlib, with Pillow hidden, drops
    itself from `sys.modules` but keeps `matplotlib._api` and other
    submodules, so a later `import matplotlib` (aif360 imports it) runs
    against those stale parts and fails. Defined first, so it tears down
    after `monkeypatch` has shown the hidden modules again; a module
    fixture may have left them, so every orphan goes, not only this
    test's.
    """
    yield
    for name in list(sys.modules):
        if "." in name and name.partition(".")[0] not in sys.modules:
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def register(tmp_path, monkeypatch):
    """Every test gets its own register and its own rollback counters.

    Without it a test reads the confirmation entries earlier runs left in
    the caller's state directory (`~/.local/state/scmle/confirmations`) and
    writes journal rollback counters into `~/.local/state/scmle/custody`.
    """
    monkeypatch.setenv("SCMLE_CONFIRMATIONS", str(tmp_path / "confirmations"))
    monkeypatch.setenv("SCMLE_CUSTODY", str(tmp_path / "custody"))


@pytest.fixture(autouse=True)
def logs():
    """Every test starts and ends with the package logger as it found it.

    A CLI test installs the convention handler on the `scmle` logger with
    the standard error of that test; without the reset a later test's
    records reach that closed stream, or its configured level, and change
    the captured output of an unrelated command.
    """
    package = logging.getLogger("scmle")
    handlers, level = list(package.handlers), package.level
    yield
    package.handlers[:] = handlers
    package.setLevel(level)


@pytest.fixture
def binary_frame():
    rng = numpy.random.default_rng(0)
    rows = 500
    frame = pandas.DataFrame(
        {
            "a": rng.normal(size=rows),
            "b": rng.normal(size=rows),
            "c": rng.choice(list("xyz"), rows),
        }
    )
    frame.loc[::13, "a"] = numpy.nan
    signal = frame.a.fillna(0) + 0.5 * frame.b + (frame.c == "x")
    noise = rng.normal(scale=0.5, size=rows)
    frame["y"] = (signal + noise > 0.5).astype(int)
    return frame


@pytest.fixture
def multiclass_frame():
    rng = numpy.random.default_rng(1)
    rows = 600
    frame = pandas.DataFrame(
        {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
    )
    frame["y"] = pandas.cut(
        frame.a + frame.b, [-9, -0.7, 0.7, 9], labels=["lo", "mid", "hi"]
    ).astype(str)
    return frame


@pytest.fixture
def regression_frame():
    rng = numpy.random.default_rng(2)
    rows = 500
    frame = pandas.DataFrame(
        {
            "a": rng.normal(size=rows),
            "b": rng.normal(size=rows),
            "c": rng.choice(list("pq"), rows),
        }
    )
    frame["y"] = (
        3 * frame.a
        - 2 * frame.b
        + (frame.c == "p")
        + rng.normal(scale=0.3, size=rows)
    )
    return frame


@pytest.fixture
def imbalanced_frame():
    rng = numpy.random.default_rng(3)
    rows = 900
    frame = pandas.DataFrame(
        {
            "spend": rng.exponential(5.0, rows),
            "age": rng.normal(40, 10, rows),
            "visits": rng.exponential(2.0, rows),
        }
    )
    logit = 0.25 * frame.spend + 0.05 * (frame.age - 40) - 3.2
    probability = 1 / (1 + numpy.exp(-logit))
    frame["y"] = (rng.random(rows) < probability).astype(int)
    return frame


# mutmut rewrites the sources in its scope (), and a certificate
# records the hash of the source it certified. Under mutmut every one of these
# tests would report the certificate stale, which is the instrument working,
# not a regression, so they are skipped there and run everywhere else.
HASH_SENSITIVE = frozenset(
    (
        "tests/benchmarks/test_f5_certification.py::TestF5Certification::test_check_command_passes_on_committed_files",
        "tests/benchmarks/test_f5_certification.py::TestF5Certification::test_committed_certificates_are_current_and_consistent",
        "tests/benchmarks/test_f5_certification.py::TestF5Certification::test_gating_lists_only_passing_outcomes",
        "tests/benchmarks/test_framing_certify.py::TestFramingCertify::test_check_framing_is_wired_into_the_harness",
        "tests/benchmarks/test_framing_certify.py::TestFramingCertify::test_committed_framing_files_are_current",
        "tests/benchmarks/test_framing_certify.py::TestFramingCertify::test_selective_label_certificate_is_stale_when_code_changes",
        "tests/benchmarks/test_qualification_f4_certify.py::TestQualificationF4Certify::test_every_required_defect_type_has_an_outcome_on_file",
        "tests/benchmarks/test_qualification_f4_certify.py::TestQualificationF4Certify::test_measurements_agree_with_the_certificate",
        "tests/benchmarks/test_qualification_f4_certify.py::TestQualificationF4Certify::test_the_measured_verdicts_are_the_ones_the_gates_rely_on",
        "tests/benchmarks/test_qualification_f4_certify.py::TestQualificationF4Certify::test_the_stored_certificates_are_for_the_current_code",
        "tests/benchmarks/test_qualification_f6_certify.py::TestQualificationF6Certify::test_an_uncertified_check_is_descriptive_not_an_error",
        "tests/benchmarks/test_qualification_f6_certify.py::TestQualificationF6Certify::test_every_required_defect_type_has_an_outcome_on_file",
        "tests/benchmarks/test_qualification_f6_certify.py::TestQualificationF6Certify::test_measurements_agree_with_the_certificates",
        "tests/benchmarks/test_qualification_f6_certify.py::TestQualificationF6Certify::test_the_stored_certificates_are_for_the_current_code",
        "tests/benchmarks/test_qualification_screen_certify.py::TestQualificationScreenCertify::test_every_leak_type_of_every_mechanism_has_an_outcome_on_file",
        "tests/benchmarks/test_qualification_screen_certify.py::TestQualificationScreenCertify::test_measurements_agree_with_the_certificate",
        "tests/benchmarks/test_qualification_screen_certify.py::TestQualificationScreenCertify::test_the_stored_certificate_is_for_the_current_code",
        "tests/benchmarks/test_qualification_uncertainty_certify.py::TestQualificationUncertaintyCertify::test_certificates_match_the_current_code",
        "tests/benchmarks/test_qualification_uncertainty_certify.py::TestQualificationUncertaintyCertify::test_missing_and_stale_certificates_are_reported",
        "tests/unit/test_admissibility_attestations.py::TestAdmissibilityAttestations::test_an_attestation_for_an_unflagged_column_is_unused_and_says_so",
        "tests/unit/test_admissibility_attestations.py::TestAdmissibilityAttestations::test_an_attestation_for_another_charter_does_not_count",
        "tests/unit/test_admissibility_attestations.py::TestAdmissibilityAttestations::test_an_expired_attestation_does_not_count",
        "tests/unit/test_admissibility_attestations.py::TestAdmissibilityAttestations::test_without_an_attestation_the_certified_suspect_is_blocked",
        "tests/unit/test_leakage_screen.py::test_a_mechanism_without_a_passing_type_stays_descriptive",
        "tests/unit/test_leakage_screen.py::test_only_the_certified_target_and_settings_may_gate",
        "tests/unit/test_leakage_screen.py::test_the_shipped_certificate_is_current_for_the_screen_code",
        "tests/unit/test_leakage_screen.py::test_with_the_shipped_certificate_a_suspect_blocks",
        "tests/unit/test_robustness_prefilter_mutants.py::TestRobustnessPrefilterMutants::test_the_applied_stage_records_every_field_and_the_fragile_reason",
        "tests/unit/test_robustness_qualify.py::TestRobustnessQualify::test_the_shipped_certificates_are_found_from_a_checkout",
    )
)


class Conftest:
    """The conftest helpers."""

    @staticmethod
    def under_mutation() -> bool:
        """Whether mutmut has instrumented the sources the certificates hash."""
        from scmle.assurance.detectors import sentinels

        text = pathlib.Path(sentinels.__file__).read_text(encoding="utf-8")
        return "__mutmut_orig" in text


def pytest_collection_modifyitems(items):
    if not Conftest.under_mutation():
        return
    skip = pytest.mark.skip(reason="mutmut instruments the hashed sources")
    for item in items:
        if item.nodeid in HASH_SENSITIVE:
            item.add_marker(skip)
