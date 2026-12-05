"""Claim C3: a skill the screen bounds by its ties is compared, never NaN."""

import math

import pytest

from benchmarks.evidence import statistics


@pytest.fixture(autouse=True)
def frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pins the code fingerprint, so edits elsewhere cannot stale a test."""
    monkeypatch.setattr(statistics, "fingerprint", lambda: "code")


def screen() -> statistics.Statistic:
    return next(s for s in statistics.STATISTICS if s.name == "screen")


def test_a_nan_product_is_never_within_tolerance() -> None:
    assert statistics.error(math.nan, math.nan) == math.inf
    assert statistics.error(math.nan, 0.5) == math.inf


def test_breast_cancer_plants_agree_and_carry_no_nan_product() -> None:
    case = next(
        c for c in statistics.actuals() if c.name == "breast_cancer with plants"
    )
    found = statistics.compare(screen(), case, 1e-8, deciding=True)
    nan = [c.key for c in found if math.isnan(c.product)]
    assert nan == []
    assert [c.key for c in found if not c.within] == []
    copy = {c.key: c for c in found if c.key.startswith("copy|skill|")}
    assert "copy|skill|cap" in copy
    assert copy["copy|skill|bounded"].product == 1.0
    assert len(copy["copy|skill|cap"].references) == statistics.SECOND
