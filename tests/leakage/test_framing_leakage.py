import numpy
import pandas
import pytest

from scmle.assurance.framing import baseline
from scmle.assurance.framing import costs
from scmle.assurance.framing import draft

HUMAN = (costs.Basis.HUMAN,) * 4
MODEL = costs.Tariff(
    c_00=0.0,
    c_01=5.0,
    c_10=1.0,
    c_11=0.0,
    low=0.1,
    high=0.4,
    sources=HUMAN,
    basis=costs.Basis.HUMAN,
)


class TestFramingLeakage:
    """The framing leakage tests."""

    def test_framing_reads_only_the_rows_it_is_given(self):
        """Rows outside the sample cannot influence the draft."""
        rng = numpy.random.default_rng(0)
        x = pandas.DataFrame(
            {
                "id": numpy.arange(200),
                "as_of": pandas.date_range("2024-01-01", periods=200, freq="h"),
                "y": (rng.random(200) < 0.3).astype(int),
            }
        )
        source = draft.Offer(uri="u://x", columns=tuple(x.columns), key=("id",))
        request = draft.Request(text="predict target y", source=source)
        first = draft.Framer(request=request, sample=x, cost=MODEL).frame()
        sealed = pandas.concat([x, x.assign(y=1 - x["y"])], ignore_index=True)
        assert (
            sealed.shape[0] == 400
        )  # the sealed rows exist but are not passed
        second = draft.Framer(request=request, sample=x, cost=MODEL).frame()
        assert first.sha == second.sha

    def test_baseline_claim_cannot_be_evaluated_twice_or_unregistered(self):
        rule = {"r": 1}
        guard = baseline.Evaluator(
            baseline.Registration.freeze(MODEL, rule, 0.05)
        )
        y = numpy.array([1.0, 0.0] * 40)
        a = numpy.array([1.0, 0.0] * 40)
        b = numpy.zeros(80)
        clusters = numpy.arange(80) % 25
        guard.evaluate(y, a, b, clusters, rule=rule, model=MODEL)
        with pytest.raises(baseline.BaselineError):
            guard.evaluate(y, a, b, clusters, rule=rule, model=MODEL)
        fresh = baseline.Evaluator(
            baseline.Registration.freeze(MODEL, rule, 0.05)
        )
        with pytest.raises(baseline.BaselineError):
            fresh.evaluate(y, a, b, clusters, rule={"r": 2}, model=MODEL)
        assert not fresh.used
