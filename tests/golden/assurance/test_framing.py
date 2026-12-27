"""Golden behaviour of framing: costs, baselines, drafts and refusals."""

import numpy
import pandas
import pytest

from scmle.assurance.framing import baseline
from scmle.assurance.framing import claim
from scmle.assurance.framing import costs
from scmle.assurance.framing import draft
from scmle.assurance.framing import feasibility
from scmle.assurance.framing import provenance
from scmle.assurance.framing import questions
from scmle.assurance.framing import refusal
from scmle.contracts import qualification
from tests.golden.assurance.worlds import Worlds

MODEL = Worlds.tariff()
GUARDED = Worlds.tariff(low=0.1, high=0.4)
RULE = {"column": "score", "threshold": 0.4}
SAMPLE = {
    "question": "q",
    "target": "churn",
    "prediction_moment": "as_of",
    "unit": ["customer_id"],
    "population": "region == 'n'",
    "deployment_population": "same",
    "summary_measure": "net benefit",
}


class World:
    """Pilot outcomes, actions and a request table."""

    @staticmethod
    def pilot(n=300, seed=4):
        rng = numpy.random.default_rng(seed)
        y = (rng.random(n) < 0.3).astype(float)
        a = (rng.random(n) < 0.5).astype(float)
        b = (rng.random(n) < 0.4).astype(float)
        clusters = rng.integers(0, 15, n)
        return y, a, b, clusters

    @staticmethod
    def table(n=200, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "customer_id": numpy.arange(n),
                "as_of": pandas.date_range("2024-01-01", periods=n, freq="h"),
                "resolved_at": pandas.date_range(
                    "2024-03-01", periods=n, freq="h"
                ),
                "region": rng.choice(["n", "s"], n),
                "churn": (rng.random(n) < 0.3).astype(int),
                "current_rule": (rng.random(n) < 0.3).astype(int),
            }
        )

    @staticmethod
    def request(frame, text="Predict churn for each customer."):
        source = draft.Offer(
            uri="warehouse://crm/accounts",
            columns=tuple(frame.columns),
            key=("customer_id",),
            time="resolved_at",
        )
        return draft.Request(text=text, source=source)


class TestCosts:
    def test_tariff(self, golden):
        y, a = World.pilot()[:2]
        scores = numpy.linspace(0, 1, len(y))
        golden.check(
            "framing_costs",
            {
                "tariff": MODEL.encode(),
                "roundtrip": costs.Tariff.decode(MODEL.encode()) == MODEL,
                "alarm": MODEL.alarm,
                "miss": MODEL.miss,
                "threshold": MODEL.threshold,
                "unreviewed": MODEL.unreviewed,
                "digest": MODEL.digest,
                "dominated": golden.outcome(Worlds.tariff, c01=0.0, c10=0.0),
                "odds": [
                    costs.Outcomes.odds(0.2),
                    golden.outcome(costs.Outcomes.odds, 1.0),
                ],
                "dichotomous": [
                    costs.Outcomes.dichotomous([0, 1, 1], "y"),
                    golden.outcome(costs.Outcomes.dichotomous, [0, 2], "y"),
                ],
                "pair": costs.Outcomes([0, 1]).pair([1, 1]),
                "net_benefit": costs.Outcomes(y).benefit(a, 0.2),
                "net_benefit_all": costs.Outcomes(y).everyone(0.2),
                "net_benefit_none": costs.Outcomes.nobody(),
                "price": costs.Outcomes(y).price(a, MODEL),
                "benefits": costs.Outcomes(y).benefits(a, [0.1, 0.2, 0.3]),
                "trace": costs.Outcomes(y).trace(scores, [0.1, 0.5]),
            },
        )


class TestFeasibility:
    def test_pilot(self, golden):
        a, b, clusters = World.pilot()[1:]
        d = a - b
        common = {"alpha": 0.05, "k_max": 10, "power": 0.8}
        golden.check(
            "framing_feasibility",
            {
                "intraclass": feasibility.Verdict.intraclass(d, clusters),
                "judge": [
                    feasibility.Verdict.judge(
                        1.0,
                        smallest=0.1,
                        rows=2000,
                        alpha=0.05,
                        claims=10,
                        power=0.8,
                    ),
                    feasibility.Verdict.judge(
                        1.0,
                        smallest=0.1,
                        rows=50,
                        alpha=0.05,
                        claims=10,
                        power=0.8,
                    ),
                ],
                "assess": feasibility.Verdict.assess(
                    d, clusters, delta_min=0.1, n_confirmation=500, **common
                ),
                "verdict": feasibility.Verdict.assess(
                    d, clusters, delta_min=0.1, n_confirmation=500, **common
                ).encode(),
            },
        )


class TestQuestions:
    def test_ask(self, golden):
        y, a, b = World.pilot()[:3]
        verdict = questions.Contest(y, a, b).verdict
        unknowns = [
            questions.Unknown(
                name="threshold",
                low=0.05,
                high=0.5,
                form="probability",
                verdict=verdict,
            ),
            questions.Unknown(
                name="flat",
                low=0.1,
                high=0.2,
                form="probability",
                verdict=lambda t: "issue",
            ),
        ]
        golden.check(
            "framing_questions",
            {
                "judge": [verdict(t) for t in (0.05, 0.2, 0.5)],
                "tipover": [u.tipover() for u in unknowns],
                "ask": questions.Unknown.ask(unknowns),
                "ask_derivable": questions.Unknown.ask(unknowns, ["threshold"]),
                "grade": {
                    f"{c.value}_{s}": provenance.Filling.grade(
                        c, sources, signed=s
                    )
                    for c in qualification.Tier
                    for s in (True, False)
                    for sources in (
                        [provenance.Filling.HUMAN, provenance.Filling.LLM],
                    )
                },
                "grade_data": provenance.Filling.grade(
                    qualification.Tier.CONFIRMED,
                    [provenance.Filling.DATA],
                    signed=True,
                    cost_from_data=True,
                ),
            },
        )


class TestRefusal:
    def test_consensus(self, golden):
        frame = World.table()
        other = dict(SAMPLE, population="region == 's'", target="region")
        samples = [SAMPLE] * 7 + [other] * 3
        replay = refusal.Replayer("recorded-model", samples)
        prompt = refusal.Poll.instruct(
            refusal.Replayer("m", []), "Who leaves?", list(frame.columns)
        ).prompt
        drawn = refusal.Poll(sampler=replay, prompt=prompt).draw(k=10)
        golden.check(
            "framing_refusal",
            {
                "instruct": prompt,
                "draw": drawn,
                "digest": refusal.Poll(
                    sampler=refusal.Replayer("recorded-model", []),
                    prompt=prompt,
                ).digest(drawn),
                "members": [
                    refusal.Population(frame).members("region == 'n'"),
                    refusal.Population(frame).members("all"),
                    refusal.Population(frame).members("nonsense ~~ 3"),
                ],
                "canonical": [
                    refusal.Slot.named("unit", frame).canonical(
                        ["customer_id"]
                    ),
                    refusal.Slot.named("target", frame).canonical("churn"),
                    refusal.Slot.named("population", frame).canonical(
                        "region == 'n'"
                    ),
                ],
                "jaccard": [
                    refusal.Population.jaccard(
                        frozenset({1, 2}), frozenset({2, 3})
                    ),
                    refusal.Population.jaccard(frozenset(), frozenset()),
                ],
                "consensus": refusal.Consensus.reach(frame, drawn),
                "ceiling": [
                    refusal.Calibration.ceiling(0, 50),
                    refusal.Calibration.ceiling(5, 50, 0.9),
                ],
                "refuse": [
                    refusal.Consensus(
                        values={}, agreement={}, ambiguity=0.3, conflicts=()
                    ).refuse(0.1),
                    refusal.Consensus(
                        values={}, agreement={}, ambiguity=0.05, conflicts=()
                    ).refuse(0.1),
                    refusal.Consensus(
                        values={}, agreement={}, ambiguity=0.3, conflicts=()
                    ).refuse(None),
                ],
                "dump": draft.Draft.dump({"b": 1, "a": [1.5, None]}),
                "replayer_bad": golden.outcome(replay.sample, prompt, 99),
            },
        )


class TestDraft:
    def test_frame(self, golden, tmp_path):
        frame = World.table()
        request = World.request(frame)
        result = draft.Framer(request=request, sample=frame, cost=MODEL).frame()
        refused = draft.Framer(
            request=World.request(frame, "Predict `nope` please."), sample=frame
        ).frame()
        replay = refusal.Replayer("recorded-model", [SAMPLE] * 10)
        llm = draft.Framer(
            request=World.request(frame, "Who leaves?"),
            sample=frame,
            sampler=replay,
            tau=0.1,
            human={"question": "Who leaves?"},
        ).frame()
        piloted = draft.Framer(
            request=request,
            sample=frame,
            cost=MODEL,
            column="current_rule",
            pilot=list(frame["current_rule"].to_numpy()),
        ).frame()
        written = result.emit(tmp_path / "draft")
        slots = request.prefill(frame)
        checks = draft.Sample(frame=frame, source=request.source).vet(slots)
        golden.check(
            "framing_draft",
            {
                "deterministic": result.encode(),
                "deterministic_sha": result.sha,
                "refused": refused.encode(),
                "llm": llm.encode(),
                "piloted": piloted.encode(),
                "emit": sorted(written),
                "emit_refused": sorted(refused.emit(tmp_path / "r")),
                "linkage": [
                    draft.Request.linkage(result.charter, list(frame.columns)),
                    draft.Request.linkage(result.charter, ["x"]),
                ],
                "normalise": [
                    draft.Request.normalise(n)
                    for n in ("Customer ID", "as-of", "Churn_Flag")
                ],
                "mentioned": draft.Request(
                    text="Predict `churn` by region.",
                    source=draft.Offer(uri="u", columns=tuple(frame.columns)),
                ).mentioned(),
                "prefill": slots,
                "vet": checks,
                "audit": [
                    draft.Sample(
                        frame=frame, source=draft.Offer(uri="u", columns=())
                    ).audit("churn"),
                    draft.Sample(
                        frame=frame, source=draft.Offer(uri="u", columns=())
                    ).audit("missing"),
                ],
                "order": [
                    draft.Sample(frame=frame, source=request.source).order(
                        "as_of"
                    ),
                    draft.Sample(frame=frame, source=request.source).order(
                        None
                    ),
                ],
                "assemble": golden.outcome(request.assemble, slots, MODEL),
                "mismatch": [
                    draft.Framer(request=request, sample=frame).mismatch(),
                    draft.Framer(
                        request=World.request(frame, "Use `zz`."), sample=frame
                    ).mismatch(),
                ],
                "screen": draft.Framer.screen(slots, checks),
                "attribute": provenance.Filling.attribute(
                    {
                        "target": provenance.Filling.DATA,
                        "unit": provenance.Filling.LLM,
                    },
                    ["unit"],
                ),
                "framer_refused": draft.Draft.refused(
                    "reason", {"x": 1}
                ).encode(),
                "interview": draft.Framer(
                    request=draft.Request(
                        text="", source=draft.Offer(uri="u", columns=())
                    ),
                    sample=frame,
                    cost=MODEL,
                    column="current_rule",
                    pilot=list(frame["current_rule"].to_numpy()),
                ).interview("churn", []),
            },
        )


@pytest.mark.usefixtures("certified")
class TestBaseline:
    def test_guard(self, golden, tmp_path):
        y, a, b, clusters = World.pilot()
        observed = numpy.ones(len(y), dtype=bool)
        observed[::7] = False
        registration = baseline.Registration.freeze(GUARDED, RULE, 0.05)
        guard = baseline.Evaluator(registration)
        golden.check(
            "framing_baseline",
            {
                "vector": [
                    baseline.Clustered.vector([1, 2], "x"),
                    golden.outcome(baseline.Clustered.vector, [[1]], "x"),
                ],
                "advantage": costs.Outcomes(y[:10]).advantage(
                    a[:10], b[:10], 0.2
                ),
                "ttest": baseline.Clustered.ttest(a - b, clusters),
                "ttest_bad": golden.outcome(
                    baseline.Clustered.ttest, [1.0, 2.0], [0, 0]
                ),
                "factorize": baseline.Clustered.factorize(["b", "a", "b", "c"]),
                "screen": baseline.Selectivity.screen(observed, b),
                "authority_missing": baseline.Selectivity.authority(tmp_path),
                "gauge": baseline.Selectivity.gauge(y, b, GUARDED, observed),
                "registration": registration,
                "registration_digest": registration.digest,
                "fingerprint": baseline.Registration.fingerprint(RULE),
                "evaluate": guard.evaluate(
                    y, a, b, clusters, rule=RULE, model=GUARDED
                ),
                "evaluate_again": golden.outcome(
                    guard.evaluate, y, a, b, clusters, rule=RULE, model=GUARDED
                ),
                "evaluate_observed": baseline.Evaluator(registration).evaluate(
                    y,
                    a,
                    b,
                    clusters,
                    rule=RULE,
                    model=GUARDED,
                    observed=observed,
                    input_tier=qualification.Tier.ATTESTED,
                ),
                "evaluate_other_rule": golden.outcome(
                    baseline.Evaluator(registration).evaluate,
                    y,
                    a,
                    b,
                    clusters,
                    rule={"column": "x"},
                    model=GUARDED,
                ),
            },
        )


@pytest.mark.usefixtures("certified")
class TestClaim:
    def test_rule(self, golden, tmp_path):
        rng = numpy.random.default_rng(5)
        n = 300
        features = pandas.DataFrame(
            {
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
                "base": (rng.random(n) < 0.4).astype(float),
                "group": rng.integers(0, 15, n),
            }
        )
        signal = features["x1"] + rng.normal(size=n)
        target = pandas.Series((signal > 0.5).astype(int))
        observed = numpy.ones(n, dtype=bool)
        selection = baseline.Selectivity.screen(
            observed, features["base"]
        ).encode()
        biased = baseline.Selectivity.screen(
            features["base"].to_numpy() > 0, features["base"]
        ).encode()
        rule = claim.Regression.solidify(
            features,
            list(target.astype(float)),
            ["x1", "x2"],
            MODEL.threshold,
            3,
        )
        docket = claim.Claim.rig(
            rule=rule,
            model=GUARDED,
            alpha=0.05,
            column="base",
            group="group",
            classes=[0, 1],
            selection=selection,
            ceiling=qualification.Tier.CONFIRMED,
            seed=3,
        )
        output = docket.run(features, target)
        stopped = claim.Claim.rig(
            rule=rule,
            model=GUARDED,
            alpha=0.05,
            column="base",
            group=None,
            classes=[0, 1],
            selection=biased,
            ceiling=qualification.Tier.ATTESTED,
            seed=3,
        ).run(features, target)
        registration = baseline.Registration.freeze(
            GUARDED, rule.describe(), 0.05
        )
        golden.check(
            "framing_claim",
            {
                "solidify": rule,
                "describe": rule.describe(),
                "matrix": rule.matrix(features.iloc[:5]),
                "actions": rule.actions(features.iloc[:10]),
                "cap": [
                    provenance.Filling.cap(None, "h" * 64, MODEL, signed=True),
                    provenance.Filling.cap(None, "h" * 64, MODEL, signed=False),
                    golden.outcome(
                        provenance.Filling.cap,
                        str(tmp_path / "absent.json"),
                        "h" * 64,
                        MODEL,
                        signed=True,
                    ),
                ],
                "jsonable": claim.Selection.jsonable(
                    {"a": numpy.float64(1.5), "b": (1, 2), "c": numpy.int64(3)}
                ),
                "registered": docket.registered,
                "output": output,
                "stopped": stopped,
                "selection": [selection, biased],
                "refused": registration.refused(biased),
            },
        )
