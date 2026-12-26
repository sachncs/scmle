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
from scmle.assurance.framing.draft import filling
from scmle.assurance.framing.draft import framer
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
            "warehouse://crm/accounts",
            tuple(frame.columns),
            key=("customer_id",),
            time="resolved_at",
        )
        return draft.Request(text, source)


class TestCosts:
    def test_tariff(self, golden):
        y, a = World.pilot()[:2]
        scores = numpy.linspace(0, 1, len(y))
        golden.check(
            "framing_costs",
            {
                "tariff": MODEL.to_dict(),
                "roundtrip": costs.Tariff.from_dict(MODEL.to_dict()) == MODEL,
                "alarm": MODEL.alarm,
                "miss": MODEL.miss,
                "threshold": MODEL.threshold,
                "unreviewed": MODEL.unreviewed,
                "digest": MODEL.digest,
                "dominated": golden.outcome(Worlds.tariff, c01=0.0, c10=0.0),
                "odds": [costs.odds(0.2), golden.outcome(costs.odds, 1.0)],
                "dichotomous": [
                    costs.dichotomous([0, 1, 1], "y"),
                    golden.outcome(costs.dichotomous, [0, 2], "y"),
                ],
                "pair": costs.pair([0, 1], [1, 1]),
                "net_benefit": costs.net_benefit(y, a, 0.2),
                "net_benefit_all": costs.net_benefit_all(y, 0.2),
                "net_benefit_none": costs.net_benefit_none(),
                "price": costs.price(y, a, MODEL),
                "benefits": costs.benefits(y, a, [0.1, 0.2, 0.3]),
                "trace": costs.trace(y, scores, [0.1, 0.5]),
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
                "intraclass": feasibility.intraclass(d, clusters),
                "judge": [
                    feasibility.judge(
                        1.0, delta_min=0.1, n_confirmation=2000, **common
                    ),
                    feasibility.judge(
                        1.0, delta_min=0.1, n_confirmation=50, **common
                    ),
                ],
                "assess": feasibility.assess(
                    d, clusters, delta_min=0.1, n_confirmation=500, **common
                ),
                "verdict": feasibility.assess(
                    d, clusters, delta_min=0.1, n_confirmation=500, **common
                ).to_dict(),
            },
        )


class TestQuestions:
    def test_ask(self, golden):
        y, a, b = World.pilot()[:3]
        verdict = questions.judge(y, a, b)
        unknowns = [
            questions.Unknown("threshold", 0.05, 0.5, "probability", verdict),
            questions.Unknown(
                "flat", 0.1, 0.2, "probability", lambda t: "issue"
            ),
        ]
        golden.check(
            "framing_questions",
            {
                "judge": [verdict(t) for t in (0.05, 0.2, 0.5)],
                "tipover": [questions.tipover(u) for u in unknowns],
                "ask": questions.ask(unknowns),
                "ask_derivable": questions.ask(unknowns, ["threshold"]),
                "grade": {
                    f"{c.value}_{s}": provenance.grade(c, sources, signed=s)
                    for c in qualification.Tier
                    for s in (True, False)
                    for sources in (
                        [provenance.Filling.HUMAN, provenance.Filling.LLM],
                    )
                },
                "grade_data": provenance.grade(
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
        prompt = refusal.instruct("Who leaves?", list(frame.columns))
        drawn = refusal.draw(replay, prompt, k=10)
        golden.check(
            "framing_refusal",
            {
                "instruct": prompt,
                "draw": drawn,
                "digest": refusal.digest("recorded-model", prompt, drawn),
                "members": [
                    refusal.members(frame, "region == 'n'"),
                    refusal.members(frame, "all"),
                    refusal.members(frame, "nonsense ~~ 3"),
                ],
                "canonical": [
                    refusal.canonical(frame, "unit", ["customer_id"]),
                    refusal.canonical(frame, "target", "churn"),
                    refusal.canonical(frame, "population", "region == 'n'"),
                ],
                "jaccard": [
                    refusal.jaccard(frozenset({1, 2}), frozenset({2, 3})),
                    refusal.jaccard(frozenset(), frozenset()),
                ],
                "consensus": refusal.consensus(frame, drawn),
                "ceiling": [
                    refusal.ceiling(0, 50),
                    refusal.ceiling(5, 50, 0.9),
                ],
                "refuse": [
                    refusal.refuse(0.3, 0.1),
                    refusal.refuse(0.05, 0.1),
                    refusal.refuse(0.3, None),
                ],
                "dump": refusal.dump({"b": 1, "a": [1.5, None]}),
                "replayer_bad": golden.outcome(replay.sample, prompt, 99),
            },
        )


class TestDraft:
    def test_frame(self, golden, tmp_path):
        frame = World.table()
        request = World.request(frame)
        result = draft.frame(request, frame, cost_model=MODEL)
        refused = draft.frame(
            World.request(frame, "Predict `nope` please."), frame
        )
        replay = refusal.Replayer("recorded-model", [SAMPLE] * 10)
        llm = draft.frame(
            World.request(frame, "Who leaves?"),
            frame,
            sampler=replay,
            tau=0.1,
            human={"question": "Who leaves?"},
        )
        piloted = draft.frame(
            request,
            frame,
            cost_model=MODEL,
            baseline_column="current_rule",
            pilot_actions=list(frame["current_rule"].to_numpy()),
        )
        written = draft.emit(result, tmp_path / "draft")
        slots = filling.prefill(request, frame)
        checks = filling.vet(frame, slots, request.source)
        golden.check(
            "framing_draft",
            {
                "deterministic": result.to_dict(),
                "deterministic_sha": result.sha,
                "anchor": result.anchor(),
                "refused": refused.to_dict(),
                "llm": llm.to_dict(),
                "piloted": piloted.to_dict(),
                "emit": sorted(written),
                "emit_refused": sorted(draft.emit(refused, tmp_path / "r")),
                "linkage": [
                    draft.linkage(result.charter, list(frame.columns)),
                    draft.linkage(result.charter, ["x"]),
                ],
                "normalise": [
                    draft.normalise(n)
                    for n in ("Customer ID", "as-of", "Churn_Flag")
                ],
                "mentioned": draft.mentioned(
                    "Predict `churn` by region.", list(frame.columns)
                ),
                "prefill": slots,
                "vet": checks,
                "audit": [
                    filling.audit(frame, "churn"),
                    filling.audit(frame, "missing"),
                ],
                "order": [
                    filling.order(frame, "as_of", request.source),
                    filling.order(frame, None, request.source),
                ],
                "assemble": golden.outcome(
                    filling.assemble, slots, request, MODEL
                ),
                "mismatch": [
                    framer.mismatch(request, frame),
                    framer.mismatch(World.request(frame, "Use `zz`."), frame),
                ],
                "screen": framer.screen(slots, checks),
                "attribute": framer.attribute(
                    {
                        "target": provenance.Filling.DATA,
                        "unit": provenance.Filling.LLM,
                    },
                    ["unit"],
                ),
                "framer_refused": framer.refused("reason", {"x": 1}).to_dict(),
                "interview": framer.interview(
                    frame,
                    "churn",
                    "current_rule",
                    MODEL,
                    list(frame["current_rule"].to_numpy()),
                    [],
                ),
            },
        )


@pytest.mark.usefixtures("certified")
class TestBaseline:
    def test_guard(self, golden, tmp_path):
        y, a, b, clusters = World.pilot()
        observed = numpy.ones(len(y), dtype=bool)
        observed[::7] = False
        registration = baseline.register(GUARDED, RULE, 0.05)
        guard = baseline.Evaluator(registration)
        golden.check(
            "framing_baseline",
            {
                "vector": [
                    baseline.vector([1, 2], "x"),
                    golden.outcome(baseline.vector, [[1]], "x"),
                ],
                "advantage": baseline.advantage(y[:10], a[:10], b[:10], 0.2),
                "ttest": baseline.ttest(a - b, clusters),
                "ttest_bad": golden.outcome(baseline.ttest, [1.0, 2.0], [0, 0]),
                "factorize": baseline.factorize(["b", "a", "b", "c"]),
                "screen": baseline.screen(observed, b),
                "authority_missing": baseline.authority(tmp_path),
                "gauge": baseline.gauge(y, b, GUARDED, observed),
                "registration": registration,
                "registration_digest": registration.digest,
                "fingerprint": baseline.fingerprint(RULE),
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
        selection = baseline.screen(observed, features["base"]).to_dict()
        biased = baseline.screen(
            features["base"].to_numpy() > 0, features["base"]
        ).to_dict()
        rule = claim.solidify(
            features,
            list(target.astype(float)),
            ["x1", "x2"],
            MODEL.threshold,
            3,
        )
        docket = claim.rig(
            rule=rule,
            model=GUARDED,
            alpha=0.05,
            baseline_column="base",
            group_column="group",
            classes=[0, 1],
            selection=selection,
            ceiling=qualification.Tier.CONFIRMED,
            seed=3,
        )
        output = docket.run(features, target)
        stopped = claim.rig(
            rule=rule,
            model=GUARDED,
            alpha=0.05,
            baseline_column="base",
            group_column=None,
            classes=[0, 1],
            selection=biased,
            ceiling=qualification.Tier.ATTESTED,
            seed=3,
        ).run(features, target)
        registration = baseline.register(GUARDED, rule.describe(), 0.05)
        golden.check(
            "framing_claim",
            {
                "solidify": rule,
                "describe": rule.describe(),
                "matrix": rule.matrix(features.iloc[:5]),
                "actions": rule.actions(features.iloc[:10]),
                "cap": [
                    claim.cap(None, "h" * 64, MODEL, signed=True),
                    claim.cap(None, "h" * 64, MODEL, signed=False),
                    golden.outcome(
                        claim.cap,
                        str(tmp_path / "absent.json"),
                        "h" * 64,
                        MODEL,
                        signed=True,
                    ),
                ],
                "jsonable": claim.jsonable(
                    {"a": numpy.float64(1.5), "b": (1, 2), "c": numpy.int64(3)}
                ),
                "registered": docket.registered,
                "output": output,
                "stopped": stopped,
                "selection": [selection, biased],
                "refused": claim.refused(registration, biased),
            },
        )
