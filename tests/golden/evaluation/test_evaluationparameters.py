"""Golden estimates of `parameter_estimation.Estimator.infer`.

Every estimator kind runs once on a small fixed fixture, without bootstrap
replicates, and the full report is recorded. The report envelope is written, read back and digested.
"""

import pathlib

import numpy

from scmle.evaluation import parameter_estimation
from scmle.evaluation.parameter_estimation import Config
from scmle.evaluation.parameter_estimation import covariance
from scmle.evaluation.parameter_estimation import crossfitting
from scmle.evaluation.parameter_estimation import Estimand
from scmle.evaluation.parameter_estimation import Estimation
from scmle.evaluation.parameter_estimation import Estimator
from scmle.evaluation.parameter_estimation import inputs
from scmle.evaluation.parameter_estimation import linear
from scmle.evaluation.parameter_estimation import mixed
from scmle.evaluation.parameter_estimation import Prior
from scmle.evaluation.parameter_estimation import weighting

DATA = pathlib.Path(__file__).parent / "data"

CAUSAL = ("consistency", "conditional_exchangeability", "positivity")
CONTINUOUS = (
    "consistency",
    "conditional_exchangeability",
    "continuous_treatment_positivity",
    "linear_dose_response",
    "normal_conditional_treatment_density",
)
NESTING = (
    "random_intercept",
    "cluster_independence",
    "random_effect_exogeneity",
    "constant_residual_variance",
)


class Data:
    """Fixed fixtures and declarations for the estimators."""

    @staticmethod
    def estimand(features, name="effect"):
        return Estimand(
            name=name,
            outcome="outcome",
            population="eligible observations in the study window",
            likelihood="gaussian",
            features=features,
            assumptions=("the declared model is sufficient",),
        )

    @staticmethod
    def linear(seed=7, rows=120):
        rng = numpy.random.default_rng(seed)
        features = rng.normal(size=(rows, 2))
        outcome = 1.5 + 2.0 * features[:, 0] - 0.75 * features[:, 1]
        return features, outcome + rng.normal(scale=0.3, size=rows)

    @staticmethod
    def causal(seed=303, clusters=12, per=10):
        rng = numpy.random.default_rng(seed)
        labels = numpy.repeat(numpy.arange(clusters), per)
        age = rng.normal(size=labels.size)
        risk = rng.normal(size=labels.size)
        chance = 1.0 / (1.0 + numpy.exp(-(-0.25 + 0.65 * age - 0.35 * risk)))
        treatment = rng.binomial(1, chance)
        outcome = (
            0.75
            + 1.8 * treatment
            + 0.4 * age
            - 0.2 * risk
            + rng.normal(scale=0.7, size=labels.size)
        )
        return numpy.column_stack((treatment, age, risk)), outcome, labels

    @staticmethod
    def dose(seed=414, rows=240):
        rng = numpy.random.default_rng(seed)
        age = rng.normal(size=rows)
        risk = rng.normal(size=rows)
        dose = 0.35 * age - 0.3 * risk + rng.normal(scale=1.1, size=rows)
        outcome = (
            0.8
            + 1.75 * dose
            + 0.45 * age
            - 0.25 * risk
            + rng.normal(scale=0.7, size=rows)
        )
        return numpy.column_stack((dose, age, risk)), outcome

    @staticmethod
    def grouped(seed=29, clusters=12, per=12, slope=False):
        rng = numpy.random.default_rng(seed)
        labels = numpy.repeat(numpy.arange(clusters), per)
        signal = rng.normal(size=labels.size)
        intercepts = rng.normal(scale=1.1, size=clusters)
        slopes = rng.normal(scale=0.4, size=clusters) if slope else 0.0
        effect = 0.85 + (slopes[labels] if slope else 0.0)
        outcome = (
            1.0
            + effect * signal
            + intercepts[labels]
            + rng.normal(scale=0.45, size=labels.size)
        )
        return signal.reshape(-1, 1), outcome, labels


class TestInfer:
    def test_linear(self, golden):
        features, outcome = Data.linear()
        estimand = Data.estimand(("x1", "x2"))
        logit = (outcome > numpy.median(outcome)).astype(float)
        binary = Estimand(
            name="odds",
            outcome="outcome",
            population="eligible rows",
            likelihood="bernoulli",
            features=("x1", "x2"),
            assumptions=("the declared model is sufficient",),
        )
        missing = features.copy()
        missing[::17, 1] = numpy.nan
        clusters = numpy.repeat(numpy.arange(12), 10)
        golden.check(
            "parameterslinear",
            {
                "hc3": Estimator.infer(
                    features, outcome, estimand, Config(estimator="linear")
                ),
                "iid": Estimator.infer(
                    features,
                    outcome,
                    estimand,
                    Config(
                        estimator="linear", covariance="iid", confidence=0.9
                    ),
                ),
                "clustered": Estimator.infer(
                    features,
                    outcome,
                    estimand,
                    Config(
                        estimator="linear",
                        covariance="clustered",
                        cluster="site",
                    ),
                    clusters=clusters,
                ),
                "completecase": Estimator.infer(
                    missing,
                    outcome,
                    estimand,
                    Config(estimator="linear", missing="complete_case"),
                ),
                "rejected": golden.attempt(
                    Estimator.infer,
                    missing,
                    outcome,
                    estimand,
                    Config(estimator="linear"),
                ),
                "shift": Estimator.infer(
                    features,
                    outcome,
                    estimand,
                    Config(estimator="linear"),
                    shift_reference=features + numpy.array([2.0, 0.0]),
                ),
                "logistic": Estimator.infer(
                    features,
                    logit,
                    binary,
                    Config(estimator="logistic", covariance="iid"),
                ),
            },
        )

    def test_bayesian(self, golden):
        features, outcome = Data.linear(seed=8)
        prior = Prior(
            mean=(0.0, 0.0, 0.0),
            precision=tuple(
                tuple(0.01 if r == c else 0.0 for c in range(3))
                for r in range(3)
            ),
        )
        causal, effect = Data.causal(seed=9)[:2]
        wide = Prior(
            mean=(0.0,) * 4,
            precision=tuple(
                tuple(0.01 if r == c else 0.0 for c in range(4))
                for r in range(4)
            ),
        )
        golden.check(
            "parametersbayesian",
            {
                "linear": Estimator.infer(
                    features,
                    outcome,
                    Data.estimand(("x1", "x2")),
                    Config(
                        estimator="bayesian_linear",
                        covariance="iid",
                        prior=prior,
                    ),
                ),
                "ate": Estimator.infer(
                    causal,
                    effect,
                    Data.estimand(("t", "age", "risk")),
                    Config(
                        estimator="bayesian_ate",
                        covariance="iid",
                        prior=wide,
                        treatment=0,
                        causal_assumptions=("linearity", *CAUSAL),
                    ),
                ),
                "noprior": golden.attempt(Config, estimator="bayesian_linear"),
            },
        )

    def test_hierarchical(self, golden):
        signal, outcome, clusters = Data.grouped()
        estimand = Data.estimand(("signal",))
        sloped, response, groups = Data.grouped(seed=31, slope=True)
        golden.check(
            "parametershierarchical",
            {
                "moment": Estimator.infer(
                    signal,
                    outcome,
                    estimand,
                    Config(
                        estimator="hierarchical_linear",
                        covariance="iid",
                        cluster="site",
                        hierarchical_assumptions=NESTING,
                    ),
                    clusters=clusters,
                ),
                "reml": Estimator.infer(
                    signal,
                    outcome,
                    estimand,
                    Config(
                        estimator="hierarchical_linear",
                        covariance="iid",
                        cluster="site",
                        hierarchical_assumptions=NESTING,
                        hierarchy="reml",
                    ),
                    clusters=clusters,
                ),
                "slope": Estimator.infer(
                    sloped,
                    response,
                    estimand,
                    Config(
                        estimator="hierarchical_linear",
                        covariance="iid",
                        cluster="site",
                        slope=0,
                        hierarchical_assumptions=(
                            *NESTING[:1],
                            "random_slope",
                            *NESTING[1:],
                        ),
                    ),
                    clusters=groups,
                ),
                "slopereml": Estimator.infer(
                    sloped,
                    response,
                    estimand,
                    Config(
                        estimator="hierarchical_linear",
                        covariance="iid",
                        cluster="site",
                        slope=0,
                        hierarchy="reml",
                        hierarchical_assumptions=(
                            *NESTING[:1],
                            "random_slope",
                            *NESTING[1:],
                        ),
                    ),
                    clusters=groups,
                ),
            },
        )


class TestEnvelope:
    def test_roundtrip(self, golden, tmp_path):
        features, outcome = Data.linear(seed=10, rows=60)
        result = Estimator.infer(
            features,
            outcome,
            Data.estimand(("x1", "x2")),
            Config(estimator="linear"),
        )
        path = tmp_path / "nested" / "estimation.json"
        written = result.write(path)
        read = Estimation.read(path)
        rebuilt = Estimation.decode(result.encode())
        golden.check(
            "parametersenvelope",
            {
                "digest": "hash:" + result.digest(),
                "written": "hash:" + written,
                "same": [
                    read == result,
                    rebuilt == result,
                    read.digest() == result.digest(),
                ],
                "invertible": result.invertible()
                if callable(getattr(result, "invertible", None))
                else result.invertible,
                "policy": Config(estimator="linear").encode(),
                "estimand": Data.estimand(("x1",)).encode(),
            },
        )


class TestHelpers:
    def test_algebra(self, golden):
        features, outcome = Data.linear(seed=11, rows=40)
        design = numpy.column_stack([numpy.ones(40), features])
        coefficients = linear.Linear.solve(design, outcome)
        chance = 1.0 / (1.0 + numpy.exp(-features[:, 0]))
        binary = (numpy.random.default_rng(12).random(40) < chance).astype(
            float
        )
        residuals = (
            outcome - design @ coefficients[0]
            if isinstance(coefficients, tuple)
            else outcome - design @ coefficients
        )
        clusters = numpy.repeat(numpy.arange(8), 5)
        golden.check(
            "parametershelpers",
            {
                "regress": coefficients,
                "logit": linear.Logistic.solve(design, binary, 100, 1e-8),
                "loglik": linear.Logistic.loglik(binary, numpy.full(40, 0.5)),
                "covariance": {
                    kind: linear.Linear(
                        policy=Config(
                            estimator="linear",
                            covariance=kind,
                            cluster="site" if kind == "clustered" else None,
                        )
                    ).covariance(design, residuals, clusters)
                    for kind in ("iid", "hc3", "clustered")
                },
                "interleave": crossfitting.Training.interleave(10, 3),
                "caveats": [
                    crossfitting.Nuisance.caveats(True),
                    crossfitting.Nuisance.caveats(False),
                ],
                "distinct": mixed.Mixed.distinct(numpy.array([3, 1, 3, 2])),
                "project": mixed.Effects.project(
                    numpy.array([[1.0, 2.0], [2.0, 1.0]])
                ),
                "condition": Estimator.condition(
                    numpy.eye(3) * [1, 1e-3, 1], 3
                ),
                "validate": [
                    golden.attempt(inputs.Sample.validate, None, 3),
                    golden.attempt(inputs.Sample.validate, [1, 1, 2], 3),
                    golden.attempt(inputs.Sample.validate, [1, 2], 3),
                ],
                "clustering": inputs.Sample.clustering(numpy.array([1, 1, 2])),
                "names": sorted(
                    n
                    for n in dir(parameter_estimation)
                    if not n.startswith("_")
                ),
            },
        )


class TestDeferred:
    """Estimators whose modules are modified in the working tree."""

    def test_causal(self, golden):
        features, outcome, clusters = Data.causal()
        estimand = Data.estimand(("t", "age", "risk"))
        found = {}
        for estimator in ("ipw_ate", "aipw_ate"):
            found[estimator] = Estimator.infer(
                features,
                outcome,
                estimand,
                Config(
                    estimator=estimator,
                    covariance="iid",
                    treatment=0,
                    clip=0.02,
                    causal_assumptions=CAUSAL,
                ),
            )
            found[f"{estimator}/clustered"] = Estimator.infer(
                features,
                outcome,
                estimand,
                Config(
                    estimator=estimator,
                    covariance="clustered",
                    cluster="site",
                    treatment=0,
                    clip=0.02,
                    causal_assumptions=CAUSAL,
                ),
                clusters=clusters,
            )
        found["crossfit"] = Estimator.infer(
            features,
            outcome,
            estimand,
            Config(
                estimator="aipw_ate",
                covariance="iid",
                treatment=0,
                clip=0.02,
                causal_assumptions=CAUSAL,
                folds=3,
            ),
        )
        dose, response = Data.dose()
        found["continuous"] = Estimator.infer(
            dose,
            response,
            Data.estimand(("dose", "age", "risk")),
            Config(
                estimator="continuous_ipw_ate",
                covariance="iid",
                treatment=0,
                cap=8.0,
                continuous_treatment_assumptions=CONTINUOUS,
            ),
        )
        found["noassumptions"] = golden.attempt(
            Config, estimator="ipw_ate", treatment=0
        )
        golden.check("parameterscausal", found)

    def test_weighting(self, golden):
        features, outcome = Data.linear(seed=11, rows=40)
        treatment = (features[:, 0] > 0).astype(float)
        propensity = numpy.full(40, treatment.mean())
        model = (numpy.column_stack([numpy.ones(40), features]), treatment)
        arms = weighting.Weighting(
            treatment=treatment, values=outcome, propensity=propensity
        )
        golden.check(
            "parametersweighting",
            {
                "hajek": golden.attempt(arms.hajek, model),
                "aipw": golden.attempt(
                    arms.aipw, numpy.full(40, 2.0), numpy.full(40, 1.0)
                ),
                "center": covariance.Covariance.center(numpy.arange(5.0)),
                "tally": covariance.Clustered().tally(
                    numpy.arange(6.0) - 2.5, numpy.repeat([0, 1, 2], 2)
                ),
            },
        )
