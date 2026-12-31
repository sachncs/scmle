"""Exact records and limits of the dense hierarchical references."""

import numpy

from scmle.evaluation.parameter_estimation import audit
from scmle.evaluation.parameter_estimation import config
from scmle.evaluation.parameter_estimation import mixed

ASSUMPTIONS = (
    "random_intercept",
    "cluster_independence",
    "random_effect_exogeneity",
    "constant_residual_variance",
)


class TestMutationAudit:
    """The mutation audit tests."""

    @staticmethod
    def policy(slope=None):
        extra = () if slope is None else ("random_slope",)
        return config.Config(
            estimator="hierarchical_linear",
            covariance="iid",
            cluster="site",
            hierarchical_assumptions=(*ASSUMPTIONS, *extra),
            hierarchy="reml",
            slope=slope,
        )

    @staticmethod
    def grouped(clusters=6, size=8, seed=4):
        rng = numpy.random.default_rng(seed)
        labels = numpy.repeat(numpy.arange(clusters), size)
        x = rng.normal(size=clusters * size)
        a = rng.normal(scale=0.8, size=clusters)[labels]
        y = 1.0 + 2.0 * x + a + rng.normal(scale=0.5, size=len(x))
        design = numpy.column_stack([numpy.ones(len(x)), x])
        return design, y, labels

    def test_the_random_slope_reference_names_its_method(self):
        design, y, labels = self.grouped()
        covariance = numpy.array([[0.6, 0.1], [0.1, 0.2]])

        found = audit.Audit(
            design=design, values=y, clusters=labels, policy=self.policy(0)
        ).slope(0, 0.25, covariance, numpy.zeros(2))

        assert found["method"] == (
            "scipy.linalg.solve:dense_random_intercept_slope_covariance"
        )
        assert found["random_slope_position"] == 0
        assert found["random_effect_covariance"] == covariance.tolist()

    def test_the_reml_objective_must_agree_within_ten_tolerances(self):
        design, y, labels = self.grouped()
        rules = self.policy()
        names = mixed.Mixed.distinct(labels)
        system = mixed.Mixed(
            design=design, values=y, clusters=labels, labels=names
        ).gls(0.25, 0.64)
        beta = numpy.linalg.solve(system.information, system.vector)
        blocks = [
            0.25 * numpy.eye(int((labels == k).sum()))
            + 0.64 * numpy.ones(((labels == k).sum(),) * 2)
            for k in names
        ]
        checker = audit.Audit(
            design=design, values=y, clusters=labels, policy=rules
        )
        gap = checker.dense(blocks, beta, 0.0)[1]
        truth = gap if checker.dense(blocks, beta, gap)[1] < gap else -gap

        def check(offset):
            return checker.mirror(0.25, 0.64, beta, truth + offset)

        tolerance = rules.reference
        assert check(9.0 * tolerance)["passed"] is True
        assert check(10.5 * tolerance)["passed"] is False
