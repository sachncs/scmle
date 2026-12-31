"""The decision report builders: policy value, fairness and the rollout design."""

from fractions import Fraction

import numpy
import pandas

import scmle.assurance.charter.decision
from scmle.assurance.framing import costs
from scmle.decision import reports
from scmle.decision import rollout
from tests.unit.test_charter_contracts import CharterContracts


class TestDecisionReports:
    """The decision reports tests."""

    @staticmethod
    def layer(fairness=(), plan=None):
        return scmle.assurance.charter.decision.Layer(
            model=scmle.assurance.charter.decision.Policy(unit="EUR"),
            fairness=fairness,
            rollout=plan,
        )

    @staticmethod
    def plan():
        return scmle.assurance.charter.decision.Experiment(
            unit="user",
            primary="conv",
            assignment=0.5,
            delta=0.05,
            tolerance=0.02,
            limit=500,
            promotion=Fraction(1, 20),
            rollback=Fraction(1, 20),
        )

    @staticmethod
    def charter(**kwargs):
        human = (costs.Basis.HUMAN,) * 4
        model = costs.Tariff(
            c_00=0.0,
            c_01=2.0,
            c_10=1.0,
            c_11=0.0,
            low=0.1,
            high=0.5,
            sources=human,
            basis=costs.Basis.HUMAN,
        )
        return CharterContracts.make_charter(
            costs=model, decision=TestDecisionReports.layer(**kwargs)
        )

    def test_without_a_randomized_log_the_value_is_not_assessable(self):
        found = reports.Analysis(layer=self.layer()).value(
            numpy.ones(5), numpy.ones(5), None, None
        )
        assert found["status"] == reports.NOT_ASSESSABLE
        assert "never estimated" in found["reason"]

    def test_bad_propensities_are_refused_not_clipped(self):
        found = reports.Analysis(layer=self.layer()).value(
            numpy.ones(4),
            numpy.ones(4),
            numpy.ones(4),
            numpy.array([0.5, 1, 0.5, 0.5]),
        )
        assert found["status"] == reports.NOT_ASSESSABLE

    def test_a_randomized_log_gives_a_value_near_the_truth(self):
        rng = numpy.random.default_rng(0)
        n = 4000
        logged = (rng.random(n) < 0.5).astype(float)
        outcome = (rng.random(n) < 0.3 + 0.2 * logged).astype(float)
        acts = numpy.ones(n)  # treat everyone: true value 0.5
        found = reports.Analysis(layer=self.layer()).value(
            acts, outcome, logged, numpy.full(n, 0.5)
        )
        assert found["status"] == "issued"
        low, high = found["interval"]
        assert low < 0.5 < high

    def test_fairness_reports_each_constraint_and_missing_columns(self):
        rng = numpy.random.default_rng(1)
        n = 600
        frame = pandas.DataFrame({"g": rng.choice(["a", "b"], n)})
        outcome = (rng.random(n) < 0.5).astype(float)
        acts = (rng.random(n) < 0.5).astype(float)
        items = (
            scmle.assurance.charter.decision.Constraint(
                attribute="g",
                criterion="demographic_parity",
                gap=0.3,
                mechanism="reweighing",
            ),
            scmle.assurance.charter.decision.Constraint(
                attribute="absent",
                criterion="demographic_parity",
                gap=0.3,
                mechanism="reweighing",
            ),
        )
        found = reports.Analysis(layer=self.layer(items)).fairness(
            frame, outcome, acts, 0.05
        )
        assert found[0]["attribute"] == "g" and found[0]["status"] in {
            "satisfied",
            "not_satisfied",
        }
        assert found[1]["status"] == reports.NOT_ASSESSABLE

    def test_the_rollout_design_has_a_hashed_log_and_no_assignments(self):
        built = reports.Summary(charter=self.charter(plan=self.plan())).plan(
            0.4
        )
        record, log = built
        assert record["ran"] is False and record["fixed_horizon_rows"] > 0
        assert record["expected_sample_number"] is not None
        assert log.verify() and len(log.rows) == 1
        assert log.rows[0]["body"]["plan_hash"] == record["plan_hash"]
        assert isinstance(log, rollout.Journal)

    def test_no_rollout_plan_means_no_design_and_no_room_means_no_size(self):
        assert reports.Summary(charter=self.charter()).plan(0.4) is None
        record, ignored = reports.Summary(
            charter=self.charter(plan=self.plan())
        ).plan(0.99)
        assert record["fixed_horizon_rows"] is None
