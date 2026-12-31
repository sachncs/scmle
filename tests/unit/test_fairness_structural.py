"""Tests for counterfactual fairness through a declared graph (C23)."""

from sklearn import compose
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation.fairness import individual
from scmle.evaluation.fairness import settings
from scmle.evaluation.fairness import structural
from scmle.evaluation.holistic import verdict
from tests import planted

COLUMNS = ["signal", "noise", "zip"]


CAUSED = settings.Settings(graph={"zip": ("group",)})
APART = settings.Settings(graph={"zip": ("signal",), "group": ()})


class TestStructural:
    @staticmethod
    def proxy(seed=0, caused=True):
        """A model reading `zip` only, which `group` causes when `caused`."""
        draw = planted.Draw(seed, planted.ROWS)
        rows = len(draw.frame)
        noise = draw.rng.normal(0, 1, rows)
        draw.frame["zip"] = 2.0 * draw.frame.group * caused + noise
        target = draw.label(0.5, 0.8 * (draw.frame.zip - draw.frame.zip.mean()))
        model = pipeline.make_pipeline(
            compose.ColumnTransformer([("keep", "passthrough", COLUMNS)]),
            linear_model.LogisticRegression(),
        )
        return planted.Planted.split(draw, target, model, columns=("zip",))

    def test_a_proxy_the_group_causes_changes_decisions(self):
        inputs = self.proxy().inputs()
        found = structural.Structural(CAUSED).compute(inputs)
        flipped = individual.Counterfactual().compute(inputs)
        assert found["status"] == verdict.Status.FAIL
        assert found["statistic"] >= 0.2
        # The flip test cannot see the proxy (the C21 limit).
        assert flipped["statistic"] == 0.0

    def test_a_model_reading_nothing_the_group_causes_passes(self):
        found = structural.Structural(APART).compute(
            self.proxy(caused=False).inputs()
        )
        assert found["status"] == verdict.Status.PASS
        assert found["statistic"] == 0.0

    def test_no_declared_graph_is_refused_by_name(self):
        found = structural.Structural().compute(self.proxy().inputs())
        assert found["status"] == verdict.Status.UNASSESSABLE
        assert "fairness.graph" in found["reason"]

    def test_a_cycle_is_refused(self):
        cycle = settings.Settings(graph={"zip": ("group",), "group": ("zip",)})
        found = structural.Structural(cycle).compute(self.proxy().inputs())
        assert found["status"] == verdict.Status.UNASSESSABLE
        assert "cycle" in found["reason"]

    def test_a_graph_without_the_sensitive_column_is_refused(self):
        other = settings.Settings(graph={"zip": ("signal",)})
        found = structural.Structural(other).compute(self.proxy().inputs())
        assert found["status"] == verdict.Status.UNASSESSABLE

    def test_an_intervention_keeps_the_noise(self):
        problem = self.proxy()
        fitted = structural.Equations.fit(CAUSED.graph, problem.reference)
        rows = problem.features
        moved = fitted.intervene(rows, "group", 1)
        same = rows["group"] == 1
        assert (moved.loc[same, "zip"] - rows.loc[same, "zip"]).abs().max() < (
            1e-9
        )
        assert (moved["signal"] == rows["signal"]).all()
