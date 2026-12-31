"""Probe frames keep a dtype the model accepts on integer features.

The pairwise interaction diagnostic once wrote a fractional median into an
int64 column with `.loc[:, column] = value`, which pandas 3 refuses with
"Invalid value '112894.5' for dtype 'int64'" (seen on OpenML philippine).
Each explainability helper that writes probe values into a copy of the
evaluation rows is exercised here on integer features whose probe values
are fractional.
"""

import numpy
import pandas
import test_diagnostics

from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.explainability import dependence
from scmle.explainability import interaction
from scmle.explainability import local
from scmle.preparation import preprocessing


class TestPairwise:
    """The pairwise tests."""

    @staticmethod
    def integral(task, rows=600):
        """Inputs whose numeric features are int64 with fractional medians.

        An even number of evaluation rows drawn from a wide integer range makes
        the median a midpoint between two integers almost surely, and the
        0.05..0.95 quantile grid of partial dependence fractional as well.
        """
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "signal": rng.integers(
                    0, 250_000, size=rows, dtype=numpy.int64
                ),
                "noise": rng.integers(0, 1_000, size=rows, dtype=numpy.int64),
                "group": rng.choice(["a", "b", "c"], rows),
            }
        )
        scaled = (frame.signal - 125_000) / 70_000
        if task is tasks.Task.REGRESSION:
            target = pandas.Series(3 * scaled + rng.normal(0, 0.2, rows))
            adapter = test_diagnostics.REGISTRY.get("ridge")
        else:
            labels = (scaled + rng.normal(0, 0.5, rows) > 0).astype(int)
            target = pandas.Series(labels)
            adapter = test_diagnostics.REGISTRY.get("logistic_regression")
        split = rows // 2
        plan = test_diagnostics.PLAN
        model = (
            preprocessing.Candidate(plan=plan)
            .instantiate(adapter, task, 0)
            .fit(frame.iloc[:split], target.iloc[:split])
        )
        metric = metrics.CATALOG.resolve(None, task)
        return diagnostics.Input(
            estimator=model,
            features=frame.iloc[split:],
            target=target.iloc[split:],
            task=task,
            metric=metric,
            plan=plan,
            seed=0,
        )

    def test_integral_inputs_have_fractional_medians(self):
        inputs = self.integral(tasks.Task.REGRESSION)
        sample = inputs.features.head(interaction.MAX_INTERACTION_ROWS)

        assert str(sample["noise"].dtype) == "int64"
        median = float(sample["noise"].median())
        assert median != int(median)

    def test_pairwise_interaction_accepts_int64_features(self):
        for task in (tasks.Task.REGRESSION, tasks.Task.BINARY):
            inputs = self.integral(task)

            report = interaction.Pairwise().compute(inputs)

            assert report["features_considered"] == ["signal", "noise"]
            assert len(report["features"]) == 1
            strength = report["features"][0]["mean_absolute_interaction"]
            assert numpy.isfinite(strength) and strength >= 0.0

    def test_pairwise_probe_holds_the_exact_median_not_a_truncation(self):
        inputs = self.integral(tasks.Task.REGRESSION)
        sample = inputs.features.head(interaction.MAX_INTERACTION_ROWS).copy()
        median = float(sample["noise"].median())
        seen = []

        class Recorder:
            def predict(self, frame):
                seen.append(frame)
                return numpy.zeros(len(frame))

        recorded = diagnostics.Input(
            estimator=Recorder(),
            features=inputs.features,
            target=inputs.target,
            task=inputs.task,
            metric=inputs.metric,
            plan=inputs.plan,
            seed=0,
        )
        interaction.Pairwise().interact(
            recorded,
            sample,
            {"signal": float(sample["signal"].median()), "noise": median},
            ("signal", "noise"),
        )

        probed = seen[1]["noise"]
        assert (probed == median).all()
        assert str(probed.dtype) == "float64"
        assert str(sample["noise"].dtype) == "int64"

    def test_partial_dependence_accepts_int64_features(self):
        for task in (tasks.Task.REGRESSION, tasks.Task.BINARY):
            inputs = self.integral(task)

            report = dependence.Dependence().compute(inputs)["features"]

            grid = report["signal"]["grid"]
            assert any(value != int(value) for value in grid)
            assert all(
                numpy.isfinite(value)
                for value in report["signal"]["mean_prediction"]
            )

    def test_occlusion_accepts_int64_features(self):
        inputs = self.integral(tasks.Task.REGRESSION)
        rows = inputs.features.head(5)
        background = inputs.features.iloc[5:25]
        explainer = local.Occlusion(
            inputs.estimator.predict, ["signal", "noise"]
        )

        table = explainer.explain(rows, background)

        assert numpy.isfinite(table[["signal", "noise"]].to_numpy()).all()
