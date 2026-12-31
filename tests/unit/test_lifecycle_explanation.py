"""Explanation stability must measure something for every explained sample."""

from __future__ import annotations

import numpy
import pandas
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from scmle.contracts import errors
from scmle.explainability import quality
from scmle.pipeline.kinds import explanation

NAMES = tuple(f"f{index}" for index in range(5))


class Constant:
    """A model whose probabilities never move."""

    def predict_proba(self, frame):
        return numpy.full((len(frame), 2), 0.5)


class Fitted:
    """An estimator behind the package's frame-reading interface."""

    def __init__(self, estimator):
        self.estimator = estimator

    def predict_proba(self, frame):
        return self.estimator.predict_proba(frame.to_numpy())


class Witness:
    """A preparer whose reference always names the first feature."""

    def corroborate(self, sample, feature_names):
        return quality.Truth(
            method="finite_difference_local_attribution",
            reference="f0 is the class by construction",
            features=("f0",),
            overlap=0.0,
        )


class Blind:
    """A preparer that holds no independent reference."""

    def corroborate(self, sample, feature_names):
        return None


class Stub:
    """The parts of a verified package that `explain` reads."""

    modality = "tabular"
    names = NAMES

    def __init__(self, model, adapter=None):
        self.model = model
        self.adapter = Blind() if adapter is None else adapter

    def tabulate(self, samples):
        return pandas.DataFrame(list(samples), columns=list(NAMES))


class TestLifecycleExplanation:
    """The lifecycle explanation tests."""

    @staticmethod
    def rows():
        """A seeded feature table with a two-feature linear signal."""
        generator = numpy.random.default_rng(0)
        table = generator.normal(size=(200, len(NAMES)))
        labels = (table[:, 0] + 0.5 * table[:, 1] > 0).astype(int)
        return table, labels

    @pytest.mark.parametrize(
        "estimator",
        [
            RandomForestClassifier(50, random_state=0),
            HistGradientBoostingClassifier(),
        ],
    )
    def test_a_piecewise_constant_model_does_not_pass_vacuously(
        self, estimator
    ):
        """Samples whose attributions are all zero are reported and fail."""
        table, labels = self.rows()
        estimator.fit(table, labels)

        found = explanation.Explainer(model=Stub(Fitted(estimator))).explain(
            table[:20]
        )

        stability = found["stability"]
        assert stability["uninformative"] > 0
        assert stability["informative"] is False
        assert stability["passed"] is False

    def test_a_smooth_model_is_informative_for_every_sample(self):
        """A logistic model has non-zero attributions everywhere and passes."""
        table, labels = self.rows()
        estimator = LogisticRegression().fit(table, labels)

        found = explanation.Explainer(model=Stub(Fitted(estimator))).explain(
            table[:20]
        )

        stability = found["stability"]
        assert stability["uninformative"] == 0
        assert stability["informative"] is True
        assert stability["passed"] is (
            stability["score"] >= explanation.THRESHOLD
        )

    def test_independent_references_need_informative_attributions(self):
        """A constant model cannot satisfy the independent ground-truth option."""
        table = self.rows()[0]

        explainer = explanation.Explainer(model=Stub(Constant(), Witness()))
        found = explainer.explain(table[:4])
        assert found["independent_ground_truth"]["passed"] is True
        assert found["stability"]["uninformative"] == 4

        with pytest.raises(errors.InputError, match="informative"):
            explainer.explain(table[:4], independent=True)
