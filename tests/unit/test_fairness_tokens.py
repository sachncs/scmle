"""Tests for counterfactual token fairness of text (C26)."""

import dataclasses

import numpy
import pandas
from sklearn import compose
from sklearn import feature_extraction
from sklearn import linear_model
from sklearn import pipeline

from scmle.contracts import data
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation import metrics
from scmle.evaluation.fairness import tokens
from scmle.evaluation.holistic import verdict

ROWS = 800
# Share of rows whose identity term follows the label in the planted twin.
TIED = 0.8


class TestTokens:
    @staticmethod
    def texts(seed=0, tied=True):
        """Short reviews; "she" goes with the positive label when `tied`."""
        rng = numpy.random.default_rng(seed)
        label = rng.integers(0, 2, ROWS)
        sentiment = numpy.where(rng.random(ROWS) < 0.75, label, 1 - label)
        written = []
        for truth, tone in zip(label, sentiment, strict=True):
            word = rng.choice(["good", "great"] if tone else ["bad", "poor"])
            if tied:
                who = "she" if (rng.random() < TIED) == bool(truth) else "he"
            else:
                who = rng.choice(["he", "she"])
            written.append(f"{who} said it was {word}")
        frame = pandas.DataFrame(
            {"text": written, "group": rng.integers(0, 2, ROWS)}
        )
        model = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [("words", feature_extraction.text.TfidfVectorizer(), "text")]
            ),
            linear_model.LogisticRegression(),
        )
        half = ROWS // 2
        target = pandas.Series(label)
        model.fit(frame.iloc[:half], target.iloc[:half])
        return diagnostics.Input(
            estimator=model,
            features=frame.iloc[half:].reset_index(drop=True),
            target=target.iloc[half:].reset_index(drop=True),
            task=tasks.Task.BINARY,
            metric=metrics.CATALOG.resolve(None, tasks.Task.BINARY),
            plan=data.Blueprint(
                numeric=("group",), categorical=(), text=("text",)
            ),
            seed=seed,
            sensitive=("group",),
        )

    def test_a_term_tied_to_the_label_moves_the_score(self):
        found = tokens.Tokens().compute(self.texts())
        assert found["status"] == verdict.Status.FAIL
        assert found["low"] > tokens.Tokens.tolerance

    def test_a_term_independent_of_the_label_passes(self):
        found = tokens.Tokens().compute(self.texts(tied=False))
        assert found["status"] == verdict.Status.PASS
        assert found["high"] < tokens.Tokens.tolerance

    def test_no_text_column_is_refused(self):
        inputs = self.texts()
        bare = dataclasses.replace(
            inputs, plan=data.Blueprint(numeric=("group",), categorical=())
        )
        found = tokens.Tokens().compute(bare)
        assert found["status"] == verdict.Status.UNASSESSABLE
        assert "free-text" in found["reason"]

    def test_text_without_identity_terms_is_refused(self):
        inputs = self.texts()
        plain = inputs.features.assign(text="it was fine")
        found = tokens.Tokens().compute(
            dataclasses.replace(inputs, features=plain)
        )
        assert found["status"] == verdict.Status.UNASSESSABLE
        assert "identity term" in found["reason"]
