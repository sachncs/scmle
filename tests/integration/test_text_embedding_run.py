"""A project can encode its text columns with sentence embeddings."""

import importlib.util

import numpy
import pandas
import pytest
import support

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers is not installed",
)

VEHICLES = ["a fast car", "the truck is loud", "a slow bus", "the red train"]
FOOD = ["sweet apple", "the bread is warm", "ripe banana", "fresh cheese"]


class TestTextEmbeddingRun:
    """The text embedding run tests."""

    @staticmethod
    def reviews(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        label = rng.integers(0, 2, rows)
        texts = [
            f"{rng.choice(VEHICLES if y else FOOD)} number {i}"
            for i, y in enumerate(label)
        ]
        return pandas.DataFrame(
            {"text": texts, "size": rng.normal(size=rows), "y": label}
        )

    def test_embedded_text_trains_packages_and_predicts(self, tmp_path):
        frame = self.reviews()

        result = support.make_project(
            frame,
            "y",
            budget=300,
            directory=tmp_path,
            encoding="embedding",
        ).run()

        assert result.evaluation["metrics"]["roc_auc"] > 0.9
        fresh = self.reviews(50, seed=4).drop(columns="y")
        assert len(result.bundle.predict(fresh)) == 50
        assert "text" in result.bundle.features
