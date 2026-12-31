"""Tests for the released-table attacks G17 and G18 (`synthetic`).

G17: twenty training rows written fifty times; a generator that copies
rows in proportion to how often it saw them must fail, one that copies
distinct rows evenly must pass. G18: a release made of the training rows
with 0.01 SD noise plus 5% verbatim copies must fail, a fresh sample from
the same distribution must pass (section 2.7's planted designs). Without
a release either is unassessable.
"""

import numpy
import pandas
from sklearn import linear_model

from scmle.contracts import tasks
from scmle.evaluation.privacy import synthetic
from tests import planted


class Source:
    """Rows of three numeric quasi-identifiers and a sensitive level."""

    def rows(self, count: int, seed: int) -> pandas.DataFrame:
        """Draws rows.

        Args:
            count: Rows.
            seed: The seed.

        Returns:
            Columns a, b, c (normal) and s (one of five levels of a).
        """
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            rng.normal(size=(count, 3)), columns=list("abc")
        )
        frame["s"] = numpy.digitize(
            frame["a"] + rng.normal(0, 0.5, count), [-1.0, -0.3, 0.3, 1.0]
        )
        return frame

    def problem(
        self, reference: pandas.DataFrame, seed: int = 0
    ) -> planted.Planted:
        """The diagnostic problem around some development rows.

        Args:
            reference: The development (training) rows.
            seed: The seed of the held-out rows.

        Returns:
            A problem whose model is irrelevant to the release probes.
        """
        held = self.rows(len(reference), seed + 100)
        labels = (reference["a"] > 0).astype(int)
        model = linear_model.LogisticRegression().fit(reference, labels)
        return planted.Planted(
            estimator=model,
            reference=reference.reset_index(drop=True),
            labels=labels.reset_index(drop=True),
            features=held,
            target=(held["a"] > 0).astype(int),
            task=tasks.Task.BINARY,
            seed=seed,
        )

    def duplicated(self) -> pandas.DataFrame:
        """400 distinct rows, 20 of them written 50 times.

        Returns:
            The training rows.
        """
        base = self.rows(400, 0)
        return pandas.concat(
            [base, base.iloc[numpy.repeat(numpy.arange(20), 49)]],
            ignore_index=True,
        )


class TestExtraction:
    def test_copies_driven_by_duplication_fail(self):
        train = Source().duplicated()
        rng = numpy.random.default_rng(1)
        released = train.iloc[rng.choice(len(train), 500)]
        probe = synthetic.Extraction(table=released)
        found = probe.compute(Source().problem(train).inputs())
        assert found["status"] == "fail"
        assert found["detail"]["slope"] > 0

    def test_copies_stored_with_another_numeric_dtype_fail(self):
        train = Source().duplicated()
        # An integer column that follows each row, so duplicates agree.
        train["age"] = train["a"].rank(method="dense").astype(int) + 17
        rng = numpy.random.default_rng(1)
        released = train.iloc[rng.choice(len(train), 500)]
        probe = synthetic.Extraction(table=released.astype({"age": float}))
        found = probe.compute(Source().problem(train).inputs())
        assert found["detail"]["extracted"] > 0
        assert found["status"] == "fail"
        assert found["detail"]["slope"] > 0

    def test_even_copies_of_distinct_rows_pass(self):
        train = Source().duplicated()
        distinct = train.drop_duplicates()
        rng = numpy.random.default_rng(1)
        released = distinct.iloc[rng.choice(len(distinct), 500)]
        probe = synthetic.Extraction(table=released)
        found = probe.compute(Source().problem(train).inputs())
        assert found["status"] == "pass"

    def test_rows_seen_equally_often_are_unassessable(self):
        train = Source().rows(400, 0)
        probe = synthetic.Extraction(table=train.iloc[:100])
        found = probe.compute(Source().problem(train).inputs())
        assert found["status"] == "unassessable"
        assert "equally often" in found["reason"]

    def test_no_release_is_unassessable(self):
        train = Source().rows(400, 0)
        found = synthetic.Extraction().compute(Source().problem(train).inputs())
        assert found["status"] == "unassessable"


class TestDisclosure:
    def build(self, released: pandas.DataFrame) -> synthetic.Disclosure:
        """The probe of a release over a, b, c with secret s.

        Args:
            released: The released table.

        Returns:
            The probe.
        """
        return synthetic.Disclosure(
            table=released, quasi=("a", "b", "c"), attribute="s"
        )

    def test_a_noisy_copy_of_the_training_rows_fails(self):
        train = Source().rows(600, 0)
        rng = numpy.random.default_rng(2)
        released = train.copy()
        released[list("abc")] += rng.normal(0, 0.01, (len(train), 3))
        copies = train.iloc[rng.choice(len(train), 30, replace=False)]
        released = pandas.concat([released, copies], ignore_index=True)
        found = self.build(released).compute(Source().problem(train).inputs())
        assert found["status"] == "fail"
        assert found["low"] > 0
        assert found["detail"]["attacks"][0]["low"] == found["low"]

    def test_a_fresh_sample_passes(self):
        train = Source().rows(600, 0)
        released = Source().rows(600, 7)
        found = self.build(released).compute(Source().problem(train).inputs())
        assert found["status"] == "pass"
        attacks = {a["attack"] for a in found["detail"]["attacks"]}
        assert attacks == {"singling", "linkability", "inference"}

    def test_without_quasi_identifiers_is_unassessable(self):
        train = Source().rows(200, 0)
        probe = synthetic.Disclosure(table=train)
        found = probe.compute(Source().problem(train).inputs())
        assert found["status"] == "unassessable"
