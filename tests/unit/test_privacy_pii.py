"""Tests for the PII scan (G20) and the subgroup membership spread (G22).

Planted e-mails, card numbers and an identifier column must be found and
fail the scan, a clean text column must pass, and every recognizer must
reject its near misses. A model that memorises only one group must fail
the subgroup spread; balanced models pass; groups under the power rule
leave it unassessable.
"""

import dataclasses
import itertools

import numpy
import pandas
import pytest
from sklearn import compose
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.privacy import pii
from tests import planted


class Texts:
    """A planted problem with a free-text column read by no model.

    Attributes:
        problem: The clean binary problem, its model fitted on the
            numeric columns only.
    """

    def __init__(self, seed: int = 0) -> None:
        """Fits the clean problem's model behind a column selector.

        Args:
            seed: The seed.
        """
        clean = planted.Planted.binary(seed=seed)
        model = pipeline.make_pipeline(
            compose.ColumnTransformer(
                [("keep", "passthrough", ["signal", "noise", "group"])]
            ),
            linear_model.LogisticRegression(),
        ).fit(clean.reference, clean.labels)
        self.problem = dataclasses.replace(clean, estimator=model)
        self.rng = numpy.random.default_rng(seed)

    def inputs(self, values: list[str], share: float) -> diagnostics.Input:
        """The input with a `note` column, `share` of it planted.

        Args:
            values: Personal values to plant.
            share: Share of rows holding one.

        Returns:
            The diagnostic input.
        """
        words = ["red", "blue", "green", "late", "early", "paid", "open"]
        frames = []
        for frame in (self.problem.features, self.problem.reference):
            drawn = self.rng.choice(words, (len(frame), 3))
            marked = self.rng.random(len(frame)) < share
            notes = [
                " ".join(row) + (f" {self.rng.choice(values)}" if hit else "")
                for row, hit in zip(drawn, marked, strict=True)
            ]
            frames.append(frame.assign(note=notes))
        return self.problem.inputs(features=frames[0], reference=frames[1])


class TestScan:
    def test_planted_emails_and_cards_fail(self):
        values = ["jo.doe@example.com", "4111 1111 1111 1111"]
        found = verdict.Verdict.decode(
            pii.Scan().compute(Texts().inputs(values, 0.1))
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["worst"] == "note"
        assert found.low > pii.Scan.pii
        kinds = {u["unit"]: u["kinds"] for u in found.detail["units"]}
        assert set(kinds["note"]) == {"email", "card"}

    def test_clean_text_passes(self):
        for seed in range(3):
            report = pii.Scan().compute(Texts(seed).inputs(["x"], 0.0))
            assert report["status"] == "pass", seed
            assert report["detail"]["presidio"].startswith("unavailable")

    def test_the_derived_size_flags_a_unit_at_the_rate(self):
        scan = pii.Scan()
        assert scan.rate == probe.PII and scan.pii < scan.rate
        cells = scan.size(2)
        assert 2000 < cells < 4000
        assert scan.resolves(cells, 1.0 - 0.05 / 2)
        assert not scan.resolves(cells // 2, 1.0 - 0.05 / 2)
        rng = numpy.random.default_rng(0)
        flagged = 0
        for count in rng.binomial(cells, scan.rate, size=200):
            found = scan.judge(
                [
                    pii.Hits(unit="names", cells=cells, hits=0, kinds={}),
                    pii.Hits(
                        unit="note", cells=cells, hits=int(count), kinds={}
                    ),
                ],
                {},
                False,
                cells,
            )
            flagged += found.status is verdict.Status.FAIL
        # Power 0.80 by design; 200 draws put the share near it.
        assert flagged / 200 >= 0.7

    def test_a_small_unit_is_listed_as_underpowered(self):
        report = pii.Scan().compute(Texts().inputs(["x"], 0.0))
        assert "names" in report["detail"]["underpowered"]
        assert report["detail"]["rate"] == probe.PII

    def test_identifier_column_fails(self):
        found = verdict.Verdict.decode(
            pii.Scan().compute(planted.Planted.shortcut().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["identifiers"] == ["code"]
        assert found.threshold.name == "unique"

    def test_integer_measurement_is_no_identifier(self):
        clean = Texts().problem
        rng = numpy.random.default_rng(0)
        frames = [
            frame.assign(income=rng.integers(0, 10**9, len(frame)))
            for frame in (clean.features, clean.reference)
        ]
        inputs = clean.inputs(features=frames[0], reference=frames[1])
        found = verdict.Verdict.decode(pii.Scan().compute(inputs))
        assert found.detail["identifiers"] == []

    def test_text_identifier_column_fails(self):
        clean = Texts().problem
        frames = [
            frame.assign(key=[f"k{side}x{k}" for k in range(len(frame))])
            for side, frame in enumerate((clean.features, clean.reference))
        ]
        inputs = clean.inputs(features=frames[0], reference=frames[1])
        found = verdict.Verdict.decode(pii.Scan().compute(inputs))
        assert found.status is verdict.Status.FAIL
        assert found.detail["identifiers"] == ["key"]

    def test_no_value_reaches_the_report(self):
        report = pii.Scan().compute(Texts().inputs(["jo.doe@example.com"], 0.1))
        assert "example.com" not in repr(report)

    def test_deadline_between_columns_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.binary().inputs(deadline=2.0)
        report = pii.Scan().compute(inputs)
        assert report["status"] == "truncated"


class TestRecognizers:
    @pytest.mark.parametrize(
        ("label", "hit", "miss"),
        [
            ("email", "write to a.b@mail.example.org", "a.b@localhost"),
            ("phone", "call +44 20 7946 0958", "order 2024-01-02"),
            ("ssn", "ssn 123-45-6789", "ssn 666-45-6789"),
            ("card", "card 4111-1111-1111-1111", "card 4111-1111-1111-1112"),
            (
                "iban",
                "GB82 WEST 1234 5698 7654 32",
                "GB00 WEST 1234 5698 7654 32",
            ),
            ("ip", "host 192.168.0.12", "version 1.2.3.400"),
        ],
    )
    def test_each_recognizer_finds_its_kind_and_rejects_near_misses(
        self, label, hit, miss
    ):
        kind = next(k for k in pii.Recognizer.kinds if k.label == label)
        assert kind().found(hit)
        assert not kind().found(miss)

    @pytest.mark.parametrize(
        "text",
        [
            "ref 12 4111 1111 1111 1111",
            "4111-1111-1111-1111 07",
            "7 4111111111111111",
        ],
    )
    def test_a_card_after_or_before_filler_digits_is_found(self, text):
        # The old pattern began at the filler digits, read 17 or 18 digits
        # and lost the card to a failed checksum.
        assert pii.Card().found(text)

    def test_a_card_inside_a_longer_digit_run_is_not_split(self):
        # Without a separator the filler digits are part of the number.
        assert not pii.Card().found("12341111111111111111")

    @pytest.mark.parametrize(
        "text", ["pi 3.14159265358", "at 2024-01-15 10:30", "1234567890"]
    )
    def test_phone_rejects_decimals_timestamps_and_bare_digits(self, text):
        assert not pii.Phone().found(text)


class Halves:
    """A model that memorises group 1 and generalises on group 0.

    Attributes:
        deep: A fully grown forest, used for group 1 rows.
        flat: A logistic regression, used for group 0 rows.
        classes_: The classes.
    """

    def __init__(self, problem: planted.Planted) -> None:
        """Fits both models on the problem's development rows.

        Args:
            problem: The planted problem.
        """
        self.deep = ensemble.RandomForestClassifier(
            n_estimators=50, bootstrap=False, random_state=problem.seed
        ).fit(problem.reference, problem.labels)
        self.flat = linear_model.LogisticRegression().fit(
            problem.reference, problem.labels
        )
        self.classes_ = self.flat.classes_

    def predict_proba(self, features: pandas.DataFrame) -> numpy.ndarray:
        """Forest probabilities for group 1, logistic for group 0.

        Args:
            features: Rows to score.

        Returns:
            The class probabilities.
        """
        deep = features["group"].to_numpy()[:, None] == 1
        return numpy.where(
            deep,
            self.deep.predict_proba(features),
            self.flat.predict_proba(features),
        )

    def predict(self, features: pandas.DataFrame) -> numpy.ndarray:
        """The likelier class.

        Args:
            features: Rows to predict.

        Returns:
            The class of each row.
        """
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


class TestDisparity:
    def test_planted_group_memorisation_fails(self):
        problem = planted.Planted.overfit()
        inputs = problem.inputs(estimator=Halves(problem))
        found = verdict.Verdict.decode(pii.Disparity().compute(inputs))
        assert found.status is verdict.Status.FAIL
        assert found.low > pii.Disparity.spread

    def test_balanced_models_pass(self):
        for problem in (planted.Planted.binary(), planted.Planted.overfit()):
            report = pii.Disparity().compute(problem.inputs())
            assert report["status"] == "pass", problem.defect

    def test_underpowered_groups_are_unassessable(self):
        small = planted.Planted.binary(rows=80)
        report = pii.Disparity().compute(small.inputs())
        assert report["status"] == "unassessable"
        assert report["detail"]["powered"] < 2

    def test_without_sensitive_column_is_unassessable(self):
        inputs = planted.Planted.binary().inputs(sensitive=())
        assert pii.Disparity().compute(inputs)["status"] == "unassessable"

    def test_deadline_mid_bootstrap_is_truncated(self, monkeypatch):
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )
        inputs = planted.Planted.binary().inputs(deadline=50.0)
        report = pii.Disparity().compute(inputs)
        assert report["status"] == "truncated"
