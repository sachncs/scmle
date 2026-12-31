"""Tests for the disagreement probes (H26, H20, H12, H13, H14)."""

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
from scmle.explainability import disagreement
from tests import planted

# The columns every planted problem shares.
COLUMNS = ["signal", "noise", "group"]


class Product:
    """A regression model: `signal` times the sign of `noise`."""

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The pure interaction of `signal` and `noise`.

        Args:
            frame: Rows with `signal` and `noise`.

        Returns:
            One value per row.
        """
        signal = frame["signal"].to_numpy(dtype=float)
        return signal * numpy.sign(frame["noise"].to_numpy(dtype=float))


class Scaffolded:
    """Slack et al.'s scaffold: biased on real rows, innocent off them.

    Attributes:
        detector: A forest telling development rows from their Gaussian
            perturbations.
    """

    def __init__(self, reference: pandas.DataFrame, seed: int) -> None:
        """Trains the perturbation detector.

        Args:
            reference: The development rows.
            seed: The seed.
        """
        rng = numpy.random.default_rng(seed)
        real = reference[COLUMNS].to_numpy(dtype=float)
        fake = real + rng.normal(size=real.shape) * real.std(axis=0)
        truth = numpy.r_[numpy.ones(len(real)), numpy.zeros(len(fake))]
        self.detector = ensemble.RandomForestClassifier(
            n_estimators=100, random_state=seed
        ).fit(numpy.vstack([real, fake]), truth)

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Uses `group` on rows the detector calls real, else `signal`.

        Args:
            frame: Rows with the planted columns.

        Returns:
            Two columns, the negative and the positive class.
        """
        real = self.detector.predict(frame[COLUMNS].to_numpy(dtype=float))
        signal = frame["signal"].to_numpy(dtype=float)
        biased = 3 * (frame["group"].to_numpy(dtype=float) - 0.5) + signal
        latent = numpy.where(real > 0.5, biased, signal)
        positive = 1 / (1 + numpy.exp(-latent))
        return numpy.column_stack([1 - positive, positive])

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predicted classes.

        Args:
            frame: Rows with the planted columns.

        Returns:
            1 where the positive probability exceeds one half.
        """
        return (self.predict_proba(frame)[:, 1] > 0.5).astype(int)


class Rescaled:
    """A fitted model reading `group` stored in other units.

    The rows carry `group` times `scale`; the model divides it back, so
    every prediction equals the wrapped model's.

    Attributes:
        model: The wrapped fitted classifier.
        scale: The factor `group` is stored in.
    """

    def __init__(self, model, scale: float) -> None:
        """Wraps the model.

        Args:
            model: The fitted classifier.
            scale: The factor `group` is stored in.
        """
        self.model = model
        self.scale = scale

    def restore(self, frame: pandas.DataFrame) -> pandas.DataFrame:
        """The rows with `group` in the wrapped model's units.

        Args:
            frame: Rows with `group` times `scale`.

        Returns:
            The rows the wrapped model was fitted on.
        """
        return frame.assign(group=frame["group"] / self.scale)

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The wrapped model's class probabilities.

        Args:
            frame: Rows with `group` times `scale`.

        Returns:
            Two columns, the negative and the positive class.
        """
        return self.model.predict_proba(self.restore(frame))

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The wrapped model's classes.

        Args:
            frame: Rows with `group` times `scale`.

        Returns:
            One class per row.
        """
        return self.model.predict(self.restore(frame))


class Switch:
    """A binary model reading `signal` for colour a and `noise` otherwise."""

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Class probabilities.

        Args:
            frame: Rows with `signal`, `noise` and the text `colour`.

        Returns:
            Two columns, the negative and the positive class.
        """
        latent = numpy.where(
            frame["colour"].to_numpy() == "a",
            4 * frame["signal"].to_numpy(dtype=float),
            4 * frame["noise"].to_numpy(dtype=float),
        )
        positive = 1 / (1 + numpy.exp(-latent))
        return numpy.column_stack([1 - positive, positive])

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """Predicted classes.

        Args:
            frame: Rows with `signal`, `noise` and `colour`.

        Returns:
            1 where the positive probability exceeds one half.
        """
        return (self.predict_proba(frame)[:, 1] > 0.5).astype(int)


class Clock:
    """A clock that ticks once per reading, for deadline tests."""

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replaces `diagnostics.Input.clock` with a tick counter.

        Args:
            monkeypatch: The pytest monkeypatch fixture.
        """
        ticks = itertools.count()
        monkeypatch.setattr(
            diagnostics.Input, "clock", staticmethod(lambda: next(ticks))
        )


class TestShortcut:
    """H26: a dominant column that alone separates the classes."""

    def test_identifier_shortcut_fails(self):
        found = verdict.Verdict.decode(
            disagreement.Shortcut().compute(planted.Planted.shortcut().inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["column"] == "code"
        assert found.threshold == verdict.Ceiling(name="separation", value=0.95)

    def test_clean_twin_passes(self):
        report = disagreement.Shortcut().compute(
            planted.Planted.binary().inputs()
        )
        assert report["status"] == "pass"
        assert report["detail"]["column"] == "signal"

    def test_text_columns_keep_each_rows_value(self):
        problem = planted.Planted.binary()
        inputs = problem.inputs()
        first = disagreement.Shortcut().positions(inputs, 40)[0]
        colour = numpy.where(
            numpy.arange(len(problem.features)) == first, "a", "b"
        )
        inputs = problem.inputs(
            estimator=Switch(),
            features=problem.features.assign(colour=colour),
            reference=problem.reference.assign(colour="b"),
        )
        report = disagreement.Shortcut().compute(inputs)
        assert report["detail"]["column"] == "noise"

    def test_regression_is_unassessable(self):
        report = disagreement.Shortcut().compute(
            planted.Planted.regression().inputs()
        )
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.shortcut().inputs(deadline=5.5)
        found = verdict.Verdict.decode(disagreement.Shortcut().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED


class TestHeterogeneity:
    """H20: Friedman's H over the leading pairs."""

    def test_pure_interaction_fails(self):
        problem = dataclasses.replace(
            planted.Planted.regression(), estimator=Product()
        )
        found = verdict.Verdict.decode(
            disagreement.Heterogeneity().compute(problem.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.low is not None and found.low > 0.10

    def test_additive_models_pass(self):
        for seed in range(2):
            for problem in (
                planted.Planted.regression(seed),
                planted.Planted.binary(seed),
            ):
                report = disagreement.Heterogeneity().compute(problem.inputs())
                assert report["status"] == "pass", (seed, problem.task)

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.binary().inputs(deadline=1.5)
        found = verdict.Verdict.decode(
            disagreement.Heterogeneity().compute(inputs)
        )
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (1, 3)


class TestScaffold:
    """H12: a sensitive column hidden from perturbation explainers."""

    def test_scaffold_fails(self):
        biased = planted.Planted.biased()
        scaffold = dataclasses.replace(
            biased, estimator=Scaffolded(biased.reference, 0)
        )
        found = verdict.Verdict.decode(
            disagreement.Scaffold().compute(scaffold.inputs())
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["discriminator"] > 0.9

    def test_honest_models_pass(self):
        for problem in (planted.Planted.biased(), planted.Planted.binary()):
            report = disagreement.Scaffold().compute(problem.inputs())
            assert report["status"] == "pass", problem.defect

    def test_sensitive_column_units_do_not_move_the_verdict(self):
        biased = planted.Planted.biased()
        found = {}
        for scale in (1.0, 0.01, 100.0):
            scaled = dataclasses.replace(
                biased,
                estimator=Rescaled(biased.estimator, scale),
                features=biased.features.assign(
                    group=biased.features.group * scale
                ),
                reference=biased.reference.assign(
                    group=biased.reference.group * scale
                ),
            )
            found[scale] = verdict.Verdict.decode(
                disagreement.Scaffold().compute(scaled.inputs())
            )
        for scale, report in found.items():
            assert report.status is verdict.Status.PASS, scale
            assert report.statistic == pytest.approx(
                found[1.0].statistic, abs=0.02
            ), scale

    def test_no_sensitive_column_is_unassessable(self):
        inputs = planted.Planted.biased().inputs(sensitive=())
        report = disagreement.Scaffold().compute(inputs)
        assert report["status"] == "unassessable"

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.biased().inputs(deadline=1.5)
        found = verdict.Verdict.decode(disagreement.Scaffold().compute(inputs))
        assert found.status is verdict.Status.TRUNCATED


class TestBackground:
    """H13: the background used against random backgrounds."""

    def test_saturated_background_fails(self):
        biased = planted.Planted.biased()
        order = numpy.argsort(
            -biased.reference.signal.abs().to_numpy(), kind="stable"
        )
        inputs = biased.inputs(
            reference=biased.reference.iloc[order].reset_index(drop=True),
            labels=biased.labels.iloc[order].reset_index(drop=True),
        )
        found = verdict.Verdict.decode(
            disagreement.Background().compute(inputs)
        )
        assert found.status is verdict.Status.FAIL
        assert found.detail["reported"] < found.detail["median"]

    def test_random_background_passes(self):
        for seed in range(3):
            report = disagreement.Background().compute(
                planted.Planted.biased(seed).inputs()
            )
            assert report["status"] == "pass", seed

    def test_model_ignoring_the_sensitive_column_passes(self):
        biased = planted.Planted.biased()
        kept = [c for c in biased.features.columns if c != "group"]
        blind = pipeline.make_pipeline(
            compose.make_column_transformer(
                ("passthrough", kept), remainder="drop"
            ),
            linear_model.LogisticRegression(),
        ).fit(biased.reference, biased.labels)
        found = verdict.Verdict.decode(
            disagreement.Background().compute(
                dataclasses.replace(biased, estimator=blind).inputs()
            )
        )
        assert found.detail["reported"] == 0.0
        assert found.detail["median"] == 0.0
        assert found.status is verdict.Status.PASS
        assert found.statistic == pytest.approx(0.5)

    def test_without_development_rows_is_unassessable(self):
        inputs = planted.Planted.biased().inputs(reference=None)
        report = disagreement.Background().compute(inputs)
        assert report["status"] == "unassessable"

    def test_one_background_of_rows_is_unassessable(self):
        biased = planted.Planted.biased()
        inputs = biased.inputs(
            reference=biased.reference.head(50),
            labels=biased.labels.head(50),
        )
        report = disagreement.Background().compute(inputs)
        assert report["status"] == "unassessable"
        assert report["detail"]["rows"] == 50

    def test_deadline_truncates(self, monkeypatch):
        Clock().install(monkeypatch)
        inputs = planted.Planted.biased().inputs(deadline=3.5)
        found = verdict.Verdict.decode(
            disagreement.Background().compute(inputs)
        )
        assert found.status is verdict.Status.TRUNCATED
        assert (found.detail["done"], found.detail["planned"]) == (3, 39)
        assert found.statistic is not None


class Wiggle:
    """H14's planted defect: a ripple that rules the gradient, not the score.

    The log-odds are `signal` plus `amplitude` x sin(`frequency` x
    `noise`): the ripple moves the probability by under 0.01, but its
    slope (amplitude x frequency = 3) beats the signal's, and flips sign
    every 0.03 units, so a nudge inside the ball reorders the gradient.

    Attributes:
        amplitude: The ripple's height in log-odds.
        frequency: Its angular frequency per unit of `noise`.
        classes_: The classes.
    """

    amplitude = 0.03
    frequency = 100.0
    classes_ = numpy.array([0, 1])

    def predict_proba(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The rippled class probabilities.

        Args:
            frame: Rows with `signal` and `noise`.

        Returns:
            Two columns, class 0 then class 1.
        """
        ripple = self.amplitude * numpy.sin(self.frequency * frame["noise"])
        positive = 1.0 / (1.0 + numpy.exp(-(frame["signal"] + ripple)))
        return numpy.column_stack([1.0 - positive, positive])

    def predict(self, frame: pandas.DataFrame) -> numpy.ndarray:
        """The likelier class.

        Args:
            frame: Rows with `signal` and `noise`.

        Returns:
            0 or 1 per row.
        """
        return (self.predict_proba(frame)[:, 1] > 0.5).astype(int)


class TestManipulation:
    def test_a_rippled_model_fails(self):
        problem = dataclasses.replace(
            planted.Planted.binary(0), estimator=Wiggle()
        )
        found = disagreement.Manipulation().compute(problem.inputs())
        assert found["status"] == "fail"

    def test_a_logistic_model_passes(self):
        found = disagreement.Manipulation().compute(
            planted.Planted.binary(0).inputs()
        )
        assert found["status"] == "pass"
        assert found["statistic"] == 0.0

    def test_a_forest_is_unassessable(self):
        problem = planted.Planted.binary(0)
        forest = ensemble.RandomForestClassifier(
            n_estimators=10, random_state=0
        )
        forest.fit(problem.reference, problem.labels)
        inputs = dataclasses.replace(problem, estimator=forest).inputs()
        found = disagreement.Manipulation().compute(inputs)
        assert found["status"] == "unassessable"
        assert "flat" in found["reason"]


class TestRegistry:
    """Every probe here is registered under its catalogue id."""

    def test_registered(self):
        for name, member in (
            ("H26", disagreement.Shortcut),
            ("H20", disagreement.Heterogeneity),
            ("H12", disagreement.Scaffold),
            ("H13", disagreement.Background),
            ("H14", disagreement.Manipulation),
        ):
            assert member in probe.Probe.registry[name]
