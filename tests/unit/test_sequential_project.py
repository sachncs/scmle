"""Unit tests for the durable sequential estimation project API."""

import dataclasses

import numpy
import pandas
import pytest

from scmle.api.sequential import Estimation
from scmle.evaluation.sequential import Config
from scmle.evaluation.sequential import Estimand


class SequentialProject:
    """Fixtures and helpers the sequential project tests share."""

    @staticmethod
    def make_estimand() -> Estimand:
        """Return a complete sequential causal declaration."""
        return Estimand(
            name="sustained_treatment_effect",
            subject="subject_id",
            time="time",
            treatment="treatment",
            outcome="outcome",
            baseline_covariates=("baseline_score",),
            time_varying_covariates=("state",),
            population="subjects with complete follow-up",
            assumptions=(
                "consistency",
                "positivity",
                "sequential_exchangeability",
                "no_unmeasured_time_varying_confounding",
                "time_varying_covariates_are_pre_treatment",
                "complete_follow_up",
            ),
        )

    @staticmethod
    def make_policy() -> Config:
        """Return a bounded policy suitable for the small test panel."""
        return Config(
            minimum_subjects=60,
            minimum_effective_sample_size=2.0,
        )

    @staticmethod
    def make_frame() -> pandas.DataFrame:
        """Return a deterministic balanced panel with treatment variation."""
        generator = numpy.random.default_rng(23)
        rows = []
        for subject_id in range(80):
            baseline_score = float(generator.normal())
            previous_treatment = 0
            for time in range(3):
                state = float(
                    0.25 * baseline_score
                    + 0.3 * previous_treatment
                    + generator.normal(scale=0.4)
                )
                probability = 1.0 / (
                    1.0
                    + numpy.exp(-(-0.1 + 0.2 * baseline_score + 0.2 * state))
                )
                treatment = int(generator.random() < probability)
                outcome = float(
                    1.0
                    + 1.3 * treatment
                    + 0.3 * state
                    + 0.2 * baseline_score
                    + generator.normal(scale=0.4)
                )
                rows.append(
                    {
                        "subject_id": subject_id,
                        "time": time,
                        "treatment": treatment,
                        "outcome": outcome,
                        "baseline_score": baseline_score,
                        "state": state,
                    }
                )
                previous_treatment = treatment
        return pandas.DataFrame(rows)


class TestSequentialProject:
    """The sequential project tests."""

    def test_project_requires_explicit_estimator_declarations(self) -> None:
        """The project cannot silently choose a sequential estimand or policy."""
        frame = SequentialProject.make_frame()
        with pytest.raises(TypeError, match="Estimand"):
            Estimation(frame, object(), SequentialProject.make_policy())
        with pytest.raises(TypeError, match="Config"):
            Estimation(frame, SequentialProject.make_estimand(), object())
        with pytest.raises(TypeError, match="supported tabular"):
            Estimation(
                object(),
                SequentialProject.make_estimand(),
                SequentialProject.make_policy(),
            )

    def test_resolve_tabular_input_copies_frames_and_loads_supported_paths(
        self,
        tmp_path,
    ) -> None:
        """Input resolution owns in-memory data and delegates file formats."""
        frame = SequentialProject.make_frame()
        resolved = Estimation.tabulate(frame)
        resolved.loc[0, "outcome"] = -999.0
        assert frame.loc[0, "outcome"] != -999.0

        path = tmp_path / "panel.csv"
        frame.to_csv(path, index=False)
        loaded = Estimation.tabulate(path)
        assert loaded.shape == frame.shape
        assert list(loaded.columns) == list(frame.columns)

    def test_project_result_can_be_loaded_from_a_verified_artifact(
        self,
        tmp_path,
    ) -> None:
        """A new project instance can expose its digest-verified durable result."""
        project = Estimation(
            SequentialProject.make_frame(),
            SequentialProject.make_estimand(),
            SequentialProject.make_policy(),
            directory=tmp_path,
        )
        result = project.run()
        restored = Estimation(
            SequentialProject.make_frame(),
            SequentialProject.make_estimand(),
            SequentialProject.make_policy(),
            directory=tmp_path,
        ).recall()

        assert result.digest() == restored.digest()
        assert project.artifact.name == "sequential_estimation.json"

    def test_replay_detects_policy_changes(self, tmp_path) -> None:
        """Replay verification reports a changed policy instead of hiding it."""
        policy = SequentialProject.make_policy()
        project = Estimation(
            SequentialProject.make_frame(),
            SequentialProject.make_estimand(),
            policy,
            directory=tmp_path,
        )
        project.run()
        changed = dataclasses.replace(policy, weight=10.0)
        replay = Estimation(
            SequentialProject.make_frame(),
            SequentialProject.make_estimand(),
            changed,
            directory=project.directory,
        ).verify()

        assert replay.level == "different"
        assert "policy" in " ".join(replay.reasons)
