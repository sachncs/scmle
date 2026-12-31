"""Tests for classifying a rerun as exact, comparable or different."""

import copy
import json
import math
import pathlib
from typing import Any

import numpy

from scmle.artifacts import reproducibility
from scmle.evaluation import parameter_estimation


class TestReproducibilityVerdict:
    """The reproducibility verdict tests."""

    @staticmethod
    def trial(
        trial_id: str = "t1",
        scores: tuple[float, ...] = (0.8, 0.9, 1.0),
        status: str = "ok",
        std: float = 0.1,
    ) -> dict[str, Any]:
        """Return one trial record."""
        return {
            "identifier": trial_id,
            "model": "ridge",
            "strategy": "single",
            "params": {"alpha": 1.0},
            "status": status,
            "folds": list(scores),
            "score": sum(scores) / len(scores) if scores else 0.0,
            "deviation": std,
        }

    @staticmethod
    def facts() -> dict[str, Any]:
        """Return the comparable facts of a small two-trial run."""
        return {
            "config": {"seed": 1},
            "dataset": {"digests": {"data": "abc"}},
            "split": "split-1",
            "trials": [
                TestReproducibilityVerdict.trial("t1"),
                TestReproducibilityVerdict.trial("t2", (0.5, 0.6, 0.7)),
            ],
            "selected": ("ridge", "single", '{"alpha": 1.0}'),
            "environment": "numpy==2.0",
            "parameter_estimation": None,
        }

    def test_identical_runs_are_exact(self):
        # Enforces README.md:157.
        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(self.facts()),
        )

        assert verdict.level == reproducibility.EXACT
        assert verdict.reasons == []
        assert verdict.discrepancy == 0.0
        assert verdict.compared == 2
        assert verdict.notes == []

    def test_environment_difference_is_a_note_only(self):
        other = self.facts()
        other["environment"] = "numpy==2.1"

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.EXACT
        assert len(verdict.notes) == 1
        assert "environments differ" in verdict.notes[0]

    def test_small_score_drift_is_comparable(self):
        # Enforces README.md:157.
        other = self.facts()
        other["trials"][0] = self.trial("t1", (0.81, 0.9, 0.99))

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.COMPARABLE
        assert math.isclose(verdict.discrepancy, 0.01)
        assert verdict.reasons == ["fold scores differ within tolerance"]

    def test_large_score_drift_is_different(self):
        # Enforces README.md:157.
        other = self.facts()
        other["trials"][1] = self.trial("t2", (0.1, 0.2, 0.3))

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.DIFFERENT
        assert verdict.compared == 2
        assert any("t2: mean score moved" in r for r in verdict.reasons)

    def test_tolerance_scales_the_comparable_band(self):
        other = self.facts()
        other["trials"][0] = self.trial("t1", (0.6, 0.7, 0.8))

        strict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
            tolerance=1.0,
        )
        loose = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
            tolerance=3.0,
        )

        assert strict.level == reproducibility.DIFFERENT
        assert loose.level == reproducibility.COMPARABLE

    def test_zero_std_uses_the_floor(self):
        first, second = self.facts(), self.facts()
        first["trials"] = [self.trial("t1", (0.5, 0.5), std=0.0)]
        second["trials"] = [self.trial("t1", (0.5, 0.5000001), std=0.0)]

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(first),
            reproducibility.Facts.decode(second),
        )

        assert verdict.level == reproducibility.DIFFERENT

    def test_status_change_is_different(self):
        other = self.facts()
        other["trials"][0] = self.trial("t1", (), status="failed")

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.DIFFERENT
        assert "t1: status ok -> failed" in verdict.reasons

    def test_matching_failed_trials_without_scores_are_exact(self):
        first, second = self.facts(), self.facts()
        first["trials"] = [self.trial("t1", (), status="failed")]
        second["trials"] = [self.trial("t1", (), status="failed")]
        first["trials"][0]["score"] = 0.0

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(first),
            reproducibility.Facts.decode(second),
        )

        assert verdict.level == reproducibility.EXACT

    def test_different_selection_is_different_even_with_equal_scores(self):
        other = self.facts()
        other["selected"] = ("lasso", "single", "{}")

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.DIFFERENT
        assert "a different candidate was selected" in verdict.reasons

    def test_structural_differences_short_circuit(self):
        other = copy.deepcopy(self.facts())
        other["config"] = {"seed": 2}
        other["dataset"] = {"digests": {"data": "xyz"}}
        other["split"] = "split-2"
        other["parameter_estimation"] = "digest"
        other["trials"] = other["trials"][:1]

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.level == reproducibility.DIFFERENT
        assert verdict.reasons == [
            "configurations differ",
            "datasets differ",
            "splits differ",
            "parameter-estimation evidence differs",
            "the executed trials differ",
        ]
        assert math.isnan(verdict.discrepancy)
        assert verdict.compared == 0

    def test_changed_trial_params_are_detected(self):
        other = self.facts()
        other["trials"][0]["params"] = {"alpha": 2.0}

        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(self.facts()),
            reproducibility.Facts.decode(other),
        )

        assert verdict.reasons == ["the executed trials differ"]

    @staticmethod
    def write_json(path: pathlib.Path, record: dict[str, Any]) -> None:
        """Write a JSON record, creating parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")

    @staticmethod
    def write_run(root: pathlib.Path, with_extras: bool = False) -> None:
        """Write the files of a finished run into a directory."""
        TestReproducibilityVerdict.write_json(root / "config.json", {"seed": 1})
        TestReproducibilityVerdict.write_json(
            root / "dataset_manifest.json", {"digests": {"data": "abc"}}
        )
        TestReproducibilityVerdict.write_json(
            root / "evaluation.json",
            {
                "schema_version": 2,
                "digests": {"split": "split-1"},
                "selected": {
                    "model": "ridge",
                    "strategy": "single",
                    "params": {"b": 2, "a": 1},
                },
            },
        )
        TestReproducibilityVerdict.write_json(
            root / "trials" / "trial_2.json",
            TestReproducibilityVerdict.trial("t2"),
        )
        TestReproducibilityVerdict.write_json(
            root / "trials" / "trial_1.json",
            TestReproducibilityVerdict.trial("t1"),
        )
        if with_extras:
            (root / "environment.lock").write_text(
                "numpy==2.0", encoding="utf-8"
            )

    def test_load_run_reads_sorted_trials_and_defaults(self, tmp_path):
        self.write_run(tmp_path)

        loaded = reproducibility.Facts.read(str(tmp_path))

        assert [t["identifier"] for t in loaded.trials] == ["t1", "t2"]
        assert loaded.config == {"seed": 1}
        assert loaded.dataset == {"digests": {"data": "abc"}}
        assert loaded.split == "split-1"
        assert loaded.selected == (
            "ridge",
            "single",
            '{"a": 1, "b": 2}',
        )
        assert loaded.environment == ""
        assert loaded.estimation is None

    def test_load_run_reads_environment_lock(self, tmp_path):
        self.write_run(tmp_path, with_extras=True)

        loaded = reproducibility.Facts.read(tmp_path)

        assert loaded.environment == "numpy==2.0"

    def test_load_run_digests_parameter_estimation(self, tmp_path):
        self.write_run(tmp_path)
        rng = numpy.random.default_rng(0)
        features = rng.normal(size=(60, 2))
        outcome = (
            features @ numpy.array([1.0, -0.5]) + rng.normal(size=60) * 0.1
        )
        result = parameter_estimation.Estimator.infer(
            features,
            outcome,
            parameter_estimation.Estimand(
                name="effect",
                outcome="y",
                population="synthetic rows",
                likelihood="gaussian",
                features=("x1", "x2"),
                assumptions=("independent errors",),
            ),
            parameter_estimation.Config(estimator="linear"),
        )
        expected = result.write(tmp_path / "parameter_estimation.json")

        loaded = reproducibility.Facts.read(tmp_path)

        assert loaded.estimation == expected

    def test_loaded_reruns_compare_exact_and_detect_new_evidence(
        self, tmp_path
    ):
        first, second = tmp_path / "a", tmp_path / "b"
        self.write_run(first, with_extras=True)
        self.write_run(second, with_extras=True)

        same = reproducibility.Comparison.judge(
            reproducibility.Facts.read(first),
            reproducibility.Facts.read(second),
        )
        self.write_json(second / "config.json", {"seed": 2})
        changed = reproducibility.Comparison.judge(
            reproducibility.Facts.read(first),
            reproducibility.Facts.read(second),
        )

        assert same.level == reproducibility.EXACT
        assert same.compared == 2
        assert changed.level == reproducibility.DIFFERENT
        assert changed.reasons == ["configurations differ"]
