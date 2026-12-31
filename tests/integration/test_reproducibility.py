"""Exact replay vs statistically comparable reruns."""

import copy

import support

import scmle.api.project
from scmle.artifacts import reproducibility


class TestReproducibility:
    """The reproducibility tests."""

    @staticmethod
    def run(frame, tmp_path, **kwargs):
        return support.make_project(
            frame, "y", budget=300, directory=tmp_path, **kwargs
        ).run()

    def test_a_deterministic_rerun_is_an_exact_replay(
        self, binary_frame, tmp_path
    ):
        original = self.run(binary_frame, tmp_path)
        verdict = scmle.api.project.Project.verify(
            original.directory, data=binary_frame
        )
        assert verdict.level == reproducibility.EXACT
        assert verdict.reasons == [] and verdict.discrepancy == 0.0
        assert verdict.compared == len(original.trials)

    def test_a_different_seed_is_a_different_run(self, binary_frame, tmp_path):
        first = reproducibility.Facts.read(
            self.run(binary_frame, tmp_path / "a").directory
        )
        second = reproducibility.Facts.read(
            self.run(binary_frame, tmp_path / "b", seed=7).directory
        )
        verdict = reproducibility.Comparison.judge(first, second)
        assert verdict.level == reproducibility.DIFFERENT
        assert any(
            "splits differ" in r or "configurations differ" in r
            for r in verdict.reasons
        )

    def test_changed_data_is_detected(self, binary_frame, tmp_path):
        first = reproducibility.Facts.read(
            self.run(binary_frame, tmp_path / "a").directory
        )
        altered = binary_frame.copy()
        altered.loc[1, "a"] += 1.0
        second = reproducibility.Facts.read(
            self.run(altered, tmp_path / "b").directory
        )
        assert (
            "datasets differ"
            in reproducibility.Comparison.judge(first, second).reasons
        )

    @staticmethod
    def make_facts(scores, std=0.02, selected="logistic_regression"):
        trial = {
            "identifier": "trial_001",
            "model": "logistic_regression",
            "strategy": "default",
            "params": {},
            "status": "ok",
            "folds": scores,
            "score": sum(scores) / len(scores),
            "deviation": std,
        }
        return {
            "config": {"seed": 42},
            "dataset": {"digests": {"data": "h"}},
            "split": "s",
            "trials": [trial],
            "selected": (selected, "default", "{}"),
            "environment": "env",
        }

    def test_tiny_nondeterminism_is_comparable_not_exact(self):
        base = self.make_facts([0.80, 0.82, 0.81])
        jittered = self.make_facts([0.8002, 0.8199, 0.8101])
        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(base),
            reproducibility.Facts.decode(jittered),
        )
        assert verdict.level == reproducibility.COMPARABLE
        assert 0 < verdict.discrepancy < 0.001
        assert (
            reproducibility.Comparison.judge(
                reproducibility.Facts.decode(base),
                reproducibility.Facts.decode(copy.deepcopy(base)),
            ).level
            == reproducibility.EXACT
        )

    def test_large_drift_or_a_different_winner_is_different(self):
        base = self.make_facts([0.80, 0.82, 0.81])
        moved = self.make_facts([0.60, 0.62, 0.61])
        assert (
            reproducibility.Comparison.judge(
                reproducibility.Facts.decode(base),
                reproducibility.Facts.decode(moved),
            ).level
            == reproducibility.DIFFERENT
        )
        other = self.make_facts([0.80, 0.82, 0.81], selected="random_forest")
        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(base),
            reproducibility.Facts.decode(other),
        )
        assert verdict.level == reproducibility.DIFFERENT
        assert "a different candidate was selected" in verdict.reasons

    def test_environment_differences_are_noted_not_fatal(self):
        base = self.make_facts([0.8, 0.8, 0.8])
        other = copy.deepcopy(base)
        other["environment"] = "different pins"
        verdict = reproducibility.Comparison.judge(
            reproducibility.Facts.decode(base),
            reproducibility.Facts.decode(other),
        )
        assert verdict.level == reproducibility.EXACT
        assert any("environments differ" in note for note in verdict.notes)
