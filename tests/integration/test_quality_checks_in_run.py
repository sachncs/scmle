"""The profile stage reports curation findings before modelling."""

import json

import numpy
import pandas

import scmle.api.project


class TestQualityChecksInRun:
    """The quality checks in run tests."""

    @staticmethod
    def frame(rows=700, seed=0, flip_every=0, shift=0.0):
        rng = numpy.random.default_rng(seed)
        data = pandas.DataFrame(
            {"a": rng.normal(size=rows) + shift, "b": rng.normal(size=rows)}
        )
        data["y"] = (data.a - shift + data.b > 0).astype(int)
        if flip_every:
            data.loc[::flip_every, "y"] = 1 - data.loc[::flip_every, "y"]
        return data

    @staticmethod
    def findings(result):
        return " | ".join(result.profile.quality)

    def test_noisy_labels_and_a_shifted_reference_are_reported(self, tmp_path):
        reference = tmp_path / "reference.parquet"
        self.frame(500, seed=9, shift=2.0).drop(columns="y").to_parquet(
            reference
        )

        result = scmle.api.project.Project(
            data=self.frame(flip_every=6),
            target="y",
            metric="roc_auc",
            budget=45,
            reference=str(reference),
        ).run()

        text = self.findings(result)
        assert "label noise" in text
        assert "representativeness" in text and "'a'" in text
        report = json.loads(
            (result.directory / "curation_report.json").read_text(
                encoding="utf-8"
            )
        )
        profile = json.loads(
            (result.directory / "dataset_profile.json").read_text(
                encoding="utf-8"
            )
        )
        evidence_by_observation = {
            item["observation"]: item for item in profile["evidence"]
        }
        assert set(evidence_by_observation) == {
            "label_noise",
            "representativeness",
        }
        for item in evidence_by_observation.values():
            assert item["method"]
            assert item["thresholds"]
            assert item["sample_bounds"]
            assert item["seed"] == 42
            assert item["metrics"]
            assert item["limitations"]
        assert report["schema_version"] == 2
        assert report["rows"]["source"] >= report["rows"]["profiled"]
        assert report["findings"]["quality"]
        assert all(
            set(finding)
            == {
                "identifier",
                "rule",
                "severity",
                "confidence",
                "scope",
                "evidence",
                "remediation",
                "owner",
                "reviewer",
                "disposition",
                "blocking",
                "timestamp",
            }
            for finding in report["findings"]["quality"]
        )
        assert report["features"]["numeric"]

    def test_clean_data_with_a_matching_reference_reports_nothing(
        self, tmp_path
    ):
        reference = tmp_path / "reference.parquet"
        self.frame(500, seed=9).drop(columns="y").to_parquet(reference)

        result = scmle.api.project.Project(
            data=self.frame(),
            target="y",
            metric="roc_auc",
            budget=45,
            reference=str(reference),
        ).run()

        text = self.findings(result)
        assert "label noise" not in text and "representativeness" not in text
