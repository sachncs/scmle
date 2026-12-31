"""Faults injected on real data reach their gate instead of crashing.

C1 (benchmarks/evidence/faults.json) recorded four real-data faults
(admissibility.quarantine_all, confirm.single_use, vault.bind, vault.open)
failing with "'<' not supported between instances of 'float' and 'str'":
the label-noise detector sorted a string target that held missing labels.
"""

import numpy
import pandas
import pytest

from scmle.assurance.detectors import labels
from scmle.assurance.detectors import pipeline


class TestInjected:
    """The injected tests."""

    @staticmethod
    def frame(rows=300, missing=12, seed=0):
        """A separable two-class frame with string labels, some missing."""
        rng = numpy.random.default_rng(seed)
        codes = rng.integers(0, 2, rows)
        features = pandas.DataFrame(
            rng.normal(size=(rows, 3)) + 3.0 * codes[:, None],
            columns=list("abc"),
        )
        target = pandas.Series(
            numpy.where(codes == 1, "yes", "no"), dtype=object, name="y"
        )
        target.iloc[rng.choice(rows, missing, replace=False)] = numpy.nan
        return features, target

    def test_detect_leaves_out_rows_without_a_label(self):
        features, target = self.frame()
        report = labels.Detector(seed=0).detect(features, target)
        assert report.received == len(target)
        assert report.checked == int(target.notna().sum())
        assert report.bound == 0.0
        assert all(p < report.checked for p in report.candidates)

    def test_detect_drops_audited_rows_without_a_label(self):
        features, target = self.frame()
        unlabelled = numpy.flatnonzero(target.isna().to_numpy())
        audited = numpy.concatenate([unlabelled[:2], numpy.arange(40)])
        audited = numpy.unique(audited)
        audit = pandas.Series(
            numpy.zeros(len(audited), dtype=bool), index=audited
        )
        report = labels.Detector(seed=0).detect(features, target, audit)
        kept = len(numpy.setdiff1d(audited, unlabelled))
        assert report.rate.audited == kept

    def test_detect_caps_only_the_labelled_rows(self, monkeypatch):
        features, target = self.frame(rows=200, missing=10)
        monkeypatch.setattr(labels, "MAX_ROWS", 120)
        report = labels.Detector(seed=0).detect(features, target)
        assert report.checked == 120 and report.received == 200
        assert report.bound == pytest.approx(labels.Detector.hoeffding(120))

    def test_pipeline_runs_label_noise_on_a_target_with_missing_labels(self):
        features, target = self.frame()
        found = pipeline.Findings.run(features.assign(y=target), target="y")
        assert "f5-label-noise" in found.results
        assert "f5-label-noise" not in found.skipped
