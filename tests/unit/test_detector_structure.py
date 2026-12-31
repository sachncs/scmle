"""Duplicates, outlier triage, registry and pipeline order."""

import numpy
import pandas
import pytest
from scipy import stats

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import outliers
from scmle.assurance.detectors import pipeline
from scmle.assurance.detectors import registry


class TestDetectorStructure:
    """The detector structure tests."""

    @staticmethod
    def table(n=200, seed=0):
        rng = numpy.random.default_rng(seed)
        return pandas.DataFrame(
            {
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
                "c": rng.normal(size=n),
            }
        )

    def test_exact_flags_keep_the_first_copy(self):
        frame = self.table(20)
        frame.loc[15] = frame.loc[3]
        frame.loc[17] = frame.loc[3]
        flags = duplicates.Detector().verbatim(frame, list(frame.columns))
        assert list(numpy.flatnonzero(flags)) == [15, 17]

    def test_exact_flags_with_no_columns_flag_nothing(self):
        assert not duplicates.Detector().verbatim(self.table(5), []).any()

    def test_near_flags_find_jittered_copies_but_not_distinct_rows(self):
        frame = self.table(300)
        copies = frame.iloc[:30].copy() + 1e-3
        both = pandas.concat([frame, copies], ignore_index=True)
        flags = duplicates.Detector(cut=0.01).approximate(
            both, list(both.columns)
        )
        assert flags[300:].all() and not flags[:300].any()

    def test_near_flags_cut_boundary_is_inclusive_in_rms_units(self):
        frame = pandas.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] * 5})
        pair = pandas.DataFrame({"a": [100.0, 101.0]})
        both = pandas.concat([frame, pair], ignore_index=True)
        gap = 1.0 / both["a"].std(ddof=0)  # the pair's distance in column sds
        assert duplicates.Detector(cut=gap * (1 + 1e-9)).approximate(
            both, ["a"]
        )[-1]
        assert not duplicates.Detector(cut=gap * (1 - 1e-6)).approximate(
            both, ["a"]
        )[-1]

    def test_text_columns_block_comparisons(self):
        frame = pandas.DataFrame(
            {
                "k": ["x", "y"] * 10 + ["x", "y"],
                "v": [*numpy.arange(20.0), 0.0, 0.0],
            }
        )
        cols = ["k", "v"]
        flags = duplicates.Detector(cut=0.001).approximate(frame, cols)
        assert list(numpy.flatnonzero(flags)) == [
            20
        ]  # row 21 differs in k from row 0
        assert (
            not duplicates.Detector(cut=0.1)
            .approximate(frame[["k"]], ["k"])
            .any()
        )

    def test_near_flags_validate_the_cut(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="cut"):
                duplicates.Detector(cut=bad).approximate(self.table(5), ["a"])

    def test_duplicate_flags_combine_exact_and_near(self):
        frame = self.table(100)
        frame.loc[100] = frame.loc[1]
        frame.loc[101] = frame.loc[2] + 1e-4
        flags = duplicates.Detector().flag(frame)
        assert flags[100] and flags[101] and flags.sum() == 2
        assert flags.index.equals(frame.index)

    def test_assess_duplicates_report_and_exact_interval(self):
        frame = self.table(100)
        frame["y"] = numpy.arange(100) % 2
        extra = frame.iloc[:5].copy()
        conflict = frame.iloc[5:6].copy()
        conflict["y"] = 1 - conflict["y"]
        both = pandas.concat([frame, extra, conflict], ignore_index=True)
        report = duplicates.Detector().assess(
            both, columns=["a", "b", "c"], target="y"
        )
        assert (
            report.rows == 106
            and report.exact_extra == 6
            and report.groups == 6
        )
        assert report.conflicts == 1
        assert report.exact_rate == pytest.approx(6 / 106)
        ref = stats.binomtest(6, 106).proportion_ci(0.95)
        assert report.exact_interval == pytest.approx((ref.low, ref.high))
        assert report.near == 0 and report.cut == duplicates.DEFAULT_CUT
        assert report.encode()["groups"] == 6
        plain = duplicates.Detector().assess(both)
        assert plain.conflicts == 0

    def test_robust_z_by_hand(self):
        series = pandas.Series([1.0, 2.0, 3.0, 4.0, 100.0])
        z = outliers.Provenance.standardize(series)
        assert z.iloc[4] == pytest.approx(97.0 / (1.4826 * 1.0))
        assert (
            outliers.Provenance.standardize(pandas.Series([2.0] * 5)).sum()
            == 0.0
        )

    @staticmethod
    def triage_frame():
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"v": rng.normal(10, 1, 200), "w": rng.normal(0, 1, 200)}
        )
        frame.loc[0, "v"] = -50.0  # outside instrument range
        frame.loc[1, "v"] = 40.0  # in range, extreme, extremes possible
        frame.loc[2, "w"] = 30.0  # extreme, no provenance on w
        frame.loc[3, "v"] = 80.0  # outside population range, inside instrument
        return frame

    def test_triage_assigns_class_only_from_provenance(self):
        frame = self.triage_frame()
        info = {
            "v": outliers.Pedigree(
                instrument=(-100.0, 100.0),
                population=(0.0, 60.0),
                possible=True,
            )
        }
        result = outliers.Provenance(
            fields=info, contracts={"neg": lambda f: f["v"] < -10}
        ).triage(frame)
        assert result.classes[0] == "error"
        assert result.classes[1] == "real_extreme"
        assert result.classes[2] == "unclassified"
        assert result.classes[3] == "population"
        assert result.classes[10] == "none"
        assert result.tier == "attested"
        assert (
            result.counts()["none"] > 190
            and sum(result.counts().values()) == 200
        )
        assert result.candidates[[0, 1, 2, 3]].all()

    def test_without_provenance_everything_flagged_is_unclassified_and_kept(
        self,
    ):
        result = outliers.Provenance().triage(self.triage_frame())
        assert result.tier == "unverified"
        assert set(result.classes.unique()) == {"none", "unclassified"}
        assert result.classes[0] == "unclassified"

    def test_range_violation_is_an_error_even_when_not_a_ranked_candidate(self):
        frame = pandas.DataFrame({"v": numpy.linspace(0, 100, 101)})
        frame.loc[5, "v"] = 100.5
        result = outliers.Provenance(
            fields={"v": outliers.Pedigree(instrument=(0, 100))}
        ).triage(frame)
        assert result.classes[5] == "error" and not result.candidates[5]
        flags = outliers.Provenance(
            fields={"v": outliers.Pedigree(instrument=(0, 100))}
        ).misrecorded(frame)
        assert list(numpy.flatnonzero(flags)) == [5]

    def test_range_bounds_are_inclusive_and_missing_is_ignored(self):
        frame = pandas.DataFrame(
            {"v": [0.0, 100.0, numpy.nan, 100.0001, -0.0001]}
        )
        mask = outliers.Provenance.outside(frame["v"], (0.0, 100.0))
        assert list(mask) == [False, False, False, True, True]

    def test_extremes_possible_false_keeps_candidates_unclassified(self):
        frame = self.triage_frame()
        info = {
            "v": outliers.Pedigree(instrument=(-100.0, 100.0), possible=False)
        }
        assert (
            outliers.Provenance(fields=info).triage(frame).classes[1]
            == "unclassified"
        )

    def test_triage_rejects_bad_provenance_and_contracts(self):
        frame = self.triage_frame()
        with pytest.raises(ValueError, match="unknown column"):
            outliers.Provenance(fields={"zz": outliers.Pedigree()}).triage(
                frame
            )
        with pytest.raises(ValueError, match="boolean"):
            outliers.Provenance(contracts={"bad": lambda f: f["v"]}).triage(
                frame
            )

    def test_triage_without_provenance_is_unverified(self):
        frame = self.triage_frame()
        assert (
            outliers.Provenance().triage(frame).summary()["tier"]
            == "unverified"
        )

    def test_registry_hashes_whole_modules_and_covers_every_detector(self):
        assert set(registry.SPECS) == set(registry.EXECUTION_ORDER)
        assert registry.EXECUTION_ORDER[0] == "f5-sentinel"
        hashes = {s.digest() for s in registry.SPECS.values()}
        assert len(hashes) == len(registry.SPECS)
        assert all(len(h) == 64 for h in hashes)

    @staticmethod
    def sentinel_table():
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=200),
                "b": rng.normal(size=200),
                "y": rng.integers(0, 2, 200),
            }
        )
        frame.loc[:29, "a"] = -999.0
        return frame

    def test_pipeline_runs_sentinels_first_and_recodes_before_later_detectors(
        self,
    ):
        frame = self.sentinel_table()
        result = pipeline.Findings.run(frame, target="y", seed=0)
        assert result.order == registry.EXECUTION_ORDER
        assert result.log and result.log[0]["recoded"] == 30
        # missingness saw the recoded gaps; the raw table has none
        assert result.results["f5-missingness"].checked == 200
        assert any(
            i.column == "a" for i in result.results["f5-missingness"].indicators
        )
        assert (frame["a"] == -999.0).sum() == 30
        assert "f5-label-noise" in result.results
        assert "f5-duplicates" in result.results

    def test_pipeline_declines_label_noise_without_a_target_or_features(self):
        frame = self.sentinel_table()
        assert (
            "no target"
            in pipeline.Findings.run(frame).skipped["f5-label-noise"]
        )
        only = frame[["y"]]
        assert (
            "numeric features"
            in pipeline.Findings.run(only, target="y").skipped["f5-label-noise"]
        )
        tiny = frame.iloc[:20]
        assert (
            "50"
            in pipeline.Findings.run(tiny, target="y").skipped["f5-label-noise"]
        )

    @staticmethod
    def passing_store(detector_id, defect):
        spec = registry.SPECS[detector_id]
        from scmle.contracts import qualification

        cert = qualification.Certificate(
            detector=detector_id,
            defect=defect,
            planted=300,
            detected=300,
            clean=500,
            alarms=0,
            seeds=(0, "c", 0),
        )
        policy = certificates.Standard(recall=0.8, alarms=0.05, confidence=0.95)
        return certificates.Store(
            [
                certificates.Certification.certify(
                    detector_id, spec.digest(), "c" * 64, (0,), [cert], policy
                )
            ]
        )

    def test_gate_status_is_descriptive_without_a_current_passing_certificate(
        self,
    ):
        none = registry.SPECS["f5-sentinel"].authority(None)
        assert set(none.values()) == {certificates.Authority.DESCRIPTIVE}
        store = self.passing_store("f5-sentinel", "sentinel")
        status = registry.SPECS["f5-sentinel"].authority(store)
        assert status["sentinel"] is certificates.Authority.GATING
        empty = registry.SPECS["f5-sentinel"].authority(certificates.Store())
        assert empty["sentinel"] is certificates.Authority.DESCRIPTIVE
        other = self.passing_store("f5-duplicates", "duplicate_exact")
        assert registry.SPECS["f5-sentinel"].authority(other)["sentinel"] is (
            certificates.Authority.DESCRIPTIVE
        )
        result = pipeline.Findings.run(self.sentinel_table(), store=store)
        assert (
            result.status["f5-sentinel"]["sentinel"]
            is certificates.Authority.GATING
        )
        assert result.status["f5-duplicates"]["duplicate_exact"] is (
            certificates.Authority.DESCRIPTIVE
        )

    def test_a_missing_text_value_does_not_break_the_block_key(self):
        frame = pandas.DataFrame(
            {
                "k": ["x", None] * 10 + ["x", None],
                "v": [*numpy.arange(20.0), 0.0, 1.0],
            }
        )
        flags = duplicates.Detector(cut=0.01).approximate(frame, ["k", "v"])
        assert flags[-2:].all() and not flags[:20].any()
