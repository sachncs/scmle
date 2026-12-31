"""Period-specific Hajek IPW: declaration, panel, weighting, estimator, report."""

import dataclasses
import datetime
import hashlib
import json
import math

import numpy
import pandas
import pytest
from scipy import special
from scipy import stats

from scmle.contracts import errors
from scmle.evaluation.envelope import Counts
from scmle.evaluation.longitudinal import declaration
from scmle.evaluation.longitudinal import estimator
from scmle.evaluation.longitudinal import panel
from scmle.evaluation.longitudinal import report
from scmle.evaluation.longitudinal import weighting
from scmle.evaluation.sequential.weighting import Logit
from scmle.evaluation.sequential.weighting import Weights
from tests.unit.test_longitudinal_estimation import LongitudinalEstimation


class TestUnitLongitudinal:
    """The unit longitudinal tests."""

    @staticmethod
    def period(**changes):
        values = {
            "period": "0",
            "estimate": 1.0,
            "standard_error": 0.5,
            "interval": (0.0, 2.0),
            "rows": 10,
            "treated": 4,
            "control": 6,
            "propensity_min": 0.1,
            "propensity_max": 0.9,
            "clipped": 0.0,
            "effective_sample_size_treated": 3.0,
            "effective_sample_size_control": 5.0,
            "converged": True,
            "iterations": 3,
        }
        values.update(changes)
        return declaration.Period(**values)

    # declaration

    def test_the_declaration_constants_are_fixed(self):
        assert declaration.PROPENSITY_CLIP_CEILING == 0.5
        assert declaration.MATRIX_NDIM == 2
        assert {
            "consistency",
            "positivity",
            "conditional_exchangeability",
            "no_unmeasured_time_varying_confounding",
            "no_time_varying_covariates",
        } == declaration.REQUIRED_ASSUMPTIONS

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"name": " "}, "estimand name must not be empty"),
            (
                {"outcome": ""},
                "estimand column names must be non-empty strings",
            ),
            (
                {"covariates": (3,)},
                "estimand column names must be non-empty strings",
            ),
            ({"outcome": "time"}, "estimand columns must be unique"),
            ({"population": ""}, "estimand population must not be empty"),
            ({"assumptions": ()}, "estimand needs explicit assumptions"),
            (
                {"assumptions": ("consistency", "positivity")},
                (
                    "estimand is missing required assumptions: "
                    "conditional_exchangeability, "
                    "no_time_varying_covariates, "
                    "no_unmeasured_time_varying_confounding"
                ),
            ),
        ],
    )
    def test_an_invalid_estimand_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=f"^{message}$"):
            dataclasses.replace(
                LongitudinalEstimation.make_estimand(), **changes
            )

    def test_an_estimand_serialises_with_short_column_keys(self):
        record = LongitudinalEstimation.make_estimand().encode()
        assert record["subject"] == "subject_id"
        assert record["time"] == "time"
        assert record["treatment"] == "treatment"
        assert "subject_identity" not in record

    def test_a_default_config_has_the_documented_policy(self):
        assert declaration.Config().encode() == {
            "confidence": 0.95,
            "clip": 0.01,
            "missingness": "reject",
            "seed": 0,
            "tolerance": 1e-08,
            "iterations": 100,
            "reference": 1e-06,
            "minimums": {"period": 8, "arm": 2, "ess": 2.0},
        }

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"confidence": 0.0}, "confidence must lie strictly"),
            ({"confidence": 1.0}, "confidence must lie strictly"),
            ({"clip": 0.0}, "^clip must lie strictly"),
            ({"clip": 0.5}, "^clip must lie strictly"),
            (
                {"missingness": "impute"},
                "missingness must be reject or complete_case",
            ),
            ({"seed": -1}, "seed must be a non-negative integer"),
            ({"seed": True}, "seed must be a non-negative integer"),
            ({"tolerance": 0.0}, "tolerance must be positive and finite"),
            (
                {"reference": math.inf},
                "^reference must be positive",
            ),
            ({"iterations": 0}, "^iterations must be a positive integer"),
            (
                {"minimum_rows_per_arm": 1.5},
                "minimum_rows_per_arm must be a positive",
            ),
            (
                {"minimum_rows_per_period": True},
                "minimum_rows_per_period must be a",
            ),
            (
                {"minimum_effective_sample_size": 0.0},
                "minimum_effective_sample_size",
            ),
            (
                {"minimum_effective_sample_size": math.nan},
                "minimum_effective_sample_size",
            ),
            (
                {"minimum_rows_per_period": 3, "minimum_rows_per_arm": 2},
                "minimum_rows_per_period must cover both treatment arms",
            ),
        ],
    )
    def test_an_invalid_config_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=message):
            declaration.Config(**changes)

    def test_a_config_accepts_its_boundaries(self):
        found = declaration.Config(
            minimum_rows_per_period=4, minimum_rows_per_arm=2, seed=0
        )
        assert found.minimum_rows_per_period == 4

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"period": ""}, "period label must not be empty"),
            (
                {"rows": 0, "treated": 0, "control": 0},
                "row counts must be positive",
            ),
            ({"treated": 0, "rows": 6}, "row counts must be positive"),
            ({"rows": 11}, "arm counts must reconcile to rows"),
            ({"iterations": 0}, "iterations must be positive"),
            ({"converged": False}, "must be converged"),
            ({"estimate": math.inf}, "estimate must be finite"),
            (
                {"effective_sample_size_control": math.nan},
                "effective_sample_size_control must be finite",
            ),
            ({"standard_error": -0.1}, "standard_error must not be negative"),
            ({"interval": (2.0, 1.0)}, "period interval must be ordered"),
            (
                {"clipped": 1.1},
                "^clipped must lie between 0 and 1",
            ),
            (
                {"clipped": -0.1},
                "^clipped must lie between 0 and 1",
            ),
            ({"propensity_min": -0.1}, "propensities must lie between 0 and 1"),
            ({"propensity_max": 1.1}, "propensities must lie between 0 and 1"),
        ],
    )
    def test_an_invalid_period_is_rejected(self, changes, message):
        with pytest.raises(errors.InputError, match=message):
            self.period(**changes)

    def test_a_period_accepts_boundary_values_and_serialises_nested(self):
        edge = self.period(
            standard_error=0.0,
            interval=(1.0, 1.0),
            clipped=1.0,
            propensity_min=0.0,
            propensity_max=1.0,
            iterations=1,
        )
        assert edge.encode() == {
            "period": "0",
            "estimate": 1.0,
            "se": 0.0,
            "interval": (1.0, 1.0),
            "rows": 10,
            "treated": 4,
            "control": 6,
            "clipped": 1.0,
            "converged": True,
            "iterations": 1,
            "propensity": {"low": 0.0, "high": 1.0},
            "ess": {"treated": 3.0, "control": 5.0},
        }

    # panel

    @staticmethod
    def frame():
        return LongitudinalEstimation.make_frame()

    def test_a_conformance_lists_the_declared_columns(self):
        assert panel.Panel(
            frame=self.frame(), estimand=LongitudinalEstimation.make_estimand()
        ).conform() == [
            "subject_id",
            "time",
            "treatment",
            "outcome",
            "baseline_score",
        ]
        with pytest.raises(
            errors.InputError,
            match=r"missing columns: \['outcome', 'baseline_score'\]",
        ):
            panel.Panel(
                frame=self.frame().drop(columns=["outcome", "baseline_score"]),
                estimand=LongitudinalEstimation.make_estimand(),
            ).conform()

    @pytest.mark.parametrize(
        ("edit", "message"),
        [
            (
                lambda f: f.assign(
                    subject_id=f.subject_id.astype(object).where(
                        f.index != 0, None
                    )
                ),
                "missing subject identities",
            ),
            (
                lambda f: f.assign(
                    subject_id=f.subject_id.astype(str).where(
                        f.index != 0, "  "
                    )
                ),
                "missing subject identities",
            ),
            (
                lambda f: f.assign(
                    time=f.time.astype(float).where(f.index != 0, numpy.nan)
                ),
                "missing time values",
            ),
            (
                lambda f: f.assign(
                    subject_id=f.subject_id.astype(float).where(
                        f.index != 0, numpy.inf
                    )
                ),
                "column 'subject_id' contains non-finite values",
            ),
            (
                lambda f: pandas.concat([f, f.iloc[[0]]], ignore_index=True),
                "duplicate subject-time rows",
            ),
            (
                lambda f: f.iloc[::-1].reset_index(drop=True),
                "strictly increasing per subject",
            ),
        ],
    )
    def test_a_situation_rejects_bad_identities_and_times(self, edit, message):
        with pytest.raises(errors.InputError, match=message):
            panel.Panel(
                frame=edit(self.frame()),
                estimand=LongitudinalEstimation.make_estimand(),
            ).situate()

    def test_a_monotone_check_rejects_decreasing_or_repeated_times(self):
        panel.Panel.monotone(pandas.Series([1, 2, 5]))
        with pytest.raises(errors.InputError, match="strictly increasing"):
            panel.Panel.monotone(pandas.Series([2, 1]))
        with pytest.raises(errors.InputError, match="strictly increasing"):
            panel.Panel.monotone(pandas.Series([1, 1]))

    def test_a_chronology_turns_a_comparison_error_into_invalid_ordering(
        self,
        monkeypatch,
    ):
        def fail(times):
            raise TypeError("cannot compare")

        monkeypatch.setattr(panel.Panel, "monotone", staticmethod(fail))
        with pytest.raises(
            errors.InputError, match="time values have invalid ordering"
        ):
            panel.Panel(
                frame=LongitudinalEstimation.make_frame(),
                estimand=LongitudinalEstimation.make_estimand(),
            ).chronologize()

    def test_a_chronology_reports_the_first_unordered_subject(self):
        rows = pandas.DataFrame({"subject_id": [1, 1, 2], "time": [2, 1, 0]})
        with pytest.raises(
            errors.InputError, match=r"^time values must be strictly"
        ):
            panel.Panel(
                frame=rows, estimand=LongitudinalEstimation.make_estimand()
            ).chronologize()

    def test_a_numericisation_converts_in_place_and_rejects_bad_values(self):
        prepared = pandas.DataFrame({"a": ["1", "2.5"]})
        panel.Panel(
            frame=prepared, estimand=LongitudinalEstimation.make_estimand()
        ).numericize(["a"])
        assert list(prepared["a"]) == [1.0, 2.5]
        with pytest.raises(
            errors.InputError, match="column 'a' must be numeric"
        ):
            panel.Panel(
                frame=pandas.DataFrame({"a": ["x"]}),
                estimand=LongitudinalEstimation.make_estimand(),
            ).numericize(["a"])
        with pytest.raises(
            errors.InputError, match="column 'a' contains non-finite"
        ):
            panel.Panel(
                frame=pandas.DataFrame({"a": [numpy.inf]}),
                estimand=LongitudinalEstimation.make_estimand(),
            ).numericize(["a"])

    def test_a_pretreatment_check_rejects_time_varying_covariates(self):
        varying = self.frame()
        varying.loc[0, "baseline_score"] += 1.0
        with pytest.raises(
            errors.InputError, match="covariate 'baseline_score' varies"
        ):
            panel.Panel(
                frame=varying, estimand=LongitudinalEstimation.make_estimand()
            ).pretreat()
        bare = dataclasses.replace(
            LongitudinalEstimation.make_estimand(), covariates=()
        )
        assert panel.Panel(frame=varying, estimand=bare).pretreat() is None

    def test_a_preparation_keeps_only_declared_numeric_columns(self):
        raw = self.frame().assign(extra="x")
        prepared, dropped = panel.Panel(
            frame=raw, estimand=LongitudinalEstimation.make_estimand()
        ).prepare(declaration.Config())
        assert dropped == 0
        assert list(prepared.columns) == (
            panel.Panel(
                frame=raw, estimand=LongitudinalEstimation.make_estimand()
            ).conform()
        )
        assert len(prepared) == 180

    def test_a_preparation_drops_or_rejects_missing_values(self):
        raw = self.frame()
        raw.loc[[0, 1], "outcome"] = numpy.nan
        with pytest.raises(
            errors.InputError, match="missing treatment, outcome"
        ):
            panel.Panel(
                frame=raw, estimand=LongitudinalEstimation.make_estimand()
            ).prepare(declaration.Config())
        prepared, dropped = panel.Panel(
            frame=raw, estimand=LongitudinalEstimation.make_estimand()
        ).prepare(declaration.Config(missingness="complete_case"))
        assert dropped == 2
        assert len(prepared) == 178

    @pytest.mark.parametrize(
        ("value", "error", "message"),
        [
            ([], errors.KindError, "frame must be a pandas DataFrame"),
            (pandas.DataFrame(), errors.InputError, "must not be empty"),
        ],
    )
    def test_a_preparation_rejects_non_frames_and_empty_frames(
        self, value, error, message
    ):
        with pytest.raises(error, match=message):
            panel.Panel(
                frame=value, estimand=LongitudinalEstimation.make_estimand()
            ).prepare(declaration.Config())

    def test_a_preparation_rejects_non_binary_treatment_and_thin_frames(self):
        raw = self.frame()
        raw.loc[0, "treatment"] = 2
        with pytest.raises(errors.InputError, match="treatment must be binary"):
            panel.Panel(
                frame=raw, estimand=LongitudinalEstimation.make_estimand()
            ).prepare(declaration.Config())
        with pytest.raises(errors.InputError, match="insufficient rows"):
            panel.Panel(
                frame=self.frame().iloc[:7],
                estimand=LongitudinalEstimation.make_estimand(),
            ).prepare(declaration.Config())
        all_missing = self.frame().assign(outcome=numpy.nan)
        with pytest.raises(errors.InputError, match="left no rows"):
            panel.Panel(
                frame=all_missing,
                estimand=LongitudinalEstimation.make_estimand(),
            ).prepare(declaration.Config(missingness="complete_case"))

    # weighting

    def test_a_regression_matches_an_unpenalised_logistic_fit(self):
        rng = numpy.random.default_rng(0)
        x = rng.normal(size=(300, 1))
        t = (rng.random(300) < special.expit(0.5 + x[:, 0])).astype(float)
        model = Logit.fit(x, t, declaration.Config())
        probabilities, iterations = model.probability, model.iterations
        assert 1 < iterations <= 100
        design = numpy.column_stack([numpy.ones(300), x])
        gradient = design.T @ (probabilities - t)
        assert numpy.abs(gradient).max() < 1e-6

    def test_a_regression_rejects_a_vector_and_a_slow_fit(self):
        with pytest.raises(errors.InputError, match="two-dimensional matrix"):
            Logit.fit(numpy.zeros(4), numpy.zeros(4), declaration.Config())
        rng = numpy.random.default_rng(0)
        x = rng.normal(size=(50, 1))
        t = (x[:, 0] > 0).astype(float)
        with pytest.raises(errors.InputError, match="did not converge"):
            Logit.fit(x, t, declaration.Config(iterations=2))

    def test_an_effective_sample_size_is_kish(self):
        assert Weights(values=numpy.array([1.0, 1.0, 2.0])).kish() == (16 / 6)
        assert Weights(values=numpy.zeros(3)).kish() == 0.0

    def test_a_weighing_is_the_hajek_contrast(self):
        p = numpy.array([0.2, 0.4, 0.6, 0.8, 0.3, 0.7])
        t = numpy.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        y = numpy.array([3.0, 2.0, 4.0, 1.0, 0.0, 2.0])
        policy = declaration.Config(minimum_effective_sample_size=1.0)
        out = weighting.Weighting(policy=policy).weigh(p, p, t, y, 0)
        wt = t / p
        wc = (1 - t) / (1 - p)
        treated = (wt * y).sum() / wt.sum()
        control = (wc * y).sum() / wc.sum()
        assert out.estimate == pytest.approx(treated - control)
        assert out.means == pytest.approx((treated, control))
        assert out.lower == 0.3
        assert out.upper == 0.6
        assert out.treated == pytest.approx(Weights(values=wt).kish())
        expected = wt * (y - treated) / (wt.sum() / 6) - wc * (y - control) / (
            wc.sum() / 6
        )
        numpy.testing.assert_allclose(out.influence, expected)

    def test_a_weighing_rejects_no_overlap_and_low_effective_size(self):
        t = numpy.array([1.0, 1.0, 0.0, 0.0])
        y = numpy.zeros(4)
        apart = numpy.array([0.8, 0.9, 0.1, 0.2])
        with pytest.raises(
            errors.InputError,
            match="period 3 has insufficient propensity overlap",
        ):
            weighting.Weighting(policy=declaration.Config()).weigh(
                apart, apart, t, y, 3
            )
        touching = numpy.array([0.5, 0.9, 0.1, 0.5])
        with pytest.raises(errors.InputError, match="overlap"):
            weighting.Weighting(policy=declaration.Config()).weigh(
                touching, touching, t, y, 3
            )
        mixed = numpy.array([0.3, 0.6, 0.4, 0.5])
        with pytest.raises(
            errors.InputError, match="insufficient effective sample size"
        ):
            weighting.Weighting(
                policy=declaration.Config(minimum_effective_sample_size=2.5)
            ).weigh(mixed, mixed, t, y, "x")

    def test_a_sandwich_aligns_influence_by_subject(self):
        fitted = [
            self.wave(subjects=("a", "b"), influence=[2.0, -2.0], rows=2),
            self.wave(subjects=("b", "c"), influence=[4.0, 0.0], rows=2),
            self.wave(subjects=("z",), influence=[1.0], rows=1),
        ]
        cov = weighting.Periods(fitted=fitted).sandwich()
        # period 0 centred: a 1, b -1; period 1 centred: b 1, c -1
        assert cov[0, 0] == pytest.approx(2.0 * 2 / 1)
        assert cov[1, 1] == pytest.approx(2.0 * 2 / 1)
        assert cov[0, 1] == pytest.approx(-1.0)
        assert cov[1, 0] == pytest.approx(-1.0)
        assert cov[2, 2] == 0.0
        assert cov[0, 2] == 0.0

    @staticmethod
    def wave(estimate=1.5, subjects=(), influence=(), rows=10):
        return weighting.Wave(
            period="2",
            rows=rows,
            treated=4,
            control=6,
            propensity=numpy.array([0.1, 0.4, 0.6, 0.8, 0.3, 0.9]),
            clipped=numpy.array([0.2, 0.4, 0.6, 0.8, 0.3, 0.7]),
            treatment=numpy.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            outcome=numpy.array([3.0, 2.0, 4.0, 1.0, 0.0, 2.0]),
            subjects=subjects,
            iterations=4,
            contrast=weighting.Contrast(
                estimate=estimate,
                lower=0.3,
                upper=0.6,
                treated=3.5,
                control=5.5,
                influence=numpy.asarray(influence, dtype=float),
                means=(0.0, 0.0),
            ),
        )

    def test_a_periodisation_builds_the_interval_from_the_variance(self):
        found = self.wave().assemble(0.25, 2.0)
        assert found.period == "2"
        assert found.standard_error == 0.5
        assert found.interval == (0.5, 2.5)
        assert found.converged is True
        assert found.iterations == 4
        assert found.clipped == pytest.approx(1 / 3)
        assert (found.propensity_min, found.propensity_max) == (0.1, 0.9)
        assert self.wave().assemble(-1.0, 2.0).standard_error == 0.0

    def test_a_referee_recomputes_and_compares_each_period(self):
        item = self.wave()
        p, t, y = item.clipped, item.treatment, item.outcome
        wt = numpy.where(t == 1, 1 / p, 0)
        wc = numpy.where(t == 0, 1 / (1 - p), 0)
        direct = (wt * y).sum() / wt.sum() - (wc * y).sum() / wc.sum()
        out = weighting.Periods(fitted=[self.wave(estimate=direct)]).referee(
            1e-9
        )
        out = out.encode()
        assert out["method"] == "independent_direct_hajek_recalculation"
        assert out["tolerance"] == 1e-9
        assert out["passed"] is True
        record = out["periods"][0]
        assert record["period"] == "2"
        assert record["estimate"] == pytest.approx(direct)
        assert record["propensity_range"] == [0.1, 0.9]
        assert (
            record["independent_method"] == "direct_normalized_weighted_means"
        )
        item = self.wave(estimate=direct + 0.1)
        off = weighting.Periods(fitted=[item]).referee(0.1 - 1e-9).encode()
        assert off["passed"] is False
        assert off["periods"][0]["absolute_difference"] == pytest.approx(0.1)

    def test_a_period_label_is_stable_text(self):
        assert (
            panel.Panel.label(pandas.Timestamp("2026-01-02"))
            == "2026-01-02T00:00:00"
        )
        assert panel.Panel.label(datetime.date(2026, 1, 2)) == "2026-01-02"
        assert panel.Panel.label(numpy.int64(3)) == "3"
        assert panel.Panel.label(numpy.float64(1.5)) == "1.5"
        assert panel.Panel.label("q1") == "q1"

    def test_an_imprint_changes_with_values_columns_and_index(self):
        base = pandas.DataFrame({"a": [1, 2]})
        digest = panel.Panel(
            frame=base, estimand=LongitudinalEstimation.make_estimand()
        ).imprint()
        assert len(digest) == 64
        assert (
            digest
            == panel.Panel(
                frame=base.copy(),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        )
        assert (
            digest
            != panel.Panel(
                frame=pandas.DataFrame({"a": [1, 3]}),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        )
        assert (
            digest
            != panel.Panel(
                frame=pandas.DataFrame({"b": [1, 2]}),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        )
        assert (
            digest
            != panel.Panel(
                frame=base.set_axis([5, 6]),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        )
        assert (
            digest
            != panel.Panel(
                frame=base.astype(float),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        )
        descriptor = json.dumps(
            {"columns": ["a"], "dtypes": ["int64"], "shape": [2, 1]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        expected = hashlib.sha256()
        expected.update(len(descriptor).to_bytes(8, "big"))
        expected.update(descriptor)
        expected.update(
            pandas.util.hash_pandas_object(base, index=True)
            .to_numpy()
            .tobytes()
        )
        assert digest == expected.hexdigest()

    def test_an_imprint_of_unhashable_values_is_an_input_error(self):
        with pytest.raises(errors.InputError, match="must be hashable"):
            panel.Panel(
                frame=pandas.DataFrame({"a": [[1], [2]]}),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()

    # estimator

    def test_an_estimator_needs_an_estimand_and_defaults_its_policy(self):
        with pytest.raises(errors.KindError, match="estimand must be Estimand"):
            estimator.Estimator("x")
        assert (
            estimator.Estimator(LongitudinalEstimation.make_estimand()).policy
            == declaration.Config()
        )

    def test_a_fit_reports_each_period_with_covariance_and_reference(self):
        result = estimator.Estimator(
            LongitudinalEstimation.make_estimand()
        ).fit(LongitudinalEstimation.make_frame())
        assert [p.period for p in result.periods] == ["0", "1", "2"]
        assert result.rows == Counts(received=180, used=180, dropped=0)
        assert result.reference["passed"] is True
        z = stats.norm.ppf(0.975)
        for index, found in enumerate(result.periods):
            assert found.standard_error == pytest.approx(
                math.sqrt(result.covariance[index][index])
            )
            assert found.interval[1] - found.estimate == pytest.approx(
                z * found.standard_error
            )
            assert 0.8 < found.estimate < 2.2
        assert result.diagnostics["period_count"] == 3
        assert result.diagnostics["subject_count"] == 60
        assert set(result.diagnostics["overlap"]) == {"0", "1", "2"}
        assert result.limitations["missingness"]["rows_dropped"] == 0
        assert result.digests == {
            "frame": panel.Panel(
                frame=LongitudinalEstimation.make_frame(),
                estimand=LongitudinalEstimation.make_estimand(),
            ).imprint()
        }

    def test_a_wave_rejects_thin_periods_and_arms(self):
        fitter = estimator.Estimator(LongitudinalEstimation.make_estimand())
        rows = panel.Panel(
            frame=LongitudinalEstimation.make_frame(),
            estimand=LongitudinalEstimation.make_estimand(),
        ).prepare(declaration.Config())[0]
        first = rows[rows.time == 0]
        with pytest.raises(
            errors.InputError, match="period 0 has insufficient rows: 7 < 8"
        ):
            fitter.wave(first.iloc[:7], 0)
        treated = first[first.treatment == 1].iloc[:9]
        one = pandas.concat([treated, first[first.treatment == 0].iloc[:1]])
        with pytest.raises(
            errors.InputError, match="insufficient treatment support"
        ):
            fitter.wave(one, 0)

    def test_a_wave_records_clipping_and_the_subjects(self):
        fitter = estimator.Estimator(
            LongitudinalEstimation.make_estimand(), declaration.Config(clip=0.3)
        )
        rows = panel.Panel(
            frame=LongitudinalEstimation.make_frame(),
            estimand=LongitudinalEstimation.make_estimand(),
        ).prepare(declaration.Config())[0]
        first = rows[rows.time == 0]
        found = fitter.wave(first, numpy.int64(0))
        assert found.period == "0"
        assert found.subjects == tuple(first["subject_id"].tolist())
        assert found.clipped.min() >= 0.3
        assert found.clipped.max() <= 0.7
        assert found.fraction == pytest.approx(
            numpy.mean(found.propensity != found.clipped)
        )
        assert found.fraction > 0

    def test_the_summary_and_limitations_name_the_method(self):
        limits = report.Scope(missingness="complete_case", dropped=4).encode()
        assert limits["missingness"] == {
            "policy": "complete_case",
            "rows_dropped": 4,
            "message": "Complete-case deletion is not a missing-at-random proof; "
            "the declared assumptions must cover missingness.",
        }
        assert limits["prior"]["status"] == "not_applicable"
        assert limits["distribution_shift"]["status"] == "not_evaluated"
        result = estimator.Estimator(
            LongitudinalEstimation.make_estimand()
        ).fit(LongitudinalEstimation.make_frame())
        assert result.diagnostics["method"] == (
            "period_specific_covariate_adjusted_hajek_ipw"
        )
        assert result.diagnostics["covariance_method"] == (
            "subject-aligned_influence_function_sandwich"
        )

    # report

    @pytest.fixture(scope="module")
    def fitted(self):
        return estimator.Estimator(LongitudinalEstimation.make_estimand()).fit(
            LongitudinalEstimation.make_frame()
        )

    def test_a_report_round_trips_through_its_dictionary(self, fitted):
        record = fitted.encode()
        assert record["rows"] == {"received": 180, "used": 180, "dropped": 0}
        assert report.Estimation.decode(record) == fitted
        assert set(record["digests"]) == {"frame"}

    @pytest.mark.parametrize(
        ("changes", "error", "message"),
        [
            ({"periods": ()}, errors.InputError, "needs at least one period"),
            (
                {"covariance": ((1.0,),)},
                errors.InputError,
                "square over periods",
            ),
            ({"rows": (1, 1, 0)}, errors.KindError, "rows must be Counts"),
            (
                {"diagnostics": []},
                errors.KindError,
                "diagnostics must be a mapping",
            ),
            (
                {"reference": None},
                errors.KindError,
                "reference must be a mapping",
            ),
            (
                {"digests": {}},
                errors.InputError,
                "digests must hold exactly the frame",
            ),
        ],
    )
    def test_an_invalid_report_is_rejected(
        self, fitted, changes, error, message
    ):
        with pytest.raises(error, match=message):
            dataclasses.replace(fitted, **changes)

    def test_a_report_rejects_repeated_labels_and_bad_covariance(self, fitted):
        first = fitted.periods[0]
        with pytest.raises(
            errors.InputError, match="period labels must be unique"
        ):
            dataclasses.replace(fitted, periods=(first, first, first))
        cov = [list(row) for row in fitted.covariance]
        cov[0][1] += 1.0
        with pytest.raises(errors.InputError, match="must be symmetric"):
            dataclasses.replace(fitted, covariance=tuple(map(tuple, cov)))
        cov[0][1] = math.nan
        with pytest.raises(errors.InputError, match="finite values"):
            dataclasses.replace(fitted, covariance=tuple(map(tuple, cov)))
