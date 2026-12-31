"""Pins how the robustness checks are wired, and what each stage is handed."""

import numpy

from scmle.assurance.charter import contracts
from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import coverage
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness import qualify
from scmle.assurance.robustness import shift
from scmle.assurance.robustness import stability
from scmle.contracts import qualification
from tests.unit.test_robustness_qualify import RICH
from tests.unit.test_robustness_qualify import RobustnessQualify


class RobustnessQualifyMutants:
    """Fixtures and helpers the robustness qualify mutants tests share."""

    @staticmethod
    def certified_store(tmp_path, *, stability_too=True, shift_too=True):
        """A certificate store issued for the code that is running now."""
        policy = certificates.Standard(recall=0.8, alarms=0.05, confidence=0.95)
        issued = []
        wanted = []
        if stability_too:
            wanted.append(
                (
                    stability.DETECTOR_ID,
                    stability.Assessment.fingerprint(),
                    stability.DEFECT_TYPES,
                )
            )
        if shift_too:
            wanted += [
                (detector, shift.Comparison.fingerprint(), (shift.DEFECT_TYPE,))
                for detector in (shift.C2ST_ID, shift.MMD_ID)
            ]
        for detector, digest, defects in wanted:
            proofs = [
                qualification.Certificate(
                    detector=detector,
                    defect=defect,
                    planted=300,
                    detected=300,
                    clean=500,
                    alarms=0,
                    seeds=(0, "c", 0),
                )
                for defect in defects
            ]
            issued.append(
                certificates.Certification.certify(
                    detector, digest, "c" * 64, (0,), proofs, policy
                )
            )
        certificates.Store(issued).save(tmp_path / qualify.F6_STORE)


class Capture:
    """Stands in for `stability.Assessment` and records what it is given.

    Each call records the constructor's keywords, and `run` adds its own.
    """

    def __init__(self):
        self.calls = []
        self.real = stability.Assessment

    def adjudication(self, store):
        return self.real.adjudication(store)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self

    def run(self, **options):
        self.calls[-1].update(options)
        return f"verdict-{len(self.calls)}"


class Shifts:
    def __init__(self):
        self.calls = []

    def __call__(self, sample, reference, seed, **options):
        self.calls.append((sample, reference, seed, options))
        return "shift-result"


class TestRobustnessQualifyMutants:
    """The robustness qualify mutants tests."""

    def test_the_constants_are_the_documented_ones(self):
        assert qualify.F6_STORE == "f6_certificates.json"
        assert qualify.BUDGET_SECONDS == 60.0
        assert qualify.MAX_FINDINGS == 50
        assert qualify.MAX_BOOTSTRAP == 100
        assert qualify.MAX_CURVE_PERMUTATIONS == 200
        assert qualify.MIN_PERMUTATIONS == 99
        assert qualify.MAX_PERMUTATIONS == 499
        assert qualify.MAX_REFERENCE_ROWS == 20000

    def test_a_missing_store_gives_a_note_naming_the_file(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        assert found.store_note == (
            f"f6_certificates.json not found at {tmp_path / 'f6_certificates.json'}"
            ": detectors are descriptive"
        )
        assert found.kernel is certificates.Authority.DESCRIPTIVE

    def test_an_unreadable_store_is_descriptive_with_the_reason(self, tmp_path):
        (tmp_path / qualify.F6_STORE).write_text("not json", encoding="utf-8")
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        assert found.store_note.startswith("f6_certificates.json unreadable (")
        assert found.store_note.endswith("): detectors are descriptive")
        assert found.gate is certificates.Authority.DESCRIPTIVE

    def test_a_current_store_lets_every_check_gate(self, tmp_path):
        RobustnessQualifyMutants.certified_store(tmp_path)
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        assert found.store_note == ""
        assert found.gate is certificates.Authority.GATING
        assert found.classifier is certificates.Authority.GATING
        assert found.kernel is certificates.Authority.GATING
        assert found.note == "" and found.rule == stability.DEFAULT_RULE

    def test_each_gate_follows_its_own_certificate(self, tmp_path):
        RobustnessQualifyMutants.certified_store(tmp_path, stability_too=False)
        frame, codes = RobustnessQualify.world()
        only_shift = RobustnessQualify.run(frame, codes, tmp_path)
        assert only_shift.gate is certificates.Authority.DESCRIPTIVE
        assert only_shift.classifier is certificates.Authority.GATING
        assert only_shift.kernel is certificates.Authority.GATING
        RobustnessQualifyMutants.certified_store(tmp_path, shift_too=False)
        only_stability = RobustnessQualify.run(frame, codes, tmp_path)
        assert only_stability.gate is certificates.Authority.GATING
        assert only_stability.classifier is certificates.Authority.DESCRIPTIVE
        assert only_stability.kernel is certificates.Authority.DESCRIPTIVE

    def test_another_rule_is_descriptive_and_says_so(self, tmp_path):
        RobustnessQualifyMutants.certified_store(tmp_path)
        frame, codes = RobustnessQualify.world()
        rule = stability.Thresholds(agreement=0.7, band=0.5, exclusion=0.8)
        found = RobustnessQualify.run(frame, codes, tmp_path, rule=rule)
        assert found.rule == rule
        assert found.gate is certificates.Authority.DESCRIPTIVE
        assert found.note == (
            "the chartered stability thresholds differ from the certified rule: "
            "the verdicts are descriptive"
        )
        assert found.classifier is certificates.Authority.GATING

    def test_the_reasons_stability_was_not_run_are_worded_exactly(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        many = RobustnessQualify.run(frame, codes, tmp_path, multiclass=True)
        assert many.stability_note == (
            "the target has more than two classes: findings use Kruskal-Wallis "
            "and the rank-correlation stability estimator does not apply"
        )
        empty = RobustnessQualify.run(frame, codes, tmp_path, survivors=[])
        assert empty.stability_note == "no finding survived exploration"
        few = RobustnessQualify.run(
            frame,
            codes,
            tmp_path,
            choices=(
                contracts.Choice(
                    name="imputation",
                    options=("median", "mice"),
                    default="median",
                ),
            ),
        )
        assert few.stability_note == (
            "the declared choices give 1 specification(s) this estimator can "
            "vary; at least 4 are needed, so no finding can be called stable"
        )
        assert few.findings == ()

    def test_a_multiclass_target_wins_over_the_other_reasons(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        both = RobustnessQualify.run(
            frame, codes, tmp_path, multiclass=True, survivors=[]
        )
        assert both.stability_note.startswith("the target has more than two")
        assert both.grid is not None

    def test_exactly_the_minimum_number_of_specifications_is_enough(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        four = (
            contracts.Choice(
                name="imputation",
                options=("median", "complete_case"),
                default="median",
            ),
            contracts.Choice(
                name="outlier_rule",
                options=("none", "winsorize"),
                default="none",
            ),
        )
        found = RobustnessQualify.run(frame, codes, tmp_path, choices=four)
        assert len(found.grid.specs) == 4
        assert found.stability_note == "" and len(found.findings) == 1

    def test_the_applicable_choices_and_dropped_options_are_reported(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(frame, codes, tmp_path)
        applicable, notes = stability.Step.actionable(RICH)
        assert found.applicable == applicable and found.notes == notes
        assert isinstance(found.notes, tuple)
        assert found.grid.total == 18

    def test_each_survivor_is_assessed_with_its_own_slice_and_the_shared_budget(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        strata = numpy.arange(len(frame)) % 5
        found = RobustnessQualify.run(
            frame,
            codes,
            tmp_path,
            survivors=["a", "b"],
            seed=11,
            permutations=1000,
            strata=strata,
            budget=10.0,
        )
        assert found.findings == ("verdict-1", "verdict-2")
        first, second = capture.calls
        assert first["name"] == "a" and second["name"] == "b"
        assert first["values"].tolist() == frame["a"].tolist()
        assert second["values"].tolist() == frame["b"].tolist()
        assert first["values"].dtype == float and first["codes"].dtype == float
        assert first["codes"].tolist() == codes.tolist()
        assert first["grid"] is found.grid and first["seed"] == 11
        assert second["grid"] is found.grid and second["seed"] == 11
        assert first["bootstrap"] == second["bootstrap"] == 100
        assert first["permutations"] == second["permutations"] == 200
        assert first["budget"] == second["budget"] == 5.0
        assert first["strata"] is strata and second["strata"] is strata
        assert first["gate"] is certificates.Authority.DESCRIPTIVE
        assert second["gate"] is certificates.Authority.DESCRIPTIVE
        assert first["rule"] == second["rule"] == stability.DEFAULT_RULE
        assert (
            set(first)
            == set(second)
            == {
                "name",
                "values",
                "codes",
                "grid",
                "seed",
                "bootstrap",
                "strata",
                "permutations",
                "budget",
                "gate",
                "rule",
            }
        )

    def test_the_curve_uses_the_charter_permutations_when_fewer_than_the_cap(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        RobustnessQualify.run(frame, codes, tmp_path, permutations=150)
        assert capture.calls[0]["permutations"] == 150
        RobustnessQualify.run(frame, codes, tmp_path, permutations=200)
        assert capture.calls[1]["permutations"] == 200
        RobustnessQualify.run(frame, codes, tmp_path, permutations=201)
        assert capture.calls[2]["permutations"] == 200

    def test_the_default_budget_is_shared_equally_and_the_rule_is_passed_on(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        rule = stability.Thresholds(agreement=0.9, band=0.4, exclusion=0.7)
        qualify.Stage(
            features=frame,
            codes=codes,
            survivors=["a", "b", "g"][:2],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            directory=tmp_path,
            rule=rule,
        ).run()
        assert capture.calls[0]["budget"] == 30.0
        assert capture.calls[0]["rule"] == rule
        assert capture.calls[0]["strata"] is None

    def test_a_cap_on_the_findings_keeps_the_first_ones_in_order(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        monkeypatch.setattr(qualify, "MAX_FINDINGS", 2)
        frame, codes = RobustnessQualify.world()
        frame["c"] = frame["b"]
        found = RobustnessQualify.run(
            frame, codes, tmp_path, survivors=["b", "a", "c"]
        )
        assert [call["name"] for call in capture.calls] == ["b", "a"]
        assert found.notes[-1] == "only the first 2 of 3 findings were assessed"
        assert capture.calls[0]["budget"] == 30.0
        exact = RobustnessQualify.run(
            frame, codes, tmp_path, survivors=["b", "a"]
        )
        assert not any("were assessed" in note for note in exact.notes)

    def test_no_assessment_runs_when_a_reason_stops_it(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        RobustnessQualify.run(frame, codes, tmp_path, multiclass=True)
        RobustnessQualify.run(frame, codes, tmp_path, survivors=[])
        assert capture.calls == []

    def test_the_shift_check_gets_the_candidates_the_reference_and_the_gates(
        self, tmp_path, monkeypatch
    ):
        RobustnessQualifyMutants.certified_store(tmp_path)
        capture = Shifts()
        monkeypatch.setattr(shift.Shift, "assess", capture)
        frame, codes = RobustnessQualify.world()
        reference = frame.copy()
        found = RobustnessQualify.run(
            frame,
            codes,
            tmp_path,
            candidates=["b", "ghost", "a"],
            reference=reference,
            seed=4,
            permutations=250,
        )
        assert found.shift == "shift-result"
        ((sample, given, seed, options),) = capture.calls
        assert list(sample.columns) == ["b", "a"]
        assert given is not None and len(given) == len(frame)
        assert seed == 4
        assert options == {
            "permutations": 250,
            "classifier": certificates.Authority.GATING,
            "kernel": certificates.Authority.GATING,
        }

    def test_the_shift_permutations_are_clamped_to_the_documented_range(
        self, tmp_path, monkeypatch
    ):
        capture = Shifts()
        monkeypatch.setattr(shift.Shift, "assess", capture)
        frame, codes = RobustnessQualify.world()
        for asked, wanted in (
            (20, 99),
            (99, 99),
            (300, 300),
            (499, 499),
            (900, 499),
        ):
            RobustnessQualify.run(frame, codes, tmp_path, permutations=asked)
            assert capture.calls[-1][3]["permutations"] == wanted
        assert capture.calls[0][1] is None

    def test_the_sample_and_the_reference_are_cut_to_the_row_limit(
        self, tmp_path, monkeypatch
    ):
        capture = Shifts()
        monkeypatch.setattr(shift.Shift, "assess", capture)
        monkeypatch.setattr(qualify, "MAX_REFERENCE_ROWS", 50)
        frame, codes = RobustnessQualify.world(rows=120)
        RobustnessQualify.run(
            frame, codes, tmp_path, reference=frame.iloc[::-1]
        )
        ((sample, given, seed, options),) = capture.calls
        assert seed == 1 and set(options) == {
            "permutations",
            "classifier",
            "kernel",
        }
        assert len(sample) == 50 and len(given) == 50
        assert sample.index.tolist() == list(range(50))
        assert given.index.tolist() == list(range(119, 69, -1))

    def test_the_default_candidates_are_none(self, tmp_path, monkeypatch):
        capture = Shifts()
        monkeypatch.setattr(shift.Shift, "assess", capture)
        frame, codes = RobustnessQualify.world()
        qualify.Stage(
            features=frame,
            codes=codes,
            survivors=[],
            multiclass=False,
            choices=RICH,
            seed=1,
            permutations=20,
            directory=tmp_path,
        ).run()
        assert capture.calls[0][0].shape == (len(frame), 0)

    def test_subgroup_rows_are_reported_for_the_named_columns_only(
        self, tmp_path
    ):
        frame, codes = RobustnessQualify.world()
        found = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["missing", "g", "a"][:2]
        )
        assert {row.level for row in found.coverage} == {"u", "v"}
        assert found.coverage == tuple(
            coverage.Cell.represent(frame["g"], None)
        )
        nothing = RobustnessQualify.run(frame, codes, tmp_path)
        assert nothing.coverage == ()

    def test_a_reference_without_the_column_leaves_the_deployment_share_unknown(
        self,
        tmp_path,
    ):
        frame, codes = RobustnessQualify.world()
        reference = frame.drop(columns=["g"])
        found = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["g"], reference=reference
        )
        assert {row.status.value for row in found.coverage} == {"unverifiable"}
        full = frame.copy()
        full["g"] = "u"
        shares = coverage.Cell.shares(full["g"])
        expected = coverage.Cell.represent(frame["g"], shares)
        found = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["g"], reference=full
        )
        assert found.coverage == tuple(expected)

    def test_the_coverage_shares_come_from_the_whole_reference(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(qualify, "MAX_REFERENCE_ROWS", 10)
        frame, codes = RobustnessQualify.world(rows=100)
        reference = frame.copy()
        reference["g"] = ["u"] * 50 + ["v"] * 50
        found = RobustnessQualify.run(
            frame, codes, tmp_path, sensitive=["g"], reference=reference
        )
        assert found.coverage == tuple(
            coverage.Cell.represent(
                frame["g"], coverage.Cell.shares(reference["g"])
            )
        )

    def test_the_forward_check_says_why_it_was_not_run(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        plain = RobustnessQualify.run(frame, codes, tmp_path)
        assert plain.forward.reason == (
            "the data are not temporal: no forward check"
        )
        timed = RobustnessQualify.run(frame, codes, tmp_path, temporal=True)
        assert timed.forward.reason == (
            "F is the final test set, which only the final evaluation opens; the "
            "forward check was not run in this stage"
        )
        assert plain.forward.findings == () and plain.forward.opened is False

    def test_the_fragile_names_keep_the_order_of_the_findings(self):
        def finding(name, status):
            return stability.Stability(
                name=name,
                status=status,
                reason="r",
                headline=None,
                numbers={},
                specs=(),
                skipped=(),
                attribution={},
                curve=None,
                check=None,
            )

        names = ("x", "y", "z")
        statuses = (stability.FRAGILE, stability.STABLE, stability.FRAGILE)
        pieces = tuple(
            finding(n, s) for n, s in zip(names, statuses, strict=True)
        )
        holder = qualify.Robustness(
            grid=None,
            applicable=(),
            findings=pieces,
            stability_note="",
            notes=(),
            shift=None,
            coverage=(),
            forward=None,
            gate=certificates.Authority.DESCRIPTIVE,
            classifier=certificates.Authority.DESCRIPTIVE,
            kernel=certificates.Authority.DESCRIPTIVE,
            store_note="",
        )
        assert holder.fragile == ("x", "z")
        assert holder.rule == stability.DEFAULT_RULE and holder.note == ""

    def test_the_charter_seed_orders_the_specification_subset(self, tmp_path):
        frame, codes = RobustnessQualify.world()
        applicable = stability.Step.actionable(RICH)[0]
        first = RobustnessQualify.run(frame, codes, tmp_path, seed=1)
        second = RobustnessQualify.run(frame, codes, tmp_path, seed=2)
        assert first.grid.specs == multiverse.Grid.universe(applicable, 1).specs
        assert (
            second.grid.specs == multiverse.Grid.universe(applicable, 2).specs
        )
        assert first.grid.specs != second.grid.specs

    def test_a_single_survivor_gets_the_whole_budget(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        RobustnessQualify.run(frame, codes, tmp_path, budget=8.0)
        assert capture.calls[0]["budget"] == 8.0

    def test_integer_columns_and_codes_are_handed_over_as_floats(
        self, tmp_path, monkeypatch
    ):
        capture = Capture()
        monkeypatch.setattr(stability, "Assessment", capture)
        frame, codes = RobustnessQualify.world()
        frame["n"] = numpy.arange(len(frame))
        RobustnessQualify.run(
            frame, codes.round().astype(int), tmp_path, survivors=["n"]
        )
        call = capture.calls[0]
        assert call["values"].dtype == numpy.float64
        assert call["codes"].dtype == numpy.float64
