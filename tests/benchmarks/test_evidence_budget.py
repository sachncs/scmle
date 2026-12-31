"""Budget compliance and kill-and-resume evidence for claim C7."""

import json

import pytest

from benchmarks import acceptance
from benchmarks.evidence import budget
from benchmarks.evidence.budget import practice
from benchmarks.sota import scmle_runner
from scmle.contracts import errors
from scmle.runtime import limits


class TestEvidenceBudget:
    """The evidence budget tests."""

    @staticmethod
    def minimum() -> int:
        variables = acceptance.load()
        rule = variables[budget.VARIABLE].rule
        assert isinstance(rule, acceptance.Floor)
        return rule.minimum(variables["alpha"].value)

    @staticmethod
    def document(
        hits: int,
        trials: int,
        same: int = 3,
        cases: int = 3,
        real: tuple[int, int] | None = None,
        refused: int = 0,
    ) -> dict:
        good, runs = (hits, trials) if real is None else real
        return {
            "settings": practice.settings(),
            "practicerule": practice.RULE,
            "compliance": {"hits": hits, "trials": trials},
            "resume": {"identical": same, "trials": cases},
            "real": {
                "hits": good,
                "trials": runs,
                "refused": refused,
                "runs": [],
            },
            "realsettings": budget.realsettings(),
            "code": practice.current(),
            "realcode": budget.realcode(),
        }

    def test_the_floor_minimum_is_the_one_the_thresholds_file_states(self):
        # the derivation in the thresholds file says 299 runs pass at all
        assert self.minimum() == 299

    def test_too_few_runs_is_not_measured_and_says_how_many_more(self):
        value, verdict = budget.summary(self.document(20, 20))
        assert verdict == "not measured"
        assert f"{self.minimum() - 20} more real runs needed" in value

    def test_the_practice_project_alone_never_passes(self):
        full = self.minimum()
        found = budget.summary(self.document(full, full, real=(46, 46)))
        assert found[1] == "not measured"
        assert f"{full - 46} more real runs needed" in found[0]
        assert budget.summary(self.document(full, full, real=(0, 0)))[1] == (
            "not measured"
        )

    def test_the_real_family_alone_decides(self):
        full = self.minimum()
        real = self.document(full, full, real=(full - 1, full))
        practice = self.document(0, full, real=(full, full))
        assert budget.summary(real)[1] == "fail"
        assert budget.summary(practice)[1] == "pass"
        assert "not deciding" in budget.summary(practice)[0]

    def test_refusals_are_counted_apart_and_never_pass_or_fail(self):
        full = self.minimum()
        value, verdict = budget.summary(
            self.document(full, full, real=(full - 5, full - 5), refused=5)
        )
        assert verdict == "not measured"
        assert "5 refused before starting" in value
        found = budget.summary(
            self.document(full, full, real=(full, full), refused=9)
        )
        assert found[1] == "pass"

    def test_practice_runs_under_the_old_rule_are_kept_and_labelled(self):
        full = self.minimum()
        old = self.document(full, full, real=(full, full))
        del old["practicerule"]
        old["settings"] = {"budget_seconds": 20, "grace_seconds": 2.0}
        old["code"] = "0" * 64
        assert budget.problems(old) == []
        value, verdict = budget.summary(old)
        assert verdict == "pass"
        assert "old rule, not deciding" in value
        assert "20 s + 2 s grace" in value

    def test_a_run_is_judged_against_the_budget_plus_the_slack(self):
        limit = practice.allowance(30)
        assert limit == pytest.approx(30 + limits.SLACK_SECONDS)
        assert budget.judge({"seconds": limit, "model": "m"}, limit) == (
            "compliant"
        )
        assert budget.judge({"seconds": limit + 0.01, "model": "m"}, limit) == (
            "over"
        )
        assert (
            budget.judge({"seconds": 1.0, "blocked": "no"}, limit) == "refused"
        )
        assert budget.judge({"timed_out": True}, limit) == "killed"
        assert budget.judge({"timed_out": False, "error": "x"}, limit) == (
            "crashed"
        )

    def test_every_pass_runs_a_table_with_its_own_seed(self):
        seeds = {budget.seeded("quality", 363621, n) for n in range(3)}
        assert len(seeds) == 3
        assert budget.seeded("quality", 363621, 0) == scmle_runner.seed_for(
            363621, 0, 0
        )

    def test_a_document_without_the_real_family_is_not_current(self):
        old = self.document(1, 1)
        del old["real"]
        assert budget.problems(old) == [
            "budget: the real family is not measured"
        ]

    def test_overruns_are_named_worst_first(self):
        family = {
            "runs": [
                {"id": 1, "compliant": True, "over_seconds": -3.0},
                {"id": 2, "compliant": False, "over_seconds": 4.5},
                {
                    "id": 3,
                    "compliant": False,
                    "over_seconds": None,
                    "timed_out": True,
                },
                {
                    "id": 5,
                    "compliant": False,
                    "over_seconds": None,
                    "timed_out": False,
                },
                {"id": 4, "compliant": False, "over_seconds": 60.0, "pass": 2},
                {"id": 6, "compliant": False, "refused": True},
            ]
        }
        assert budget.overruns(family) == (
            "3 killed, 5 crashed, 4/2 +60 s, 2 +4.5 s"
        )
        assert budget.overruns({"runs": []}) == ""

    def test_the_budget_doubles_for_every_tenfold_more_cells(self):
        assert budget.allot(600) == 30
        assert budget.allot(10_000) == 30
        assert budget.allot(10_001) == 60
        assert budget.allot(100_000) == 60
        assert budget.allot(572_385) == 120

    def test_every_real_table_loads_with_its_target(self):
        for source, ident in budget.tables()[:2]:
            frame, target, options = budget.load(source, ident)
            assert target in frame
            assert options["task"] in {"classification", "regression"}
        with pytest.raises(errors.InputError):
            budget.load("elsewhere", 1)

    def test_a_run_whose_kill_time_falls_past_the_window_does_not_start(self):
        source, ident = budget.tables()[-1]
        found = budget.attempt(1, source, ident, practice.ROOT, 0.0)
        assert found["started"] is False
        assert found["seed"] == budget.seeded(source, ident, 1)
        assert "run_seconds" not in found

    def test_every_run_within_budget_at_the_minimum_passes(self):
        assert (
            budget.summary(self.document(self.minimum(), self.minimum()))[1]
            == "pass"
        )

    def test_one_run_over_at_the_minimum_fails(self):
        assert (
            budget.summary(self.document(self.minimum() - 1, self.minimum()))[1]
            == "fail"
        )

    def test_a_resume_that_differs_fails_whatever_the_runs(self):
        value, verdict = budget.summary(
            self.document(self.minimum(), self.minimum(), same=2)
        )
        assert verdict == "fail"
        assert "identical in 2 of 3" in value
        assert budget.summary(self.document(5, 5, same=2))[1] == "fail"

    def test_no_kill_case_cannot_pass(self):
        assert (
            budget.summary(self.document(self.minimum(), self.minimum(), 0, 0))[
                1
            ]
            == "fail"
        )

    def test_malformed_documents_are_refused(self):
        with pytest.raises(errors.InputError):
            budget.summary({"compliance": {}})
        with pytest.raises(errors.InputError):
            budget.summary(self.document(5, 4))

    def test_the_allowance_has_no_grace_share(self):
        assert practice.allowance(20) == pytest.approx(
            20 + limits.SLACK_SECONDS
        )
        assert practice.allowance(240) - 240 == pytest.approx(
            limits.SLACK_SECONDS
        )

    def test_differences_name_each_differing_field(self):
        found = practice.differences(
            {"a": 1, "b": [1]}, {"a": 1, "b": [2], "c": 0}
        )
        assert found == ["b: [1] != [2]", "c: None != 0"]
        assert practice.differences({"a": 1}, {"a": 1}) == []

    def test_nan_scores_compare_equal_after_cleaning(self):
        nan = float("nan")
        assert practice.clean({"s": [nan, 1.0]}) == {"s": [None, 1.0]}

    def test_problems_flag_other_code_and_other_settings(self):
        assert budget.problems(self.document(1, 1)) == []
        stale = self.document(1, 1) | {"code": "0" * 64}
        assert budget.problems(stale) == [
            "budget: measurements are for other code"
        ]
        moved = self.document(1, 1)
        moved["settings"] = {**moved["settings"], "budget_seconds": 1}
        assert budget.problems(moved) == [
            "budget: measurements are for other settings"
        ]

    def test_the_real_fingerprint_covers_the_product_code(self, tmp_path):
        for name in practice.PRODUCT:
            folder = tmp_path / name
            folder.mkdir()
            (folder / "unit.py").write_text("x = 1\n", encoding="utf-8")
        before = practice.product(tmp_path)
        for name in practice.PRODUCT:
            (tmp_path / name / "unit.py").write_text(
                "x = 2\n", encoding="utf-8"
            )
            assert practice.product(tmp_path) != before
            (tmp_path / name / "unit.py").write_text(
                "x = 1\n", encoding="utf-8"
            )
        assert practice.product(tmp_path) == before

    def test_the_product_packages_include_what_a_run_executes(self):
        assert {"pipeline", "runtime", "models", "api"} <= set(practice.PRODUCT)
        for name in practice.PRODUCT:
            assert (practice.PACKAGE / name).is_dir()

    def test_an_unknown_child_mode_is_refused(self):
        with pytest.raises(errors.InputError):
            practice.child(["walk"])
        with pytest.raises(errors.InputError):
            budget.table(["quality"])
        with pytest.raises(errors.InputError):
            budget.table(["quality", "1", "d", "30"])

    def test_the_stored_measurements_are_for_the_current_code(self):
        assert budget.problems() == []
        stored = json.loads(budget.PATH.read_text(encoding="utf-8"))
        assert stored["compliance"]["trials"] == len(
            stored["compliance"]["runs"]
        )
        assert stored["resume"]["trials"] == len(practice.KILL_POINTS)
        real = stored["real"]
        refused = [r for r in real["runs"] if r["refused"]]
        assert real["refused"] == len(refused)
        assert real["trials"] == len(real["runs"]) - len(refused)
        assert real["hits"] == sum(r["compliant"] for r in real["runs"])
        for run in real["runs"]:
            assert run["compliant"] == (run["outcome"] == "compliant")
            if run["compliant"]:
                assert (
                    run["run_seconds"] <= run["budget"] + limits.SLACK_SECONDS
                )
