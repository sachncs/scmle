"""Pins for the ledger file, the confirmation record and the exploration plan.

Like `test_ledger_mutants`, each test exists because a mutation of the code
survived the broader tests.
"""

from fractions import Fraction
import json
import re

import numpy
import pandas
import pytest

from scmle.assurance.custody import sealed
from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import governed
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import signing
from scmle.data.splitting.splitters import lockbox
from scmle.runtime import randomness
from tests.unit.test_charter_contracts import CharterContracts

TEN_PERCENT = Fraction(1, 10)


class TestLedgerMutantsIo:
    """The ledger mutants io tests."""

    @staticmethod
    def raises(error, message):
        return pytest.raises(error, match=f"^{re.escape(message)}$")

    @staticmethod
    def fresh(path=None, alpha=TEN_PERCENT, rule=online_fdr.ELOND):
        return scmle.assurance.ledger.ledger.Ledger.create(
            path,
            charter_hash="c" * 64,
            config=online_fdr.Settings(rule=rule, alpha=alpha),
            alpha=Fraction(1, 20),
            seed=7,
        )

    @staticmethod
    def signal_data(rows=300, seed=0):
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {"s": rng.normal(size=rows), "n": rng.normal(size=rows)}
        )
        return features, pandas.Series(
            0.9 * features["s"] + rng.normal(size=rows)
        )

    @staticmethod
    def spec(column, name=None, direction=bivariate.TWO_SIDED):
        return scmle.assurance.ledger.ledger.Test.create(
            name=name or f"{column}~y",
            family="f",
            statistic="spearman",
            null="no association",
            column=column,
            direction=direction,
        )

    # --- ledger -----------------------------------------------------------------

    def test_files_are_written_with_sorted_keys_and_nested_folders(
        self, tmp_path
    ):
        path = (
            tmp_path / "deep" / "er" / scmle.assurance.ledger.ledger.FILE_NAME
        )
        ledger = self.fresh(path)
        features, target = self.signal_data()
        ledger.test(ledger.register(self.spec("s")), features, target)
        for line in path.read_text(encoding="utf-8").splitlines():
            keys = list(json.loads(line))
            assert keys == sorted(keys)
            assert line == json.dumps(json.loads(line), sort_keys=True)

    def test_open_creates_missing_folders_and_passes_the_horizon(
        self, tmp_path
    ):
        charter = CharterContracts.make_charter()
        ledger = scmle.assurance.ledger.ledger.Ledger.open(
            tmp_path / "a" / "b", charter, horizon=4
        )
        assert ledger.config.horizon == 4
        again = scmle.assurance.ledger.ledger.Ledger.open(
            tmp_path / "a" / "b", charter, horizon=4
        )
        assert again.head == ledger.head
        with self.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            "ledger was created with a different rule",
        ):
            scmle.assurance.ledger.ledger.Ledger.open(
                tmp_path / "a" / "b", charter, horizon=5
            )

    def test_load_checks_the_recorded_head(self, tmp_path):
        path = tmp_path / scmle.assurance.ledger.ledger.FILE_NAME
        ledger = self.fresh(path)
        assert (
            scmle.assurance.ledger.ledger.Ledger.load(path, ledger.head).head
            == ledger.head
        )
        with self.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            "ledger head does not match the recorded head: rows were removed "
            "from the end or the file was replaced",
        ):
            scmle.assurance.ledger.ledger.Ledger.load(path, "0" * 64)

    @staticmethod
    def rechained(rows):
        previous = scmle.assurance.ledger.ledger.GENESIS
        out = []
        for index, row in enumerate(rows):
            row["seq"] = index
            row["prev"] = previous
            row["hash"] = signing.Signer.digest(
                {k: row[k] for k in ("seq", "kind", "body", "prev")}
            )
            previous = row["hash"]
            out.append(row)
        return out

    @staticmethod
    def write_rows(path, rows):
        path.write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def explored_file(tmp_path, p_value=1e-6):
        path = tmp_path / scmle.assurance.ledger.ledger.FILE_NAME
        ledger = TestLedgerMutantsIo.fresh(path)
        handle = ledger.register(TestLedgerMutantsIo.spec("n"))
        ledger.record(
            handle,
            bivariate.Outcome(p=p_value, statistic=0.1, effect=0.1, n=100),
        )
        return path

    def test_a_wrong_sequence_number_alone_breaks_the_chain(self, tmp_path):
        path = self.explored_file(tmp_path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1]["seq"] = 5
        rows[1]["hash"] = signing.Signer.digest(
            {k: rows[1][k] for k in ("seq", "kind", "body", "prev")}
        )
        self.write_rows(path, rows)
        with self.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            "ledger chain broken at row 1",
        ):
            scmle.assurance.ledger.ledger.Ledger.load(path)

    @staticmethod
    def stored_e_with_error(tmp_path, p_value, relative_error):
        path = TestLedgerMutantsIo.explored_file(tmp_path, p_value)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        result = next(r for r in rows if r["kind"] == "result")
        expected = online_fdr.Calibrator().calibrate(p_value)
        shifted = expected + relative_error * max(1.0, expected)
        result["body"]["evidence"]["e"] = shifted
        result["body"]["e_value"] = shifted
        TestLedgerMutantsIo.write_rows(
            path, TestLedgerMutantsIo.rechained(rows)
        )
        return path

    @pytest.mark.parametrize("p_value", [1e-6, 0.5])
    def test_the_calibration_tolerance_is_one_part_in_a_trillion(
        self, tmp_path, p_value
    ):
        inside = self.stored_e_with_error(tmp_path / "in", p_value, 0.5e-12)
        scmle.assurance.ledger.ledger.Ledger.load(inside)
        outside = self.stored_e_with_error(tmp_path / "out", p_value, 1.5e-12)
        with self.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            "stored e-value is not the calibrated p",
        ):
            scmle.assurance.ledger.ledger.Ledger.load(outside)

    def test_a_result_row_without_a_reason_loads_with_an_empty_one(
        self, tmp_path
    ):
        path = self.explored_file(tmp_path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        del next(r for r in rows if r["kind"] == "result")["body"]["reason"]
        self.write_rows(path, self.rechained(rows))
        loaded = scmle.assurance.ledger.ledger.Ledger.load(path)
        assert next(iter(loaded.results.values())).reason == ""

    def test_a_hypothesis_without_a_column_reads_the_first_one(self):
        features, target = self.signal_data()
        ledger = self.fresh()
        plain = scmle.assurance.ledger.ledger.Test.create(
            name="first", family="f", statistic="spearman", null="x"
        )
        result = ledger.test(ledger.register(plain), features, target)
        expected = bivariate.Spearman().calculate(
            features["s"].to_numpy(), target.to_numpy()
        )
        assert result.check.p_value == expected.p

    def test_the_direction_and_seed_path_reach_the_check(self):
        features, target = self.signal_data()
        ledger = self.fresh()
        up = ledger.test(
            ledger.register(self.spec("n", "up", bivariate.GREATER)),
            features,
            target,
        )
        down = ledger.test(
            ledger.register(self.spec("n", "down", bivariate.LESS)),
            features,
            target,
        )
        both = bivariate.Spearman().calculate(
            features["n"].to_numpy(), target.to_numpy()
        )
        assert (
            up.check.p_value
            == bivariate.Spearman()
            .calculate(
                features["n"].to_numpy(), target.to_numpy(), bivariate.GREATER
            )
            .p
        )
        assert up.check.p_value + down.check.p_value == pytest.approx(1.0)
        assert up.check.p_value != both.p
        assert (
            up.check.seeds
            == randomness.Stream(
                seed=7, component="ledger.spearman", index=0
            ).path()
        )
        assert (
            down.check.seeds
            == randomness.Stream(
                seed=7, component="ledger.spearman", index=1
            ).path()
        )

    # --- confirmation record ----------------------------------------------------

    @staticmethod
    def locate(features, target):
        log = sealed.Journal()
        locked = lockbox.Resident(features, target, tuple(range(len(target))))
        return sealed.Locker("C", locked, log)

    @staticmethod
    def explored_ledger(alpha=TEN_PERCENT, control_observed=5):
        features, target = TestLedgerMutantsIo.signal_data(600, 1)
        ledger = TestLedgerMutantsIo.fresh(None, alpha)
        explore.Plan.hypothesize(features, explore.NUMERIC).explore(
            ledger, features, target
        )
        ledger.negatives(
            controls.Control.summarize(
                "permuted_target", "strata", control_observed, (0,) * 20
            ).encode()
        )
        return ledger

    def test_the_claims_file_is_indented_sorted_json_in_a_new_folder(
        self, tmp_path
    ):
        ledger = self.explored_ledger()
        features, target = self.signal_data(400, 2)
        result = confirm.Opening.confirm(
            ledger, self.locate(features, target), alpha=Fraction(1, 20)
        )
        path = tmp_path / "new" / "folder" / confirm.CLAIMS_FILE
        result.write(path)
        assert path.read_text(encoding="utf-8") == (
            json.dumps(result.encode(), indent=2, sort_keys=True) + "\n"
        )

    def test_assumptions_are_stated_in_full(self):
        texts = confirm.Verification.assumptions(budget.Correction.BY, 3)
        assert texts == (
            (
                "FDR <= alpha * m0 / m under arbitrary dependence (rule by, "
                "family of 3 survivors fixed before C was opened)"
            ),
            (
                "rows of C are independent of rows of X (grouped split by entity, "
                "embargo for temporal data)"
            ),
            "C was opened once and its rows were used only by this confirmation",
            (
                "each statistic is valid under its null on C: Spearman and "
                "Kruskal assume independent rows"
            ),
            "exploration FDR is a triage budget, not part of this guarantee",
        )

    def test_policy_messages_are_exact(self):
        confirm.Policy(name=confirm.THRESHOLDOUT).enforce()
        with self.raises(
            errors.ConfigError,
            "the 'thresholdout' failure policy needs a reuse session "
            "(thresholdout.Session) to answer on C",
        ):
            confirm.Policy(name=confirm.THRESHOLDOUT).match(None)
        with self.raises(
            errors.ConfigError,
            "a reuse session needs the 'thresholdout' failure policy",
        ):
            confirm.Policy(name=confirm.UNCONFIRMED).match(object())
        with self.raises(
            errors.ConfigError,
            "failure policy must be one of ('unconfirmed', 'thresholdout')",
        ):
            confirm.Policy(name="retry").enforce()
        confirm.Policy(name=confirm.UNCONFIRMED).enforce()

    def test_unconfirmed_claims_keep_the_exploration_effect_and_say_why(self):
        ledger = self.explored_ledger(control_observed=0)
        result = confirm.Opening.confirm(ledger, None, alpha=Fraction(1, 20))
        assert result.outcome == confirm.FLOOR_NOT_EXCEEDED
        claim = result.claims[0]
        expected = ledger.results[claim.identifier].check.effect
        assert claim.effect == expected and claim.effect != 0.0
        assert claim.assumptions[0].startswith(
            "not confirmed on C: findings do"
        )
        assert claim.checks == (f"{claim.identifier}:X",)
        assert claim.adjusted_p_value is None

    def test_reasons_and_event_names_are_exact(self):
        # Confirmed: reason sentence, custody events, check decisions and seeds.
        ledger = self.explored_ledger()
        features, target = self.signal_data(400, 2)
        source = self.locate(features, target)
        result = confirm.Opening.confirm(ledger, source, alpha=Fraction(1, 20))
        assert result.reason == "1 of 1 survivors confirmed on C by by at 0.05"
        frozen = source.log.entries[1]
        assert (frozen["set"], frozen["event"], frozen["actor"]) == (
            "C",
            "selection_frozen",
            confirm.ACTOR,
        )
        assert frozen["detail"]["rule"] == "by"
        assert frozen["detail"]["survivors"] == 1
        check = result.checks[0]
        assert check.decision is qualification.Decision.WARN
        assert check.tier is qualification.Tier.CONFIRMED
        assert (
            check.seeds
            == randomness.Stream(
                seed=7, component="confirm.spearman", index=0
            ).path()
        )
        # A repeat is denied on set C with a reason.
        with pytest.raises(errors.LeakageError):
            confirm.Opening.confirm(ledger, source, alpha=Fraction(1, 20))
        denied = source.log.entries[-1]
        assert (denied["set"], denied["event"]) == ("C", "denied")
        assert denied["detail"] == {
            "reason": "confirmation was already performed"
        }

    def test_non_rejected_survivors_pass_and_stay_unverified(self):
        ledger = self.explored_ledger()
        features, target = self.signal_data(400, 2)
        features["s"] = numpy.random.default_rng(9).normal(
            size=400
        )  # no effect on C
        result = confirm.Opening.confirm(
            ledger, self.locate(features, target), alpha=Fraction(1, 20)
        )
        check = result.checks[0]
        assert check.decision is qualification.Decision.PASS
        assert check.tier is qualification.Tier.UNVERIFIED
        assert result.reason == "0 of 1 survivors confirmed on C by by at 0.05"

    def test_no_survivors_reason_and_crash_reasons(self):
        features, target = self.signal_data(300, 3)
        quiet = self.fresh(None, Fraction(1, 100))
        explore.Plan.hypothesize(features, explore.NUMERIC).explore(
            quiet,
            features.assign(s=numpy.random.default_rng(0).normal(size=300)),
            target,
        )
        result = confirm.Opening.confirm(
            quiet,
            self.locate(*self.signal_data(300, 4)),
            alpha=Fraction(1, 20),
            controlled=False,
        )
        assert result.reason == (
            "no hypothesis survived exploration; C was not opened"
        )
        ledger = self.explored_ledger()
        result = confirm.Opening.confirm(
            ledger,
            self.locate(*self.signal_data(300, 4)),
            alpha=Fraction(1, 20),
            encode=lambda y: 1 / 0,
        )
        assert result.reason.startswith(
            "the confirmation failed while testing on C (ZeroDivisionError: "
        )

        class Dies:
            log = sealed.Journal()
            committed = True
            ids = (1, 2, 3)

            def mint(self):
                return "t"

            def open(self, token, actor="x", claims=None, ledger=None):
                raise OSError("gone")

        result = confirm.Opening.confirm(
            self.explored_ledger(), Dies(), alpha=Fraction(1, 20)
        )
        assert result.reason.startswith(
            "the confirmation failed while opening C (OSError: gone)"
        )

    def test_a_custody_log_without_entries_gives_no_head(self):
        class Appender:
            def append(self, set_id, event, actor, detail=None):
                return {}

        ledger = self.explored_ledger()
        features, target = self.signal_data(400, 2)
        result = confirm.Opening.confirm(
            ledger,
            self.locate(features, target),
            alpha=Fraction(1, 20),
            log=Appender(),
        )
        assert result.head is None
        assert confirm.Custody(log=object()).tip() is None

    def test_hypotheses_without_a_column_or_with_a_direction_run_on_c(self):
        features, target = self.signal_data(600, 1)
        ledger = self.fresh(None, Fraction(1, 10))
        plain = scmle.assurance.ledger.ledger.Test.create(
            name="first", family="f", statistic="spearman", null="x"
        )
        up = self.spec("s", "up", bivariate.GREATER)
        for s in (plain, up):
            ledger.test(ledger.register(s), features, target)
        ledger.negatives(
            controls.Control.summarize(
                "permuted_target", "strata", 5, (0,) * 20
            ).encode()
        )
        cfeatures, ctarget = self.signal_data(400, 2)
        result = confirm.Opening.confirm(
            ledger, self.locate(cfeatures, ctarget), alpha=Fraction(1, 20)
        )
        expected = bivariate.Spearman().calculate(
            cfeatures["s"].to_numpy(), ctarget.to_numpy()
        )
        expected_up = bivariate.Spearman().calculate(
            cfeatures["s"].to_numpy(), ctarget.to_numpy(), bivariate.GREATER
        )
        assert [c.p_value for c in result.checks] == [expected.p, expected_up.p]
        assert expected_up.p != expected.p

    def test_class_codes_sort_by_text_like_in_exploration(self):
        labels = pandas.Series([2, 10] * 5, dtype=object)
        codes = confirm.Verification.encode(labels)
        assert list(codes[:2]) == [1.0, 0.0]  # "10" sorts before "2"
        assert list(
            explore.Target(values=labels, classification=True).vectorize()[:2]
        ) == [1.0, 0.0]
        assert list(
            explore.Target(values=labels, classification=True).vectorize(
                classes=(2, 10)
            )[:2]
        ) == [
            0.0,
            1.0,
        ]

    # --- exploration plan and governed run ---------------------------------------

    def test_the_plan_keeps_going_after_a_skipped_column_and_names_the_null(
        self,
    ):
        frame = pandas.DataFrame(
            {
                "entity": [1.0, 2.0, 3.0, 4.0],
                "text": ["a", "b", "c", "d"],
                "empty": [numpy.nan] * 4,
                "one": [1.0, numpy.nan, numpy.nan, numpy.nan],
                "x": [0.1, 0.4, 0.2, 0.9],
                "y": [3.0, 1.0, 2.0, 0.0],
            }
        )
        plan = explore.Plan.hypothesize(frame, explore.NUMERIC, ("entity",))
        assert [s.column for s in plan.specs] == ["x", "y"]
        assert dict(plan.skipped) == {
            "entity": "structure column, not a candidate",
            "text": "not numeric: descriptive only",
            "empty": "constant or entirely missing",
            "one": "constant or entirely missing",
        }
        assert (
            plan.specs[0].null
            == "x is not monotonically associated with the target"
        )
        assert plan.specs[0].family == "bivariate" and plan.task == "numeric"
        kruskal_plan = explore.Plan.hypothesize(
            frame, explore.MULTICLASS, ("entity",)
        )
        assert kruskal_plan.specs[0].statistic == "kruskal"
        assert (
            kruskal_plan.specs[0].null
            == "x has the same distribution in every class"
        )

    def test_target_kinds(self):
        assert (
            explore.Target(
                values=pandas.Series([0, 1, 1]), classification=True
            ).classify()
            == explore.BINARY
        )
        assert (
            explore.Target(
                values=pandas.Series([0, 1, 2]), classification=True
            ).classify()
            == explore.MULTICLASS
        )
        assert (
            explore.Target(
                values=pandas.Series([0, 1, 2]), classification=False
            ).classify()
            == explore.NUMERIC
        )

    @staticmethod
    def build(rows=500, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {f"f{i}": rng.normal(size=rows) for i in range(6)}
        )
        return frame, pandas.Series(
            0.8 * (frame["f0"] + frame["f1"]) + rng.normal(size=rows)
        )

    def test_a_governed_run_reports_exact_counts_and_artifacts(self, tmp_path):
        features, target = self.build()
        cfeatures, ctarget = self.build(400, 9)
        run = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=False,
            source=self.locate(cfeatures, ctarget),
            run_dir=tmp_path,
            exclude=("f5",),
            rule=online_fdr.LORD_PLUS_PLUS,
            correction=budget.Correction.BH,
        )
        summary = run.summary()
        assert summary["rule"] == "lord++" and run.confirmation.rule == "bh"
        assert run.ledger.config.rule == "lord++"
        assert [s.column for s in run.plan.specs] == [
            "f0",
            "f1",
            "f2",
            "f3",
            "f4",
        ]
        assert summary["hypotheses"] == 5 and summary["tested"] == 5
        assert summary["rejected_on_x"] == 2 == run.control.observed
        assert summary["skipped_features"] == 1
        assert summary["control_scope"] == "global"
        text = (tmp_path / governed.CONTROL_FILE).read_text(encoding="utf-8")
        assert text == (
            json.dumps(run.control.encode(), indent=2, sort_keys=True) + "\n"
        )

    def test_strata_labels_edge_cases(self):
        frame = pandas.DataFrame({"t": [5.0, 1.0, 3.0, 2.0, 6.0, 4.0]})
        two = governed.Governance.stratify(frame, None, "t", blocks=2)
        assert sorted(set(two)) == [0, 1]
        assert list(numpy.bincount(two)) == [3, 3]
        one = governed.Governance.stratify(frame, None, "t", blocks=1)
        assert set(one) == {0}
        assert governed.Governance.stratify(frame, None, "absent") is None
        messy = pandas.DataFrame({"t": ["2020", "oops", "2022", "2021"]})
        labels = governed.Governance.stratify(messy, None, "t", blocks=2)
        assert len(labels) == 4

    # --- last round ---------------------------------------------------------------

    @staticmethod
    def two_signal_ledger():
        rng = numpy.random.default_rng(5)
        features = pandas.DataFrame(
            {"a": rng.normal(size=600), "b": rng.normal(size=600)}
        )
        target = pandas.Series(
            features["a"] + features["b"] + rng.normal(size=600)
        )
        ledger = TestLedgerMutantsIo.fresh(None, Fraction(1, 10))
        explore.Plan.hypothesize(features, explore.NUMERIC).explore(
            ledger, features, target
        )
        ledger.negatives(
            controls.Control.summarize(
                "permuted_target", "strata", 5, (0,) * 20
            ).encode()
        )
        return ledger

    def test_unconfirmed_outcomes_carry_empty_checks_the_level_and_reasons(
        self,
    ):
        for kwargs, outcome, reason in (
            (
                {"controlled": True},
                confirm.NO_CONFIRMATION_SET,
                "no confirmation set exists for this run",
            ),
        ):
            ledger = self.two_signal_ledger()
            result = confirm.Opening.confirm(
                ledger, None, alpha=Fraction(1, 20), **kwargs
            )
            assert result.outcome == outcome and result.reason == reason
            assert result.checks == () and result.confirm == Fraction(1, 20)
            assert result.head is None
        bare = self.fresh(None, Fraction(1, 10))
        features, target = self.signal_data()
        explore.Plan.hypothesize(features, explore.NUMERIC).explore(
            bare, features, target
        )
        result = confirm.Opening.confirm(bare, None, alpha=Fraction(1, 20))
        assert result.outcome == confirm.NO_CONTROL
        assert (
            result.reason
            == "no negative control was recorded; no claim is promoted"
        )
        assert result.checks == () and result.confirm == Fraction(1, 20)
        failed = self.explored_ledger(control_observed=0)
        result = confirm.Opening.confirm(failed, None, alpha=Fraction(1, 20))
        assert result.checks == () and result.confirm == Fraction(1, 20)
        assert result.head is None

    def test_a_crash_records_the_custody_head_and_the_level(self):
        ledger = self.two_signal_ledger()
        features, target = self.signal_data(300, 4)
        source = self.locate(features, target)
        result = confirm.Opening.confirm(
            ledger, source, alpha=Fraction(1, 20), encode=lambda y: 1 / 0
        )
        assert result.head == source.log.entries[-1]["hash"]
        assert result.checks == () and result.confirm == Fraction(1, 20)

        class Dies:
            log = sealed.Journal()
            committed = True
            ids = (1, 2, 3)

            def mint(self):
                return "t"

            def open(self, token, actor="x", claims=None, ledger=None):
                raise OSError("gone")

        dying = Dies()
        result = confirm.Opening.confirm(
            self.two_signal_ledger(), dying, alpha=Fraction(1, 20)
        )
        assert result.head == dying.log.entries[-1]["hash"]
        assert result.checks == () and result.confirm == Fraction(1, 20)

    def test_every_check_on_c_has_its_own_seed_index(self):
        ledger = self.two_signal_ledger()
        rng = numpy.random.default_rng(8)
        cfeatures = pandas.DataFrame(
            {"a": rng.normal(size=400), "b": rng.normal(size=400)}
        )
        ctarget = pandas.Series(
            cfeatures["a"] + cfeatures["b"] + rng.normal(size=400)
        )
        result = confirm.Opening.confirm(
            ledger, self.locate(cfeatures, ctarget), alpha=Fraction(1, 20)
        )
        assert [c.seeds for c in result.checks] == [
            randomness.Stream(
                seed=7, component="confirm.spearman", index=0
            ).path(),
            randomness.Stream(
                seed=7, component="confirm.spearman", index=1
            ).path(),
        ]

    def test_a_known_id_with_another_specification_is_not_registered(self):
        ledger = self.fresh()
        ledger.register(self.spec("s"))
        impostor = scmle.assurance.ledger.ledger.Hypothesis(
            identifier="h000001", spec=self.spec("n", "other")
        )
        with self.raises(
            scmle.assurance.ledger.ledger.LedgerError,
            "hypothesis h000001 is not registered: registration must precede "
            "evaluation",
        ):
            ledger.test(impostor, *self.signal_data())

    def test_notes_reach_the_stored_reason_and_survive_a_reload(self, tmp_path):
        path = tmp_path / scmle.assurance.ledger.ledger.FILE_NAME
        ledger = self.fresh(path)
        features, target = self.signal_data()
        features["flat"] = 1.0
        result = ledger.test(
            ledger.register(self.spec("flat")), features, target
        )
        assert result.reason == "a variable is constant"
        assert result.check.p_value == 1.0
        again = scmle.assurance.ledger.ledger.Ledger.load(path)
        assert (
            next(iter(again.results.values())).reason
            == "a variable is constant"
        )

    def test_an_in_memory_governed_ledger_records_the_charter(self):
        features, target = self.build()
        charter = CharterContracts.make_charter()
        run = governed.Governance.govern(
            charter=charter,
            features=features,
            target=target,
            classification=False,
            source=None,
            run_dir=None,
        )
        assert run.ledger.header["charter_hash"] == charter.digest
        assert run.ledger.header["alpha_confirm"] == str(
            charter.budget.confirmation.alpha
        )
        assert run.ledger.header["seed"] == charter.seed

    def test_a_governed_multiclass_run_uses_kruskal_for_every_hypothesis(self):
        rng = numpy.random.default_rng(4)
        features = pandas.DataFrame(
            {"a": rng.normal(size=600), "b": rng.normal(size=600)}
        )
        target = pandas.Series(
            pandas.cut(
                features["a"], [-9, -0.5, 0.5, 9], labels=["lo", "mid", "hi"]
            )
        ).astype(str)
        run = governed.Governance.govern(
            charter=CharterContracts.make_charter(),
            features=features,
            target=target,
            classification=True,
            source=None,
            run_dir=None,
        )
        assert {s.statistic for s in run.plan.specs} == {"kruskal"}
        assert run.plan.task == explore.MULTICLASS

    def test_missing_values_in_y_are_dropped_too(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y = [2.0, None, 5.0, 3.0, 8.0, 9.0]
        assert bivariate.Spearman().calculate(x, y).n == 5
