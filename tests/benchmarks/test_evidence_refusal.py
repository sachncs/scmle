"""Claim C14 evidence: refusal rate and precision of end-to-end runs."""

import csv
import json
import pathlib

import pytest

from benchmarks import acceptance
from benchmarks.evidence import custody
from benchmarks.evidence import leakage
from benchmarks.evidence import refusal
from benchmarks.evidence.refusal import cache
from benchmarks.evidence.refusal import openml
from benchmarks.evidence.refusal import roster
from benchmarks.evidence.refusal import simulation
from benchmarks.evidence.refusal import trial
from scmle.contracts import errors

SOTA = pathlib.Path(trial.ROOT) / "benchmarks" / "sota"
SPLIT = SOTA / "split.json"
TABLE = SOTA / "tasks_tabarena_v0pt1.csv"


class TestEvidenceRefusal:
    """The evidence refusal tests."""

    @staticmethod
    def group(
        trials: int, refusals: int, gates: dict | None = None, failures: int = 0
    ) -> dict:
        return {
            "trials": trials,
            "models": trials - refusals - failures,
            "refusals": refusals,
            "failures": failures,
            "unfinished": 0,
            "gates": gates or {},
            "deciding": {"trials": trials, "hits": refusals + failures},
        }

    @staticmethod
    def document(
        real: dict,
        simulated: dict | None = None,
        refused: int = 0,
        justified: int = 0,
    ) -> dict:
        return {
            "settings": {"budget": trial.BUDGET},
            "counts": {
                "real": real,
                "simulated": simulated or TestEvidenceRefusal.group(0, 0),
                "planted": TestEvidenceRefusal.group(refused, refused),
                "precision": {"refusals": refused, "justified": justified},
            },
        }

    def test_too_few_real_trials_is_not_measured_and_says_how_many_more(self):
        value, verdict = refusal.summary(self.document(self.group(20, 0)))

        assert verdict == "not measured"
        assert "39 more real validation trials that return a model" in value

    def test_simulated_trials_alone_never_pass_the_real_criterion(self):
        value, verdict = refusal.summary(
            self.document(
                self.group(0, 0), self.group(200, 0), refused=40, justified=40
            )
        )

        assert verdict == "not measured"
        assert "not the real criterion" in value

    def test_enough_clean_real_trials_and_justified_refusals_pass(self):
        verdict = refusal.summary(
            self.document(self.group(59, 0), refused=29, justified=29)
        )[1]

        assert verdict == "pass"

    def test_too_many_real_refusals_fail_once_the_minimum_is_reached(self):
        # Enforces docs/preregistration/c14.md:43.
        value, verdict = refusal.summary(
            self.document(
                self.group(60, 6, {"task.auto": 6}), refused=29, justified=29
            )
        )

        assert verdict == "fail"
        assert "task.auto" in value

    def test_unjustified_refusals_fail_the_precision(self):
        # Enforces docs/preregistration/c14.md:43.
        verdict = refusal.summary(
            self.document(self.group(59, 0), refused=30, justified=20)
        )[1]

        assert verdict == "fail"

    def test_a_crash_counts_against_the_rate_not_as_a_refusal_free_trial(self):
        # Enforces docs/preregistration/c14.md:36.
        # Enforces docs/preregistration/c14.md:66.
        value, verdict = refusal.summary(
            self.document(
                self.group(60, 0, failures=6), refused=29, justified=29
            )
        )

        assert verdict == "fail"
        assert "6 failed" in value

    def test_only_validation_items_decide_the_rate(self):
        tasks = roster.catalog()
        splits = refusal.splits()
        held = next(
            n
            for n, t in tasks.items()
            if t.group == "real" and splits.get(n) == "validation"
        )
        sealed = next(
            n
            for n, t in tasks.items()
            if t.group == "real" and splits.get(n) == "acceptance"
        )
        records = [
            {"name": held, "outcome": "failed"},
            {"name": sealed, "outcome": "model"},
            {"name": sealed, "outcome": "refused", "gate": "task.auto"},
        ]

        deciding = refusal.tally(records, tasks)["real"]["deciding"]

        assert deciding == {"trials": 1, "hits": 1}

    def test_an_unfinished_validation_run_counts_against_the_rate(self):
        # Enforces docs/preregistration/c14.md:36.
        # Enforces docs/preregistration/c14.md:66.
        tasks = roster.catalog()
        splits = refusal.splits()
        held = next(
            n
            for n, t in tasks.items()
            if t.group == "real" and splits.get(n) == "validation"
        )

        counts = refusal.tally([{"name": held, "outcome": "unfinished"}], tasks)

        assert counts["real"]["deciding"] == {"trials": 1, "hits": 1}

    def test_the_stored_rate_is_not_measured_below_the_validation_minimum(self):
        value, verdict = refusal.summary()

        assert verdict != "pass"
        assert "validation" in value

    def test_a_document_without_counts_is_refused(self):
        with pytest.raises(errors.InputError):
            refusal.summary({"settings": {}})

    def test_the_rubric_counts_only_planted_refusals_by_a_named_gate(self):
        tasks = roster.catalog()
        planted = next(t for t in tasks.values() if t.group == "planted")
        real = next(t for t in tasks.values() if t.group == "real")
        records = [
            {
                "name": planted.name,
                "outcome": "refused",
                "gate": planted.expected[0],
            },
            {"name": real.name, "outcome": "refused", "gate": "task.auto"},
            {"name": real.name, "outcome": "unfinished"},
        ]

        counts = refusal.tally(records, tasks)

        assert counts["precision"]["refusals"] == 2
        assert counts["precision"]["justified"] == 1
        assert counts["real"]["trials"] == 1
        assert counts["real"]["unfinished"] == 1
        assert counts["real"]["gates"] == {"task.auto": 1}

    def test_a_refusal_is_traced_to_its_registered_gate(self):
        test = self.test_a_refusal_is_traced_to_its_registered_gate
        sites = {f"{__name__}:{test.__qualname__}": "x"}
        with pytest.raises(errors.BlockedError) as caught:
            raise errors.BlockedError("planted")

        assert trial.locate(caught.value, sites)[0] == "x"
        assert trial.locate(caught.value, {})[0] == "unregistered"

    def test_every_simulated_kind_builds_a_table_with_its_target(self):
        for kind in (
            "binary",
            "multiclass",
            "regression",
            "survival",
            "ordinal",
            "ranking",
            "multilabel",
            "multioutput",
            "forecast",
            "uplift",
        ):
            frame, target, options = simulation.simulate(kind, 60, 0, "mixed")
            names = [target] if isinstance(target, str) else target
            assert set(names) <= set(frame.columns)
            assert "task" in options

    def test_planted_tasks_name_registered_gates(self):
        sites = set(trial.registry().values())
        for task in roster.catalog().values():
            assert set(task.expected) <= sites
            assert bool(task.expected) == (task.group == "planted")

    def test_the_catalog_has_enough_sourced_real_tasks_for_the_rate(self):
        variables = acceptance.load()
        rule = variables["refusal_rate_max"].rule
        real = [t for t in roster.catalog().values() if t.group == "real"]
        # validation and acceptance each need the rule's minimum on their own.
        assert len(real) >= 2 * rule.minimum(variables["alpha"].value)
        assert set(openml.SOURCES) == (
            set(openml.EXTRA) | set(openml.SUITE) | set(openml.FURTHER)
        )
        assert all(source[2] for source in openml.SOURCES.values())

    @staticmethod
    def simple(name: str) -> str:
        return "".join(c for c in name.lower() if c.isalnum())

    def test_no_real_task_reads_a_table_of_the_sealed_hold_out(self):
        split = json.loads(SPLIT.read_text(encoding="utf-8"))
        with TABLE.open(encoding="utf-8") as handle:
            rows = {int(r["task_id"]): r for r in csv.DictReader(handle)}
        sealed = {
            self.simple(rows[t]["dataset_name"]) for t in split["holdout"]
        }
        real = [t for t in roster.catalog().values() if t.group == "real"]
        used = {custody.identify(t) for t in real}
        assert not used & {f"openml:{i}" for i in openml.SEALED}
        names = {self.simple(t.name) for t in real}
        names |= {self.simple(s[0]) for s in openml.SOURCES.values()}
        assert not names & sealed
        # Each listed copy names the hold-out table it repeats.
        for reason in openml.SEALED.values():
            assert self.simple(reason.split(" (")[0]) in sealed, reason

    def test_the_real_tasks_fill_both_deciding_splits(self):
        sets = custody.catalog()
        each = next(s for s in sets if s.name == "refusal")
        found = custody.shares(each, custody.assign(sets)["refusal"])["real"]
        assert found["counts"][custody.VALIDATION] >= found["need"]
        assert found["counts"][custody.ACCEPTANCE] >= found["need"]

    def test_the_further_tables_follow_the_stated_rule(self):
        # Each added table is new, no listed copy, within the cell bound, and
        # has a licence; none is read by the leakage set.
        earlier = set(openml.EXTRA) | set(openml.SUITE)
        for source in openml.FURTHER:
            assert source not in earlier
            assert source not in openml.COPIES
            assert source not in openml.SEALED
            assert openml.SOURCES[source][2]
            assert source in openml.PINS
        assert not set(openml.FURTHER) & {t.source for t in leakage.clean()}

    def test_every_openml_table_is_pinned_and_none_is_a_listed_copy(self):
        keys = [
            custody.identify(t)
            for t in roster.catalog().values()
            if t.group == "real"
        ]
        used = {int(k.split(":")[1]) for k in keys if k.startswith("openml:")}
        screened = {
            case.table.source
            for case in leakage.catalog().values()
            if isinstance(case.table.source, int)
        }
        assert used | screened == set(openml.PINS)
        assert all(len(digest) == 64 for digest in openml.PINS.values())
        assert not used & set(openml.COPIES)
        assert all(reason for reason in openml.COPIES.values())

    def test_no_copy_of_the_sealed_hold_out_is_pinned_or_read(self):
        # The leakage set and the catalog both drop `SEALED`, so a pin of one
        # would be stale; without one `fetch` refuses it, cached or not.
        assert not set(openml.SEALED) & set(openml.PINS)
        for identifier in openml.SEALED:
            with pytest.raises(errors.InputError, match=r"pin|not cached"):
                cache.fetch(identifier)

    def test_a_table_whose_file_differs_from_its_pin_is_refused(
        self, monkeypatch
    ):
        identifier = next(i for i in openml.EXTRA if cache.cached(i))
        monkeypatch.setitem(openml.PINS, identifier, "0" * 64)
        with pytest.raises(errors.InputError, match="pin"):
            cache.fetch(identifier)

    def test_the_stored_measurements_are_for_the_current_code(self):
        assert refusal.problems() == []

    def test_the_simulated_worlds_fill_both_deciding_splits(self):
        need = custody.minimum("refusal_rate_max")
        assert roster.worlds() == 2 * need == 118
        simulated = [
            t for t in roster.catalog().values() if t.group == "simulated"
        ]
        assert len(simulated) == roster.worlds()
        assert len({t.name for t in simulated}) == len(simulated)

    def test_the_world_rule_keeps_the_first_cycle_and_cycles_the_layouts(self):
        simulated = [
            t for t in roster.catalog().values() if t.group == "simulated"
        ]
        width = len(roster.LAYOUTS)
        assert [t.name for t in simulated[:width]] == [
            f"sim_{kind}_{rows}_{shape}" for kind, rows, shape in roster.LAYOUTS
        ]
        for index, task in enumerate(simulated):
            kind, rows, shape = roster.LAYOUTS[index % width]
            assert task.kind == kind
            assert task.build.args == (kind, rows, index, shape)
