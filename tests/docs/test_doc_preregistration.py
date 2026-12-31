"""Guarantees of the pre-registrations that no other test enforced."""

import json
import pathlib
import re

import numpy
import pandas
import pytest

from benchmarks import acceptance
from benchmarks.evidence import leakage
from benchmarks.evidence import nulls
import scmle.api.project
from scmle.assurance.admissibility.screen import vetting
from scmle.contracts import errors

ROOT = pathlib.Path(__file__).resolve().parents[2]
SYLVINE = "clean/openml_41146"


class TestDocPreregistration:
    """The doc preregistration tests."""

    @pytest.fixture(scope="module")
    def stored(self):
        """The stored C2 measurement.

        Returns:
            The parsed `benchmarks/evidence/leakage.json`.
        """
        path = ROOT / "benchmarks" / "evidence" / "leakage.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_a_closing_date_is_screened_with_the_declared_prediction_time(self):
        """Enforces docs/preregistration/c2.md:106-109."""
        planted = [
            case
            for case in leakage.catalog().values()
            if case.kind == "future_timestamp"
        ]
        assert planted
        assert {case.cutoff for case in planted} == {leakage.START.isoformat()}

    def test_availability_is_declared_only_from_the_sources_documentation(self):
        """Enforces docs/preregistration/c2.md:110-114."""
        declared = {
            name: case.known
            for name, case in leakage.catalog().items()
            if case.known
        }
        assert declared == {
            "leak/bank_duration": ("V12",),
            "leak/taxi_total": ("total_amount",),
            "leak/tecator_moisture": ("moisture",),
            "leak/tecator_protein": ("protein",),
        }
        for name in ("titanic_boat", "titanic_body"):
            assert leakage.catalog()[f"leak/{name}"].known == ()

    def test_a_column_declared_outcome_blocks_whatever_its_statistics(self):
        """Enforces docs/preregistration/c2.md:119-121."""
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {"age": rng.normal(size=300), "y": rng.integers(0, 2, 300)}
        )
        # Pure noise: no statistic ties it to the label.
        frame["duration"] = rng.exponential(size=300)
        names = ["age", "duration"]
        declared = vetting.Vetting.certified("y", "classification", 0).vet(
            frame, names, known={"duration": "outcome"}
        )
        assert [f.feature for f in declared.blocking] == ["duration"]
        plain = vetting.Vetting.certified("y", "classification", 0).vet(
            frame, names
        )
        assert plain.blocking == ()

    def test_sylvine_still_blocks_and_nothing_declares_it_a_leak(self, stored):
        """Enforces docs/preregistration/c2.md:128-130."""
        (record,) = [c for c in stored["cases"] if c["name"] == SYLVINE]
        assert (record["corpus"], record["outcome"]) == ("clean", "blocked")
        assert record["blocking"] == ["V7"]
        case = leakage.catalog()[SYLVINE]
        assert case.table.drop == () and case.known == ()
        assert 41146 not in leakage.DOCUMENTED

    def test_a_split_gate_refusal_is_a_false_block_counted_apart(self, stored):
        """Enforces docs/preregistration/c2.md:131-133."""
        refused = {"corpus": "clean", "outcome": "refused"}
        assert leakage.blocked(refused)
        outcomes = stored["false_blocks"]["outcomes"]
        assert stored["false_blocks"]["hits"] == (
            outcomes.get("blocked", 0) + outcomes.get("refused", 0)
        )

    def test_holm_counts_the_c14_rows_as_not_rejected(self):
        """Enforces docs/preregistration/c2.md:147-149."""
        alpha = acceptance.load()["alpha"].value
        assert leakage.FAMILY == 4
        # The two C2 rows take the two smallest Holm levels; a C14 row entered
        # as rejected first could only have raised them.
        steps = leakage.holm([0.0, 0.0], alpha)
        assert [step[0] for step in steps] == [alpha / 4, alpha / 3]

    def test_the_last_recorded_result_is_the_store_and_fails_the_false_blocks(
        self,
        stored,
    ):
        """Enforces docs/preregistration/c2.md:156-164."""
        text = (ROOT / "docs" / "preregistration" / "c2.md").read_text(
            encoding="utf-8"
        )
        entries = re.findall(
            r"^- Recorded results, (\d{4}-\d{2}-\d{2}):(.*?)(?=^- |\Z)",
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
        assert entries
        latest = " ".join(max(entries)[1].split())
        recall, blocks = stored["recall"], stored["false_blocks"]
        assert f"recall {recall['hits']}/{recall['trials']}" in latest
        assert f"lower bound {recall['bound']:.3f} against" in latest
        assert f"false blocks {blocks['hits']}/{blocks['trials']}" in latest
        assert (
            f"{blocks['outcomes'].get('blocked', 0)} blocked by the screen"
            in (latest)
        )
        assert blocks["outcomes"].get("refused", 0) == 0
        assert "none refused by the split gate" in latest
        assert f"upper bound {blocks['bound']:.4f} against" in latest
        assert (recall["threshold"], blocks["threshold"]) == (0.9, 0.05)
        assert recall["passed"] and not blocks["passed"]
        assert "on the false-block row only" in latest

    def test_a_crash_is_a_claim_a_refusal_is_not_and_a_bad_direction_refused(
        self,
        monkeypatch,
    ):
        """Enforces docs/preregistration/c3.md:29-30."""
        task = nulls.Simulated("s", "simulated", "gaussian", "binary", 1, 300)
        found = {}
        for name, failure in (
            ("crash", errors.InputError("boom")),
            ("refusal", errors.BlockedError("no")),
        ):

            def fail(self, failure=failure):
                raise failure

            monkeypatch.setattr(scmle.api.project.Project, "run", fail)
            found[name] = nulls.run(task)
        assert found["crash"]["status"] == "failed"
        assert found["refusal"]["status"] == "refused"
        counted = nulls.tally("s", list(found.values()))
        assert counted["hits"] == 1
        assert counted["failed"] == 1
        assert counted["refused"] == 1
        with pytest.raises(errors.InputError, match="unknown direction"):
            nulls.judge({"direction": "upward"}, {"ci_95": [0.6, 0.7]}, 0.5)
