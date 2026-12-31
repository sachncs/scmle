"""Single-word keys on the write-only assurance records (phase 5, F1).

Each record writes its new keys, and its `migrations` move the layout the
previous writer produced (spelled out here by hand) to the current one and
back. Records that carry a version say so; the framing draft's digest is
computed on its version-1 layout, so a registered draft keeps its hash.
"""

from fractions import Fraction

from scmle.assurance import coverage_slices
from scmle.assurance.admissibility import reconciliation
from scmle.assurance.admissibility import rules
import scmle.assurance.admissibility.screen.report
from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import labels
from scmle.assurance.detectors import missingness
from scmle.assurance.framing import baseline
from scmle.assurance.framing import feasibility
from scmle.assurance.framing import questions
from scmle.assurance.framing import refusal
from scmle.assurance.ingest import budget
from scmle.assurance.ingest import grain
from scmle.assurance.ingest import joins
from scmle.assurance.ingest import reconcile
from scmle.assurance.ingest.entities import resolution
from scmle.assurance.ledger import confirm
from scmle.assurance.robustness import columns
from scmle.assurance.robustness import coverage
from scmle.assurance.robustness import forward
from scmle.assurance.robustness import shift
from scmle.assurance.robustness.stability import estimation
from scmle.assurance.robustness.stability import permutation
from scmle.contracts import records
from tests.unit.test_framing_baseline_mutants import FramingBaselineMutants


class TestAssuranceRecords:
    """The assurance records tests."""

    @staticmethod
    def bare(layout):
        """The layout without its version key."""
        return {k: v for k, v in layout.items() if k != records.KEY}

    def test_a_flag_gate_writes_rows(self):
        gate = coverage_slices.Gate(
            status="gating", reason="certified", rows=100
        )
        new = {"status": "gating", "reason": "certified", "rows": 100}
        assert gate.encode() == new

    def test_duplicates_group_the_exact_counts(self):
        found = duplicates.Duplicates(
            rows=10,
            exact_extra=1,
            exact_rate=0.1,
            exact_interval=(0.0, 0.4),
            near=2,
            cut=0.01,
            conflicts=3,
            groups=1,
        )
        grouped = {
            "rows": 10,
            "cut": 0.01,
            "groups": 1,
            "near": 2,
            "conflicts": 3,
            "exact": {"extra": 1, "rate": 0.1, "interval": (0.0, 0.4)},
        }
        text = {"near": 0, "threshold": duplicates.DEFAULT_SIMILARITY}
        new = {**grouped, "text": text}
        assert found.encode() == new
        # Version 3 gathers the MinHash text fields under `text`.
        {**grouped, "similar": 0, "similarity": text["threshold"]}

    def test_label_noise_and_missingness_write_single_words(self):
        rate = labels.Rate(
            estimate=0.1,
            interval=(0.0, 0.2),
            method="detector_only",
            confidence=0.95,
            tier="u",
            caveat="c",
            audited=0,
        )
        noise = labels.Noise(
            candidates=(1,),
            margin=(1, 2),
            suspects=(1,),
            agreement=0.5,
            checked=5,
            received=6,
            bound=0.3,
            rate=rate,
            thresholds=(0.5,),
        )
        written = noise.encode()
        assert {"candidates", "checked", "received", "bound"} <= set(written)
        assert written["candidates"] == (1,) and written["bound"] == 0.3
        gaps = missingness.Missingness(
            checked=5,
            received=6,
            little=None,
            indicators=(),
            rejected=True,
            alpha=0.05,
            skipped=(),
        )
        assert gaps.encode() == {
            "checked": 5,
            "received": 6,
            "little": None,
            "indicators": (),
            "rejected": True,
            "alpha": 0.05,
            "skipped": (),
            "tier": "unverified",
        }

    def test_reconciliation_results_write_residual_at_format_three(self):
        item = reconciliation.Item(
            name="rows", extract=900.0, source=1000.0, origin="ledger"
        )
        verdict = item.settle(0.2)
        written = verdict.encode()
        assert written["residual"] == verdict.residual
        assert "residual_gap" not in written
        report = reconcile.Report(
            result=reconciliation.Reconciliation.reconcile([item], 0.2),
            unreconciled=("x",),
        )
        document = report.encode()
        assert document["unreconciled"] == ["x"]
        assert document["format_version"] == reconciliation.FORMAT_VERSION
        assert "not_reconciled" not in document

    def test_the_admissibility_table_nests_the_dag_digest(self):
        table_ = rules.Admissibility(
            kind="causal",
            mode=rules.Mode.STRICT,
            decisions=(),
            dag_hash="d",
            adjustment=("z",),
        )
        current = {
            "format_version": 3,
            "kind": "causal",
            "mode": "strict",
            "adjustment": ["z"],
            "decisions": [],
            "digests": {"dag": "d"},
        }
        assert table_.encode() == current

    def test_an_abstaining_screen_keeps_its_rationale(self):
        screen = scmle.assurance.admissibility.screen.report.Screen(
            findings=(),
            rows=3,
            family=0,
            permutations=0,
            alpha=0.05,
            gates={},
            ceilings={},
            notes=(),
            unchecked=("a",),
            rationale="too few rows",
        )
        assert screen.rationale == "too few rows"
        assert "(too few rows)" in screen.warning
        assert "rationale" not in screen.encode()

    def test_the_baseline_report_nests_its_registration_digest(self):
        y, a, b, cluster = FramingBaselineMutants.world(30)
        evaluator = FramingBaselineMutants.guard()
        outcome = FramingBaselineMutants.run(evaluator, y, a, b, cluster)
        document = outcome.encode()
        digest = evaluator.registration.digest
        assert document["digests"] == {"registration": digest}
        assert set(document["selective_labels"]["missing"]) == {
            "control",
            "treated",
        }

    def test_a_refused_baseline_report_is_written_at_version_two(self):
        found = baseline.Selectivity.screen(
            [True] * 20 + [False] * 20, [0, 1] * 20
        )
        registration = FramingBaselineMutants.guard().registration
        document = registration.refused(found.encode())
        assert document[records.KEY] == 2
        assert document["digests"] == {"registration": registration.digest}
        assert "registration_hash" not in document

    def test_the_framing_records_write_single_words(self):
        verdict = feasibility.Verdict(
            verdict="feasible",
            scope="confirmatory",
            deviation=1.0,
            interval=(0.5, 2.0),
            rho=0.1,
            deff=1.5,
            required=10,
            effective=20.0,
            reason="r",
        )
        assert verdict.encode()["interval"] == [0.5, 2.0]
        question = questions.Question(
            slot="s",
            form="f",
            low=0.0,
            high=1.0,
            tipping=0.5,
            verdicts=("a", "b"),
        )
        assert question.encode()["tipping"] == 0.5
        calibration = refusal.Calibration(
            tau=0.2, epsilon=0.05, calibration=40, curve=()
        )
        assert calibration.encode()["calibration"] == 40

    def test_the_ingest_budget_uses_the_charter_spelling(self):
        limits = budget.Budget(queries=1, scanned=2, seconds=3.0, features=4)
        new = {"queries": 1, "scanned": 2, "seconds": 3.0, "features": 4}
        assert limits.encode() == new

    def test_entity_resolution_nests_its_thresholds(self):
        result = resolution.Resolution.isolate(3, 2, 1.0, 4)
        written = result.encode()
        assert written["thresholds"] == {
            "group": result.group,
            "linkage": result.t_match,
        }
        assert (written["reduction"], written["skipped"]) == (1.0, 4)

    def test_a_grain_scan_writes_tolerances_and_its_keys_at_version_two(self):
        key = grain.Candidate(
            columns=("a",), g3=0.0, nulls=0.1, distinct=5, rows=10, small=True
        )
        scan = grain.Scan(
            table="t",
            rows=10,
            keys=[key],
            measured={},
            done=2,
            partial=False,
            tolerance=0.0,
            null=0.05,
        )
        written = scan.encode()
        assert written["keys"] == [
            {
                "columns": ["a"],
                "g3": 0.0,
                "nulls": 0.1,
                "distinct": 5,
                "rows": 10,
                "small": True,
            }
        ]
        assert written["levels"] == 2
        assert written["tolerances"] == {"key": 0.0, "null": 0.05}
        unit = grain.Verdict(
            verdict="unknown", unit="u", columns=("a",), reason="why"
        )
        assert unit.encode()["columns"] == ["a"]
        assert "unit_columns" not in unit.encode()

    def test_a_link_nests_its_columns(self):
        link = joins.Link(
            child="c",
            child_columns=("a",),
            parent="p",
            parent_columns=("b",),
            containment=1.0,
            distinct=3,
            cardinality="many_to_one",
            declared=False,
            named=True,
            score=0.5,
            decision="accepted",
            why="w",
        )
        new = {
            "child": "c",
            "parent": "p",
            "containment": 1.0,
            "distinct": 3,
            "cardinality": "many_to_one",
            "declared": False,
            "named": True,
            "score": 0.5,
            "decision": "accepted",
            "why": "w",
            "joinable": True,
            "columns": {"child": ["a"], "parent": ["b"]},
        }
        assert link.encode() == new

    @staticmethod
    def confirmation(**changes):
        """A confirmation record with every optional part filled."""
        fields = {
            "outcome": confirm.NO_SURVIVORS,
            "reason": "r",
            "claims": (),
            "checks": (),
            "rule": "bh",
            "confirm": Fraction(1, 20),
            "survivors_sha256": "s",
            "ledger_head": "l",
            "head": "c",
            "control": None,
            "second": {"family": []},
        }
        return confirm.Confirmation(**{**fields, **changes})

    def test_the_claims_file_groups_digests_and_heads_at_version_two(self):
        written = self.confirmation().encode()
        assert written[records.KEY] == 2
        assert written["alpha"] == "1/20"
        assert written["digests"] == {"survivors": "s"}
        assert written["heads"] == {"ledger": "l", "custody": "c"}
        assert written["second"] == {"family": []}
        # A version-1 file carries no version key and still loads.
        plain = self.confirmation(second=None, head=None).encode()
        assert "second" not in plain and plain["heads"]["custody"] is None

    def test_the_robustness_records_write_single_words(self):
        cell = coverage.Cell(
            column="c",
            level="l",
            count=1,
            rows=10,
            share=0.1,
            interval=(0.0, 0.4),
            deployment=0.2,
            status=shift.Status.PASS,
        )
        assert cell.encode()["deployment"] == 0.2
        assert "deployment_share" not in cell.encode()
        finding = forward.Finding.undefined("f", 0.3)
        assert finding.encode()["effects"] == {"observed": 0.3, "forward": None}
        drift = columns.Drift(
            column="c",
            kind="numeric",
            statistic=0.1,
            p_value=0.5,
            adjusted_p_value=0.5,
            effect=0.1,
            rejected=False,
            sparse=True,
        )
        assert drift.encode()["sparse"] is True
        assert estimation.Thresholds().encode() == {
            "agreement": 0.8,
            "band": 0.5,
            "exclusion": 0.8,
        }
        curve = permutation.Curve(
            permutations=10,
            median=0.3,
            significant=0.5,
            p_median=0.1,
            p_share=0.2,
        )
        new = {
            "permutations": 10,
            "median": 0.3,
            "significant": 0.5,
            "pvalues": {"median": 0.1, "share": 0.2},
        }
        assert curve.encode() == new
