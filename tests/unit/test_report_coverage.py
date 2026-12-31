"""The holistic part of the run report, read from a stored assessment.

The layouts are built with the holistic records' own `encode`, so the
report is tested against the schema `Assessment.encode` writes.
"""

from scmle.artifacts import coverage
from scmle.contracts import tasks
from scmle.evaluation.holistic import matrix
from scmle.evaluation.holistic import multiplicity
from scmle.evaluation.holistic import verdict


class Layouts:
    """Builds stored verdicts, cells and a whole assessment layout."""

    @staticmethod
    def verdict(status, axis, codes, **fields):
        return verdict.Verdict(
            status=status,
            ids=codes,
            axis=axis,
            cost=verdict.Cost.CHEAP,
            **fields,
        )

    @classmethod
    def assessment(cls, found, *, families=()):
        cells = (
            *(
                matrix.Cell(
                    code=item.ids[0],
                    axis=item.axis,
                    name=name,
                    status=item.status,
                    reason=item.reason,
                    found=item,
                )
                for name, item in found.items()
            ),
            matrix.Cell(
                code="C1",
                axis=verdict.Axis.FAIRNESS,
                name="",
                status=verdict.Status.OPTOUT,
                reason="declared: not a <people> model",
                optout="not a <people> model",
            ),
        )
        table = matrix.Matrix(
            task=tasks.Task.BINARY,
            cells=tuple(sorted(cells, key=lambda c: c.order)),
        )
        review = multiplicity.Review(
            alpha=0.05,
            tests=len(found),
            expected=0.05 * len(found),
            families=families,
        )
        return {
            "verdicts": {name: item.encode() for name, item in found.items()},
            "table": table.encode(),
            "review": review.encode(),
        }


class ReportCoverage:
    """Fixtures and helpers the report coverage tests share."""

    @staticmethod
    def full():
        make = Layouts.verdict
        found = {
            "heldout": make(
                verdict.Status.PASS,
                verdict.Axis.CORRECTNESS,
                ("A1",),
                statistic=0.81,
                low=0.78,
                high=0.84,
                threshold=verdict.Floor(name="floor", value=0.7),
                detail={"metric": "roc_auc", "pvalue": 0.001},
            ),
            "baseline_classification": make(
                verdict.Status.PASS,
                verdict.Axis.CORRECTNESS,
                ("A2",),
                statistic=0.2,
                low=0.15,
                high=0.25,
                detail={"simple": {"delta": 0.05, "low": 0.01, "high": 0.09}},
            ),
            "invariance": make(
                verdict.Status.FAIL,
                verdict.Axis.BEHAVIOUR,
                ("B1",),
                statistic=0.3,
                low=0.2,
                high=0.4,
            ),
            "calibration_sweep": make(
                verdict.Status.PASS,
                verdict.Axis.CALIBRATION,
                ("J1",),
                statistic=0.01,
                low=0.005,
                high=0.02,
                detail={"pvalue": 0.4},
            ),
            "coverage_groups": make(
                verdict.Status.FAIL,
                verdict.Axis.CALIBRATION,
                ("J10",),
                statistic=0.8,
                low=0.7,
                high=0.88,
                detail={"worst": "sex", "groups": 4, "flagged": ["sex"]},
            ),
            "corruption_severity": make(
                verdict.Status.PASS,
                verdict.Axis.SHIFT,
                ("I6",),
                statistic=0.04,
                low=0.04,
                high=0.04,
                detail={"worst": "gaussian"},
            ),
            "drift_features": make(
                verdict.Status.FAIL, verdict.Axis.SHIFT, ("I1",)
            ),
            "slices_classification": make(
                verdict.Status.FAIL,
                verdict.Axis.SLICES,
                ("L1", "L2"),
                detail={
                    "worst": [
                        {
                            "slice": "age=old",
                            "rows": 40,
                            "excess": 2.0,
                            "low": 1.5,
                            "high": 2.5,
                            "adjusted": 0.01,
                        }
                    ]
                },
            ),
            "fairness_parity": make(
                verdict.Status.FAIL,
                verdict.Axis.FAIRNESS,
                ("C1",),
                statistic=0.2,
                low=0.12,
                high=0.28,
                threshold=verdict.Ceiling(name="parity", value=0.1),
            ),
            "fairness_impact": make(
                verdict.Status.UNASSESSABLE,
                verdict.Axis.FAIRNESS,
                ("C2",),
                reason="group <b> too small",
            ),
            "membership": make(
                verdict.Status.PASS,
                verdict.Axis.PRIVACY,
                ("G1",),
                statistic=0.52,
                low=0.5,
                high=0.54,
                threshold=verdict.Ceiling(name="leak", value=0.6),
                detail={
                    "tpr": {
                        "fpr": 0.01,
                        "estimate": 0.02,
                        "low": 0.0,
                        "high": 0.05,
                    },
                },
            ),
            "quantile_membership": make(
                verdict.Status.UNASSESSABLE,
                verdict.Axis.PRIVACY,
                ("G6",),
                detail={
                    "auc": {"estimate": 0.51, "low": 0.49, "high": 0.53},
                    "tpr": "unassessable: 50 non-members",
                },
            ),
            "agreement": make(
                verdict.Status.PASS,
                verdict.Axis.EXPLAINABILITY,
                ("H15",),
                statistic=0.9,
                low=0.9,
                high=0.9,
                detail={"shap": ["a", "<b>", "c"], "permutation": ["<b>", "a"]},
            ),
            "latency": make(
                verdict.Status.PASS, verdict.Axis.REPRODUCIBILITY, ("M3",)
            ),
        }
        entry = multiplicity.Entry(
            name="fairness_parity",
            status=verdict.Status.FAIL,
            pvalue=0.001,
            adjusted=0.002,
            survives=True,
        )
        family = multiplicity.Family(
            name="fairness",
            correction=verdict.Correction.HOLM,
            guarantee="FWER",
            alpha=0.05,
            entries=(entry,),
            expected=0.05,
        )
        return Layouts.assessment(found, families=(family,))


PAGE = coverage.Coverage(layout=ReportCoverage.full()).render()


class TestReportCoverage:
    """The report coverage tests."""

    def test_without_an_assessment_the_report_says_so(self):
        assert coverage.Coverage(layout=None).render() == (
            "<h2>Coverage matrix</h2><p>no holistic assessment was conducted</p>"
        )

    def test_the_matrix_comes_first_failures_first(self):
        assert PAGE.startswith(
            "<h2>Coverage matrix</h2><p>Task binary_classification: "
        )
        statuses = [
            row.split("</td>")[0]
            for row in PAGE.split("<h3>")[0].split("<tr><td>")[1:]
        ]
        assert statuses == sorted(statuses, key=coverage.ORDER.index)
        assert statuses[0] == "fail"
        assert statuses[-1] == "pass"
        assert statuses.index("unassessable") < statuses.index("optout")
        assert "5 fail, 2 unassessable, 1 optout, 7 pass" in PAGE

    def test_cells_escape_their_reasons(self):
        assert "declared: not a &lt;people&gt; model" in PAGE
        assert "<people>" not in PAGE
        assert "group &lt;b&gt; too small" in PAGE

    def test_blocks_follow_in_axis_order_then_multiplicity(self):
        titles = [part.split("</h3>")[0] for part in PAGE.split("<h3>")[1:]]
        assert titles == [
            "Performance",
            "Behaviour",
            "Fairness",
            "Privacy",
            "Explainability",
            "Shift and corruption",
            "Calibration and uncertainty",
            "Slices",
            "Reproducibility",
            "Multiplicity",
        ]

    def test_performance_reads_the_ci_and_the_baseline_delta(self):
        assert (
            "<p>Held-out roc_auc: 0.8100 [0.7800, 0.8400], one-sided p against "
            "the floor 0.0010</p>"
        ) in PAGE
        assert (
            "<p>Baseline delta (baseline_classification): 0.2000 [0.1500, "
            "0.2500]; versus the simple reference 0.0500 [0.0100, 0.0900]</p>"
        ) in PAGE

    def test_behaviour_calibration_shift_and_slices_lines(self):
        assert (
            "<p>Failure rate (invariance): 0.3000 [0.2000, 0.4000]</p>" in PAGE
        )
        assert (
            "<p>ECE sweep: 0.0100 [0.0050, 0.0200], p-value 0.4000</p>" in PAGE
        )
        assert (
            "<p>Coverage per group: worst sex 0.8000 [0.7000, 0.8800]; 1 of 4 "
            "groups flagged (sex)</p>"
        ) in PAGE
        assert (
            "<p>Worst corruption: gaussian (drop 0.0400 [0.0400, 0.0400], pass)</p>"
        ) in PAGE
        assert "<p>Shift verdict: drift_features fail</p>" in PAGE
        assert (
            "<p>Worst slice: age=old (40 rows, excess 2.0000 [1.5000, 2.5000], "
            "adjusted p 0.0100)</p>"
        ) in PAGE

    def test_fairness_flags_carry_their_ci_and_threshold(self):
        assert (
            "<p>Flag (fairness_parity): 0.2000 [0.1200, 0.2800] against "
            "ceiling parity 0.1000</p>"
        ) in PAGE
        quiet = Layouts.assessment(
            {
                "fairness_impact": Layouts.verdict(
                    verdict.Status.PASS, verdict.Axis.FAIRNESS, ("C2",)
                )
            }
        )
        assert (
            "<p>No fairness flag</p>"
            in coverage.Coverage(layout=quiet).render()
        )

    def test_privacy_reads_auc_and_tpr_where_each_probe_stores_them(self):
        assert (
            "<p>Membership (membership): AUC 0.5200 [0.5000, 0.5400]; TPR at "
            "0.0100 FPR 0.0200 [0.0000, 0.0500]</p>"
        ) in PAGE
        assert (
            "<p>Membership (quantile_membership): AUC 0.5100 [0.4900, 0.5300]; "
            "TPR at n/a FPR unassessable: 50 non-members</p>"
        ) in PAGE

    def test_shap_and_permutation_top_ten_side_by_side(self):
        assert (
            "<tr><td>1</td><td>a</td><td>&lt;b&gt;</td></tr>"
            "<tr><td>2</td><td>&lt;b&gt;</td><td>a</td></tr>"
            "<tr><td>3</td><td>c</td><td></td></tr>"
        ) in PAGE
        assert "rank agreement 0.9000 [0.9000, 0.9000]" in PAGE

    def test_an_axis_without_a_report_line_shows_its_counts(self):
        assert "<h3>Reproducibility</h3><p>1 verdict(s): 1 pass</p>" in PAGE

    def test_multiplicity_states_the_expected_false_alarms(self):
        assert (
            "<h3>Multiplicity</h3><p>14 tests at size 0.0500: 0.7000 false "
            "alarms expected under the global null before correction</p>"
        ) in PAGE
        assert (
            "<tr><td>fairness</td><td>holm</td><td>1</td><td>0.0500</td>"
            "<td>1</td></tr>"
        ) in PAGE

    def test_axis_tables_list_failures_first(self):
        block = PAGE.split("<h3>Fairness</h3>")[1].split("<h3>")[0]
        assert block.index("fairness_parity") < block.index("fairness_impact")
