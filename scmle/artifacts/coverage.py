"""The holistic part of the run report, read from the stored assessment.

The run report shows the coverage matrix first (failures first), then one
block per axis with the report line of plan/research/ml_testing.md section
3.1, then the multiplicity summary. Every number is read from the
`holistic.assessment.Assessment.encode` layout; nothing is recomputed.
"""

from collections.abc import Mapping
import dataclasses
import html
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import errors
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# Reporting order of the coverage matrix and of each axis table, failures
# first. Derivation: the run report's order (responsible_ml_plan.md section
# 3, `artifacts/report.py`): a failed cell first, then the cells nobody could
# decide (unassessable), that did not start (skipped) or were cut short
# (truncated), then the declared opt-outs, and the passes last, so a reader
# meets what needs acting on before what does not.
ORDER = ("fail", "unassessable", "skipped", "truncated", "optout", "pass")


class Figures:
    """Formats the stored numbers of a verdict layout for the page.

    Every number is read as the layout stores it; nothing is recomputed.
    """

    @staticmethod
    def figure(value: Any) -> str:
        """One stored number, or `n/a` when it is absent.

        Args:
            value: A stored number, or None.

        Returns:
            The number to four decimals, or `n/a`.
        """
        return "n/a" if value is None else f"{float(value):.4f}"

    @classmethod
    def span(cls, estimate: Any, low: Any, high: Any) -> str:
        """A stored estimate with its stored interval.

        Args:
            estimate: The point estimate, or None.
            low: The interval's lower bound, or None.
            high: The interval's upper bound, or None.

        Returns:
            The estimate, followed by `[low, high]` when both bounds are
            stored.
        """
        text = cls.figure(estimate)
        if low is None or high is None:
            return text
        return f"{text} [{cls.figure(low)}, {cls.figure(high)}]"

    @classmethod
    def measured(cls, found: Mapping[str, Any]) -> str:
        """A verdict's statistic with its interval.

        Args:
            found: A verdict layout (`verdict.Verdict.encode`).

        Returns:
            The statistic and its interval.
        """
        return cls.span(
            found.get("statistic"), found.get("low"), found.get("high")
        )

    @classmethod
    def bar(cls, found: Mapping[str, Any]) -> str:
        """The threshold a verdict was held to.

        Args:
            found: A verdict layout.

        Returns:
            `<kind> <name> <value>`, or an empty string without a threshold.
        """
        threshold = found.get("threshold")
        if not threshold:
            return ""
        return (
            f"{html.escape(str(threshold['kind']))} "
            f"{html.escape(str(threshold['name']))} "
            f"{cls.figure(threshold['value'])}"
        )

    @classmethod
    def triple(cls, value: Any) -> str:
        """A stored `{estimate, low, high}` mapping, a number or a reason.

        Some probes store a secondary statistic (an attack AUC, a TPR) as
        a mapping with its interval, as a bare number, or as the reason it
        could not be measured.

        Args:
            value: The stored value.

        Returns:
            The value with its interval when stored, or the escaped reason.
        """
        if isinstance(value, Mapping):
            return cls.span(
                value.get("estimate"), value.get("low"), value.get("high")
            )
        if isinstance(value, int | float):
            return cls.figure(value)
        return html.escape(str(value))


class Block:
    """One axis block of the run report, after the coverage matrix.

    A subclass names its axis and overrides `headline` with the report
    line of ml_testing.md section 3.1 for that axis; it registers itself
    by subclassing. An axis without a subclass is shown by this base
    class, with its status counts. Every block ends with a table of the
    axis's verdicts, failures first.

    Attributes:
        registry: Axis value to the block class that renders it.
        axis: The axis value (`verdict.Axis`) the block renders.
        title: The block's heading.
        verdicts: Probe name to verdict layout, of this axis only.
    """

    registry: ClassVar[dict[str, type["Block"]]] = {}
    axis: ClassVar[str] = ""
    title: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a block subclass under its axis.

        Args:
            **kwargs: Passed to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Block.registry[cls.axis] = cls

    def __init__(self, verdicts: Mapping[str, Mapping[str, Any]]) -> None:
        """Holds the verdicts of the block's axis.

        Args:
            verdicts: Probe name to verdict layout, of this axis only.
        """
        self.verdicts = dict(verdicts)

    @classmethod
    def of(
        cls, axis: str, verdicts: Mapping[str, Mapping[str, Any]]
    ) -> "Block":
        """The block that renders one axis.

        Args:
            axis: The axis value.
            verdicts: Probe name to verdict layout, of that axis only.

        Returns:
            The registered subclass for the axis, or a base block.
        """
        return cls.registry.get(axis, Block)(verdicts)

    def heading(self, axis: str) -> str:
        """The block's heading.

        Args:
            axis: The axis value, used when the block has no title.

        Returns:
            The title, or the axis value capitalized.
        """
        return self.title or axis.capitalize()

    def headline(self) -> list[str]:
        """The axis's report line (ml_testing.md section 3.1).

        An axis without a report line of its own gets its status counts.

        Returns:
            HTML lines.
        """
        statuses = [str(found["status"]) for found in self.verdicts.values()]
        counts = ", ".join(
            f"{statuses.count(status)} {status}"
            for status in ORDER
            if status in statuses
        )
        return [f"{len(statuses)} verdict(s): {html.escape(counts)}"]

    def pick(self, *names: str) -> list[Mapping[str, Any]]:
        """The block's verdict layouts of the named probes, in that order.

        Args:
            *names: Probe names.

        Returns:
            The layout of each named probe that left a verdict.
        """
        return [pair[1] for pair in self.found(*names)]

    def found(self, *names: str) -> list[tuple[str, Mapping[str, Any]]]:
        """The block's verdicts of the named probes, in the given order.

        Args:
            *names: Probe names.

        Returns:
            Each named probe that left a verdict, with its layout.
        """
        return [(n, self.verdicts[n]) for n in names if n in self.verdicts]

    def table(self) -> str:
        """Every verdict of the axis, failures first.

        Returns:
            An HTML table: test, ids, status, statistic with its interval,
            threshold and reason.
        """
        escape = html.escape
        ranked = sorted(
            self.verdicts.items(),
            key=lambda item: (Coverage.rank(item[1]["status"]), item[0]),
        )
        rows = "".join(
            f"<tr><td>{escape(name)}</td>"
            f"<td>{escape(', '.join(found.get('ids', ())))}</td>"
            f"<td>{escape(str(found['status']))}</td>"
            f"<td>{Figures.measured(found)}</td>"
            f"<td>{Figures.bar(found)}</td>"
            f"<td>{escape(str(found.get('reason', '')))}</td></tr>"
            for name, found in ranked
        )
        return (
            "<table><tr><th>Test</th><th>Ids</th><th>Status</th>"
            "<th>Statistic</th><th>Threshold</th><th>Reason</th></tr>"
            f"{rows}</table>"
        )

    def render(self, axis: str) -> str:
        """The whole block.

        Args:
            axis: The axis value.

        Returns:
            The heading, the report line and the verdict table.
        """
        lines = "".join(f"<p>{line}</p>" for line in self.headline())
        return (
            f"<h3>{html.escape(self.heading(axis))}</h3>{lines}{self.table()}"
        )


class Performance(Block):
    """Correctness and value: the held-out CI and the baseline delta."""

    axis = "correctness"
    title = "Performance"

    def headline(self) -> list[str]:
        """The held-out metric with its CI and the baseline delta.

        Returns:
            One line per stored A1 and A2 verdict.
        """
        lines = []
        for name, found in self.found("heldout"):
            detail = found.get("detail", {})
            lines.append(
                f"Held-out {html.escape(str(detail.get('metric', name)))}: "
                f"{Figures.measured(found)}, one-sided p against the floor "
                f"{Figures.figure(detail.get('pvalue'))}"
            )
        for name, found in self.found(
            "baseline_classification", "baseline_regression"
        ):
            simple = found.get("detail", {}).get("simple")
            line = (
                f"Baseline delta ({html.escape(name)}): "
                f"{Figures.measured(found)}"
            )
            if simple:
                reference = Figures.span(
                    simple["delta"], simple["low"], simple["high"]
                )
                line += f"; versus the simple reference {reference}"
            lines.append(line)
        return lines


class Behaviour(Block):
    """Behaviour: the failure rate of each behavioural test."""

    axis = "behaviour"
    title = "Behaviour"

    def headline(self) -> list[str]:
        """The failure rate of B1, B2 and B3.

        Returns:
            One line per stored behaviour verdict.
        """
        return [
            f"Failure rate ({html.escape(name)}): {Figures.measured(found)}"
            for name, found in self.found(
                "invariance", "monotonicity", "functionality"
            )
        ]


class Calibration(Block):
    """Calibration: the ECE sweep with its p-value and coverage per group."""

    axis = "calibration"
    title = "Calibration and uncertainty"

    def headline(self) -> list[str]:
        """The ECE sweep, marginal coverage and coverage per group.

        Returns:
            One line per stored J1 sweep, J9 and J10 verdict.
        """
        escape = html.escape
        lines = [
            f"ECE sweep: {Figures.measured(found)}, p-value "
            f"{Figures.figure(found.get('detail', {}).get('pvalue'))}"
            for found in self.pick("calibration_sweep")
        ]
        lines += [
            f"Marginal coverage: {Figures.measured(found)}"
            for found in self.pick("coverage_marginal")
        ]
        for found in self.pick("coverage_groups"):
            detail = found.get("detail", {})
            flagged = detail.get("flagged", [])
            worst = escape(str(detail.get("worst", "n/a")))
            lines.append(
                f"Coverage per group: worst {worst} "
                f"{Figures.measured(found)}; {len(flagged)} of "
                f"{detail.get('groups', 'n/a')} groups flagged"
                + (
                    f" ({escape(', '.join(map(str, flagged)))})"
                    if flagged
                    else ""
                )
            )
        return lines


class Shift(Block):
    """Shift and corruption: the worst corruption and the shift verdict."""

    axis = "shift"
    title = "Shift and corruption"

    def headline(self) -> list[str]:
        """The worst corruption and the status of each shift test.

        Returns:
            The I6 line and one line naming every stored shift verdict.
        """
        lines = []
        for found in self.pick("corruption_severity"):
            worst = html.escape(str(found.get("detail", {}).get("worst")))
            status = html.escape(str(found["status"]))
            lines.append(
                f"Worst corruption: {worst} "
                f"(drop {Figures.measured(found)}, {status})"
            )
        shifts = self.found(
            "drift_features", "drift_domain", "drift_serving", "shift_labels"
        )
        if shifts:
            lines.append(
                "Shift verdict: "
                + ", ".join(
                    f"{html.escape(name)} {html.escape(str(found['status']))}"
                    for name, found in shifts
                )
            )
        return lines


class Slices(Block):
    """Slices: the worst slice with its CI."""

    axis = "slices"
    title = "Slices"

    def headline(self) -> list[str]:
        """The worst discovered slice with its interval.

        Returns:
            One line per stored L1/L2 verdict that names a worst slice.
        """
        lines = []
        for found in self.pick("slices_classification", "slices_regression"):
            worst = found.get("detail", {}).get("worst") or ()
            if worst:
                top = worst[0]
                lines.append(
                    f"Worst slice: {html.escape(str(top['slice']))} "
                    f"({top['rows']} rows, excess "
                    f"{Figures.span(top['excess'], top['low'], top['high'])}, "
                    f"adjusted p {Figures.figure(top.get('adjusted'))})"
                )
        return lines


class Fairness(Block):
    """Fairness: every flagged fairness test with its CI."""

    axis = "fairness"
    title = "Fairness"

    def headline(self) -> list[str]:
        """The failed fairness verdicts, each with its CI and threshold.

        Returns:
            One line per flag, or one line saying there is none.
        """
        flags = [
            f"Flag ({html.escape(name)}): {Figures.measured(found)} against "
            f"{Figures.bar(found)}"
            for name, found in sorted(self.verdicts.items())
            if found["status"] == "fail"
        ]
        return flags or ["No fairness flag"]


class Privacy(Block):
    """Privacy: the membership attack AUC and TPR at 1% FPR."""

    axis = "privacy"
    title = "Privacy"

    def headline(self) -> list[str]:
        """The attack AUC and TPR at the fixed FPR of each membership test.

        A loss-threshold verdict held to `leak` states the AUC as its
        statistic; otherwise the AUC is in its detail.

        Returns:
            One line per stored membership verdict.
        """
        lines = []
        for name, found in self.found("membership", "quantile_membership"):
            detail = found.get("detail", {})
            threshold = found.get("threshold") or {}
            auc = (
                Figures.measured(found)
                if threshold.get("name") == "leak"
                else Figures.triple(detail.get("auc"))
            )
            tpr = detail.get("tpr")
            fpr = tpr.get("fpr") if isinstance(tpr, Mapping) else None
            lines.append(
                f"Membership ({html.escape(name)}): AUC {auc}; TPR at "
                f"{Figures.figure(fpr)} FPR {Figures.triple(tpr)}"
            )
        return lines


class Explanations(Block):
    """Explainability: the SHAP and permutation top-10, side by side."""

    axis = "explainability"
    title = "Explainability"

    def headline(self) -> list[str]:
        """The top-10 of both rankings, as the H15 probe stored them.

        Returns:
            A table of the two rankings, or the reason they are missing.
        """
        escape = html.escape
        for found in self.pick("agreement"):
            detail = found.get("detail", {})
            left = [escape(str(name)) for name in detail.get("shap") or ()]
            right = [
                escape(str(name)) for name in detail.get("permutation") or ()
            ]
            if not left and not right:
                reason = escape(str(found.get("reason", "")))
                return [f"SHAP and permutation top-10 unavailable: {reason}"]
            depth = max(len(left), len(right))
            left += [""] * (depth - len(left))
            right += [""] * (depth - len(right))
            rows = "".join(
                f"<tr><td>{k + 1}</td><td>{left[k]}</td>"
                f"<td>{right[k]}</td></tr>"
                for k in range(depth)
            )
            table = (
                "<table><tr><th>Rank</th><th>SHAP</th><th>Permutation</th>"
                f"</tr>{rows}</table>"
            )
            agreement = Figures.measured(found)
            title = f"SHAP and permutation top-10 (rank agreement {agreement})"
            return [f"{title}:{table}"]
        return ["SHAP and permutation top-10 unavailable: no agreement verdict"]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Coverage:
    """The holistic part of the run report, read from the stored assessment.

    Attributes:
        layout: `Assessment.encode()`, or None when no assessment ran.
    """

    layout: Mapping[str, Any] | None

    @staticmethod
    def rank(status: str) -> int:
        """A status's position in the report order.

        Args:
            status: A stored status value.

        Returns:
            Its index in `ORDER`; an unknown status sorts first, so it is
            never hidden among the passes.
        """
        return ORDER.index(status) if status in ORDER else -1

    def stored(self) -> Mapping[str, Any]:
        """The stored assessment the sections read.

        Returns:
            `layout`.

        Raises:
            ArtifactError: If no assessment ran; `render` writes its own
                paragraph then and reads no section.
        """
        if self.layout is None:
            logger.error("a coverage section was read without an assessment")
            raise errors.ArtifactError("no holistic assessment was stored")
        return self.layout

    def matrix(self) -> str:
        """The coverage matrix, failures first.

        Returns:
            The status counts and one table row per cell.
        """
        escape = html.escape
        table = self.stored()["table"]
        counts = table.get("counts", {})
        tally = ", ".join(
            f"{counts[status]} {status}" for status in ORDER if status in counts
        )
        cells = sorted(
            table.get("cells", ()), key=lambda c: self.rank(c["status"])
        )
        rows = "".join(
            f"<tr><td>{escape(str(cell['status']))}</td>"
            f"<td>{escape(str(cell['code']))}</td>"
            f"<td>{escape(str(cell['axis']))}</td>"
            f"<td>{escape(str(cell.get('name', '')))}</td>"
            f"<td>{'yes' if cell.get('required') else 'no'}</td>"
            f"<td>{escape(self.reason(cell))}</td></tr>"
            for cell in cells
        )
        return (
            f"<h2>Coverage matrix</h2><p>Task {escape(str(table['task']))}: "
            f"{escape(tally) or 'no cells'}</p>"
            "<table><tr><th>Status</th><th>Id</th><th>Axis</th><th>Test</th>"
            f"<th>Required</th><th>Reason</th></tr>{rows}</table>"
        )

    @staticmethod
    def reason(cell: Mapping[str, Any]) -> str:
        """A cell's reason, with a declared opt-out on a measured cell.

        Args:
            cell: A stored matrix cell.

        Returns:
            The stored reason, followed by the opt-out reason when the cell
            kept a measured outcome under a declared opt-out.
        """
        reason = str(cell.get("reason", ""))
        optout = str(cell.get("optout", ""))
        if optout and cell.get("found") is not None:
            return f"{reason} (opted out: {optout})".strip()
        return reason

    def blocks(self) -> str:
        """One block per axis that has a verdict, in `verdict.Axis` order.

        Returns:
            The blocks, concatenated.
        """
        verdicts = self.stored().get("verdicts", {})
        axes = {axis.value: {} for axis in verdict.Axis}
        for name, found in verdicts.items():
            axes.setdefault(str(found["axis"]), {})[name] = found
        return "".join(
            Block.of(axis, found).render(axis)
            for axis, found in axes.items()
            if found
        )

    def multiplicity(self) -> str:
        """The multiplicity summary: tests, size and expected false alarms.

        Returns:
            One line for the whole review and one table row per family.
        """
        escape = html.escape
        review = self.stored()["review"]
        rows = "".join(
            f"<tr><td>{escape(str(family['name']))}</td>"
            f"<td>{escape(str(family['correction']))}</td>"
            f"<td>{len(family.get('entries', ()))}</td>"
            f"<td>{Figures.figure(family['expected'])}</td>"
            f"<td>{len(family.get('discoveries', ()))}</td></tr>"
            for family in review.get("families", ())
        )
        return (
            f"<h3>Multiplicity</h3><p>{review['tests']} tests at size "
            f"{Figures.figure(review['alpha'])}: "
            f"{Figures.figure(review['expected'])} false alarms expected "
            "under the global null before correction</p>"
            "<table><tr><th>Family</th><th>Correction</th><th>Tests</th>"
            "<th>Expected false alarms</th><th>Discoveries</th></tr>"
            f"{rows}</table>"
        )

    def render(self) -> str:
        """The coverage matrix, the axis blocks and the multiplicity summary.

        Returns:
            The HTML, or one paragraph saying no assessment was conducted.
        """
        if self.layout is None:
            return (
                "<h2>Coverage matrix</h2>"
                "<p>no holistic assessment was conducted</p>"
            )
        logger.debug(
            "rendered %d verdicts", len(self.layout.get("verdicts", {}))
        )
        return self.matrix() + self.blocks() + self.multiplicity()
