"""Human-readable HTML run report.

Besides the page itself (`Renderer`), this module holds the axis blocks
(`coverage.Block` subclasses, registered by subclassing) for the tests
whose report line plan/research/ml_testing.md section 3.1 leaves to the
existing report: evasion (D17 random noise, D3 HopSkipJump and its excess
over noise, D1 decision-tree attack), data (K8 split optimism) and
reproducibility (M1 determinism, M3 latency and footprint). Each line
states the stored statistic with its stored interval and threshold, read
from the assessment layout; nothing is recomputed. The reporting
checklists, the dataset card (N3) and REFORMS (N4), get one line each
from their coverage-matrix cell (`Renderer.reporting`), naming every item
nobody answered.
"""

from collections.abc import Mapping
import html
import logging
from typing import Any

import pandas

from scmle.artifacts import coverage
from scmle.artifacts import results

logger = logging.getLogger(__name__)

# The reporting checklists the report states, by catalogue id, with their
# titles (`reconcile.Datasheet`, `reconcile.Reforms`).
CHECKLISTS = (("N3", "Dataset card"), ("N4", "REFORMS"))


class Renderer:
    """Renders a self-contained HTML summary of a run."""

    def render(self, result: results.Run, leaderboard: pandas.DataFrame) -> str:
        """Builds the HTML page summarizing a run.

        Args:
            result: The completed run.
            leaderboard: Ranked trials, shown as a table.

        Returns:
            HTML: run summary, assessment (`coverage.Coverage`), N3 and N4
            checklists (`reporting`), findings (screening warning first),
            leaderboard, test metrics, top-10 permutation importance,
            calibration, reliability checks, explanation pages and plan.
        """
        escape = html.escape
        rows = "".join(
            f"<tr><td>{escape(name)}</td><td>{value:.4f}</td></tr>"
            for name, value in result.evaluation["metrics"].items()
        )
        findings = (
            *result.profile.quality,
            *result.profile.risks,
        )
        warning = result.profile.admonition
        rest = [f for f in findings if f != warning]
        items = (
            "".join(f"<li>{escape(f)}</li>" for f in rest) or "<li>none</li>"
        )
        if warning:
            items = f"<li><b>WARNING {escape(warning)}</b></li>" + (
                items if rest else ""
            )
        summary = escape(result.plan.summary()).replace("\n", "<br>")
        importance = result.salience().head(10)
        ranking = (
            importance.to_html(
                index=False, border=0, float_format=lambda v: f"{v:.4f}"
            )
            if len(importance)
            else "<p>unavailable</p>"
        )
        # Binary runs write `calibration`, multiclass runs `reliability`.
        calibration = result.diagnostics.get(
            "calibration", result.diagnostics.get("reliability", {})
        )
        calibrated = (
            f"<p>Brier score {calibration['brier_score']:.4f}, expected "
            f"calibration error {calibration['expected_calibration_error']:.4f}"
            "</p>"
            if "brier_score" in calibration
            else ""
        )
        reliability = self.reliability(result)
        explained = result.evaluation.get("explanations", {})
        pages = (
            "".join(
                f'<li><a href="explanations/{escape(name)}.html">'
                f"{escape(name)}</a></li>"
                for name in sorted(explained)
            )
            or "<li>unavailable</li>"
        )
        logger.debug("rendered the report of run %s", result.identifier)
        return (
            f"<!doctype html><meta charset=utf-8>"
            f"<title>{escape(result.identifier)}</title>"
            f"<h1>{escape(result.identifier)}</h1>"
            f"<p><b>{escape(result.summary())}</b></p>"
            f"{coverage.Coverage(layout=result.assessment).render()}"
            f"<h2>Reporting checklists</h2>{self.reporting(result)}"
            f"<h2>Findings</h2><ul>{items}</ul>"
            f"<h2>Leaderboard</h2>{leaderboard.to_html(index=False, border=0)}"
            f"<h2>Final test metrics ({escape(result.model)})</h2>"
            f"<table>{rows}</table>"
            f"<h2>Feature importance (permutation)</h2>{ranking}"
            f"{calibrated}"
            f"<h2>Reliability checks</h2>{reliability}"
            f"<h2>Explanation evidence</h2><ul>{pages}</ul>"
            f"<details><summary>The plan: every technique considered</summary>"
            f"<p>{summary}</p></details>"
        )

    @staticmethod
    def reporting(result: results.Run) -> str:
        """States the dataset card (N3) and REFORMS (N4) checklists.

        Args:
            result: The completed run.

        Returns:
            One HTML paragraph per checklist: its status, the number of
            items answered and every item nobody answered, read from its
            matrix cell; a checklist without a cell is stated as not
            checked.
        """
        escape = html.escape
        layout = result.assessment or {}
        cells = {
            str(cell["code"]): cell
            for cell in layout.get("table", {}).get("cells", ())
        }
        lines = []
        for code, title in CHECKLISTS:
            cell = cells.get(code)
            found = None if cell is None else cell.get("found")
            if found is None:
                lines.append(f"{title} ({code}): not checked in this run")
                continue
            detail = found.get("detail", {})
            missing = [str(name) for name in detail.get("defects", ())]
            lines.append(
                f"{title} ({code}): <b>{escape(str(found['status']))}</b>; "
                f"{detail.get('answered', 'n/a')} answered, "
                + (
                    f"missing: {escape(', '.join(missing))}"
                    if missing
                    else "none missing"
                )
            )
        return "".join(f"<p>{line}</p>" for line in lines)

    @staticmethod
    def reliability(result: results.Run) -> str:
        """Summarizes the reliability checks that have results.

        The checks are fit health, learning curve and the weakest slice of
        the slice report. Shift, corruption robustness and fairness are
        holistic probes, shown in their axis blocks (`coverage.Block`).

        Args:
            result: The completed run.

        Returns:
            HTML paragraphs, one per check that has results (a learning
            curve whose refits raised is a `skipped` record and is reported
            with its reason), or a single paragraph saying no checks were
            available.
        """
        escape = html.escape
        lines = []
        health = result.evaluation.get("health")
        if health:
            lines.append(
                f"Fit health: <b>{escape(health['verdict'])}</b> "
                f"({escape(health['note'])})"
            )
        curve = result.evaluation.get("learning")
        if curve and "skipped" in curve:
            lines.append(
                f"Learning curve: skipped ({escape(curve['skipped'])})"
            )
        elif curve:
            lines.append(
                f"Learning curve: <b>{escape(curve['verdict'])}</b> "
                f"(last step {curve['gains']['last']:+.4f}, whole curve "
                f"{curve['gains']['total']:+.4f})"
            )
        worst = result.diagnostics.get("slice_performance", {}).get("worst")
        if worst:
            top = worst[0]
            lines.append(
                f"Weakest slice: {escape(top['feature'])} = "
                f"{escape(top['slice'])} ({top['rows']} rows, "
                f"{top['gap']:+.3f} versus overall)"
            )
        return (
            "".join(f"<p>{line}</p>" for line in lines)
            or "<p>no checks were available</p>"
        )


class Measured(coverage.Block):
    """An axis block whose report lines name a test and its stored numbers.

    Each line follows the status counts of the base block, so the counts
    stay the block's first line. It names no axis of its own (its
    registry key is the empty axis, which no verdict carries).
    """

    def line(self, label: str, found: Mapping[str, Any]) -> str:
        """One test's statistic, interval, threshold and status.

        Args:
            label: What the statistic is, already escaped.
            found: The verdict layout.

        Returns:
            `<label>: <statistic> [<low>, <high>] against <threshold>,
            <status>`, with the reason after the status when one is stored.
        """
        bar = coverage.Figures.bar(found)
        reason = str(found.get("reason", ""))
        return (
            f"{label}: {coverage.Figures.measured(found)}"
            + (f" against {bar}" if bar else "")
            + f", {html.escape(str(found['status']))}"
            + (f" ({html.escape(reason)})" if reason else "")
        )


class Evasion(Measured):
    """Evasion: the random-noise flip rate and each attack's success."""

    axis = "evasion"

    def headline(self) -> list[str]:
        """The status counts, then D17, D3 (with its excess) and D1.

        Returns:
            The counts and one line per stored evasion verdict of these
            tests.
        """
        figure = coverage.Figures.figure
        lines = super().headline()
        for found in self.pick("evasion_noise"):
            lines.append(self.line("Random-noise flip rate (D17)", found))
        for found in self.pick("evasion_excess"):
            detail = found.get("detail", {})
            lines.append(
                self.line("Attack success beyond random noise (D3, D17)", found)
                + f"; attack {figure(detail.get('attack'))}, random "
                f"{figure(detail.get('random'))}"
            )
        for found in self.pick("evasion_hopskipjump"):
            lines.append(self.line("HopSkipJump success rate (D3)", found))
        for found in self.pick("evasion_tree"):
            lines.append(self.line("Decision-tree attack success (D1)", found))
        return lines


class Data(Measured):
    """Data and leakage: the K8 split optimism."""

    axis = "data"

    def headline(self) -> list[str]:
        """The status counts, then the random-split optimism (K8).

        Returns:
            The counts and one line per stored K8 verdict.
        """
        figure = coverage.Figures.figure
        lines = super().headline()
        for found in self.pick("splits"):
            detail = found.get("detail", {})
            design = html.escape(str(detail.get("design", "honest")))
            lines.append(
                self.line(
                    f"Random-split optimism over the {design} split (K8)",
                    found,
                )
                + f"; random {figure(detail.get('random'))}, honest "
                f"{figure(detail.get('honest'))}"
            )
        return lines


class Reproducibility(Measured):
    """Reproducibility and efficiency: M1 determinism, M3 serving cost."""

    axis = "reproducibility"

    def headline(self) -> list[str]:
        """The status counts, then M1 and the M3 latency and footprint.

        Returns:
            The counts and one line per stored M1 and M3 verdict.
        """
        lines = super().headline()
        for found in self.pick("determinism"):
            detail = found.get("detail", {})
            lines.append(
                self.line(
                    "Share of rows whose same-seed refits differ (M1)", found
                )
                + f"; {detail.get('differing', 'n/a')} of "
                f"{detail.get('rows', 'n/a')} rows"
            )
        for found in self.pick("latency"):
            lines.append(self.latency(found))
        for found in self.pick("footprint"):
            lines.append(self.line("Model size in MB (M3)", found))
        return lines

    def latency(self, found: Mapping[str, Any]) -> str:
        """The M3 latency line: percentiles, throughput, memory, energy.

        Args:
            found: The latency verdict layout.

        Returns:
            The scaled 95th percentile against the declared limit, then
            each stored percentile with its exact interval, the
            throughput, the peak memory and the energy estimate with its
            stated basis.
        """
        detail = found.get("detail", {})
        figure = coverage.Figures.figure
        quantiles = ", ".join(
            f"{key} "
            + coverage.Figures.span(
                detail.get(key),
                detail.get(f"{key}low"),
                detail.get(f"{key}high"),
            )
            for key in ("p50", "p95", "p99")
            if key in detail
        )
        text = self.line(
            "Single-row latency, 95th percentile with headroom, ms (M3)", found
        )
        if quantiles:
            text += f"; {quantiles} ms"
        if "throughput" in detail:
            text += (
                f"; throughput {figure(detail.get('throughput'))} rows/s, "
                f"peak memory {figure(detail.get('memory'))} MB, energy "
                f"{figure(detail.get('energy'))} mJ per row "
                f"({html.escape(str(detail.get('basis', '')))})"
            )
        return text
