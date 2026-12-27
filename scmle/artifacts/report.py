"""Human-readable HTML run report."""

import html
import logging

import pandas

from scmle.artifacts import results

logger = logging.getLogger(__name__)


class Renderer:
    """Renders a self-contained HTML summary of a run."""

    def render(self, result: results.Run, leaderboard: pandas.DataFrame) -> str:
        """Builds the HTML page summarizing a run.

        Args:
            result: The completed run.
            leaderboard: Ranked trials, shown as a table.

        Returns:
            An HTML string with the run summary, findings (the screening
            warning first), leaderboard, test metrics, top-10 permutation
            importance, calibration scores when present, reliability checks,
            links to the per-method explanation pages and the execution plan
            summary.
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
        calibration = result.diagnostics.get("calibration", {})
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
    def reliability(result: results.Run) -> str:
        """Summarizes the reliability checks that have results.

        The checks are fit health, learning curve, development-versus-test
        shift, robustness, the weakest slice and flagged fairness columns.

        Args:
            result: The completed run.

        Returns:
            HTML paragraphs, one per check that has results (one per flagged
            fairness column; a learning curve whose refits raised is a
            `skipped` record and is reported with its reason), or a single
            paragraph saying no checks were available.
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
        shift = result.diagnostics.get("adversarial_validation", {})
        if shift.get("available"):
            lines.append(
                f"Development versus test rows: {escape(shift['verdict'])} "
                f"(separability AUC {shift['auc']:.2f})"
            )
        robust = result.diagnostics.get("robustness", {})
        if robust.get("scenarios"):
            fragile = robust["fragile_under"]
            lines.append(
                "Robustness: fragile under "
                + (", ".join(map(escape, fragile)) if fragile else "none")
            )
        worst = result.diagnostics.get("slice_performance", {}).get("worst")
        if worst:
            top = worst[0]
            lines.append(
                f"Weakest slice: {escape(top['feature'])} = "
                f"{escape(top['slice'])} ({top['rows']} rows, "
                f"{top['gap']:+.3f} versus overall)"
            )
        fair = result.diagnostics.get("fairness", {})
        for column in fair.get("flagged", []):
            flags = "; ".join(fair["columns"][column]["flags"])
            lines.append(f"Fairness ({escape(column)}): {escape(flags)}")
        return (
            "".join(f"<p>{line}</p>" for line in lines)
            or "<p>no checks were available</p>"
        )
