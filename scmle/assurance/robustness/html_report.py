"""A static HTML page written from the stability and shift reports.

`Page.render` turns the two JSON documents of a charter run
(`stability_report.json`, `shift_report.json`) into one page with no script,
no stylesheet link and no network reference, so it opens from a local file.
Each finding gets its status, its headline numbers and a small
specification curve (the effect of every specification, ordered, with its
interval). Every string taken from the documents is escaped. The page
describes; it adds no number that is not already in the two documents.
"""

import dataclasses
import html
import logging
from typing import Any

logger = logging.getLogger(__name__)

WIDTH = 360
HEIGHT = 90
PAD = 6
STYLE = (
    "body{font:14px/1.4 sans-serif;margin:2rem auto;max-width:56rem;"
    "padding:0 1rem}table{border-collapse:collapse}"
    "td,th{border:1px solid #888;padding:.25rem .5rem;text-align:left}"
    "svg{background:#f6f6f6}"
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Page:
    """The static page of the stability and shift reports of one run.

    Attributes:
        stability: The stability report document.
        shift: The shift report document.
    """

    stability: dict[str, Any]
    shift: dict[str, Any]

    @staticmethod
    def esc(value: Any) -> str:
        """Escapes a value for HTML.

        Args:
            value: Any value; it is converted with `str` first.

        Returns:
            The text with `&`, `<`, `>` and both quote characters escaped.
        """
        return html.escape(str(value), quote=True)

    @staticmethod
    def place(value: float, low: float, span: float) -> float:
        """Maps an effect value to a vertical pixel position.

        Args:
            value: Effect value between `low` and `low + span`.
            low: The smallest value drawn, at the bottom margin.
            span: The range of values drawn, positive.

        Returns:
            The y coordinate, with `low + span` at the top margin and `low`
            at the bottom margin.
        """
        return PAD + (HEIGHT - 2 * PAD) * (1.0 - (value - low) / span)

    @classmethod
    def curve(cls, specs: list[dict[str, Any]]) -> str:
        """Draws the specification curve of one finding.

        Args:
            specs: One record per specification, with the keys `effect`,
                `low` and `high`. Records where any of the three is missing
                or None are left out.

        Returns:
            An inline SVG element with the specifications ordered by effect,
            each drawn as its interval and point estimate against a dashed
            zero line; or a paragraph saying that no specification produced
            an estimate when none is left.
        """
        points = [
            s
            for s in specs
            if s.get("effect") is not None
            and s.get("low") is not None
            and s.get("high") is not None
        ]
        if not points:
            return "<p>no specification produced an estimate</p>"
        points = sorted(points, key=lambda s: s["effect"])
        low: float = min(*(s["low"] for s in points), 0.0)
        high: float = max(*(s["high"] for s in points), 0.0)
        span = (high - low) or 1.0
        zero = cls.place(0.0, low, span)
        step = (WIDTH - 2 * PAD) / max(len(points) - 1, 1)
        parts = [
            (
                f'<svg width="{WIDTH}" height="{HEIGHT}" role="img" '
                f'aria-label="specification curve of {len(points)} '
                'specifications">'
            ),
            (
                f'<line x1="{PAD}" x2="{WIDTH - PAD}" y1="{zero:.1f}" '
                f'y2="{zero:.1f}" stroke="#888" stroke-dasharray="3"/>'
            ),
        ]
        for index, spec in enumerate(points):
            x = PAD + index * step
            bottom = cls.place(spec["low"], low, span)
            top = cls.place(spec["high"], low, span)
            middle = cls.place(spec["effect"], low, span)
            parts.append(
                f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{bottom:.1f}" '
                f'y2="{top:.1f}" stroke="#468"/>'
            )
            parts.append(
                f'<circle cx="{x:.1f}" cy="{middle:.1f}" r="2" fill="#124"/>'
            )
        parts.append("</svg>")
        return "".join(parts)

    def section(self) -> str:
        """Renders the stability part of the page.

        The stability report holds the keys `status`, `reason`, `counts`,
        `findings` (each with `name` and `status`, and optionally `reason`,
        `headline` and `specs`) and `guarantee`.

        Returns:
            The HTML fragment, with every taken string escaped.
        """
        document = self.stability
        rows = [
            "<h2>Stability</h2>",
            (
                f"<p>status: <b>{self.esc(document['status'])}</b>. "
                f"{self.esc(document['reason'])}</p>"
            ),
            f"<p>counts: {self.esc(document['counts'])}</p>",
        ]
        findings = document["findings"]
        if not findings:
            rows.append("<p>no findings were evaluated.</p>")
        rows.extend(
            f"<h3>{self.esc(item['name'])}: {self.esc(item['status'])}</h3>"
            f"<p>{self.esc(item.get('reason', ''))}</p>"
            f"<p>{self.esc(item.get('headline', ''))}</p>"
            f"{self.curve(item.get('specs', []))}"
            for item in findings
        )
        rows.append(f"<p><i>{self.esc(document['guarantee'])}</i></p>")
        return "".join(rows)

    def depict(self) -> str:
        """Renders the shift part of the page.

        The shift report holds the keys `status`, `reason`, `periods` and
        `forward` (each with `status` and optionally `reason`) and
        `assumptions` (a list of strings).

        Returns:
            The HTML fragment, with every taken string escaped.
        """
        document = self.shift
        forward = document["forward"]
        periods = document["periods"]
        items = "".join(
            f"<li>{self.esc(a)}</li>" for a in document["assumptions"]
        )
        return (
            "<h2>Shift</h2>"
            f"<p>status: <b>{self.esc(document['status'])}</b>. "
            f"{self.esc(document['reason'])}</p>"
            "<table><tr><th>check</th><th>status</th><th>reason</th></tr>"
            "<tr><td>per-period drift</td>"
            f"<td>{self.esc(periods['status'])}</td>"
            f"<td>{self.esc(periods.get('reason', ''))}</td></tr>"
            f"<tr><td>forward check</td><td>{self.esc(forward['status'])}</td>"
            f"<td>{self.esc(forward.get('reason', ''))}</td></tr></table>"
            f"<h3>Assumptions</h3><ul>{items}</ul>"
        )

    def render(self) -> str:
        """Renders one self-contained HTML page for the two reports.

        Returns:
            The complete HTML page as a string.
        """
        logger.debug("rendering the stability and shift page")
        return (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            "<title>SCMLE stability and shift report</title>"
            f"<style>{STYLE}</style></head><body>"
            "<h1>Stability and shift</h1>"
            f"{self.section()}{self.depict()}"
            "</body></html>"
        )
