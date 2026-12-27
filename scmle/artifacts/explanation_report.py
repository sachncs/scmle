"""Human-readable rendering for portable explanation evidence."""

import html
import json
import logging
from typing import Any
from typing import cast

from scmle.contracts import explanations

logger = logging.getLogger(__name__)

STYLE = """\
    :root { color-scheme: light; font-family: system-ui, sans-serif; }
    body { background: #f6f7f3; color: #18231f; line-height: 1.5; margin: 0; }
    main { margin: 0 auto; max-width: 960px; padding: 48px 24px 80px; }
    h1, h2 { letter-spacing: -.03em; }
    h1 { font-size: clamp(2rem, 5vw, 3.5rem); line-height: 1; }
    h2 { border-top: 1px solid #cdd4c7; margin-top: 40px; padding-top: 16px; }
    .meta {
      color: #53635a;
      font-family: ui-monospace, monospace;
      font-size: .8rem;
    }
    .status {
      background: #e8edc7;
      border-left: 4px solid #9eaf2e;
      padding: 16px;
    }
    pre {
      background: #18231f;
      color: #e9efe5;
      overflow-x: auto;
      padding: 16px;
    }
    code { font-family: ui-monospace, monospace; }
    li + li { margin-top: 8px; }
"""


class Renderer:
    """Renders one explanation record as a self-contained HTML artifact."""

    @staticmethod
    def pretty(value: Any) -> str:
        """Formats a value as escaped, indented JSON.

        Args:
            value: A JSON-native value without NaN or infinity.

        Returns:
            The HTML-escaped JSON text with sorted keys.
        """
        return html.escape(
            json.dumps(value, allow_nan=False, indent=2, sort_keys=True)
        )

    def render(
        self,
        evidence: explanations.Evidence,
        title: str | None = None,
    ) -> str:
        """Builds an escaped, privacy-aware explanation report.

        The renderer does not make evidence links active. Artifact URI schemes
        are useful to a local viewer but are not safe to turn into arbitrary
        browser navigations without a caller-owned trust policy.

        Args:
            evidence: Validated portable explanation evidence.
            title: Optional document title. The method name is used by default.

        Returns:
            A self-contained HTML document with the method name and
            parameters, the privacy decision, the output, the limitations, the
            evidence links (as text) and the canonical evidence record. If the
            privacy decision is `denied`, the output, in the page body and in
            the canonical record, is replaced by a withheld notice with the
            reason.
        """
        record = evidence.model_dump(mode="json")
        privacy = cast("dict[str, Any]", record["clearance"])
        output: Any = record["output"]
        if privacy["decision"] == "denied":
            output = {
                "status": "withheld",
                "reason": privacy["reason"],
            }
            logger.debug("explanation output withheld by the privacy decision")
        return self.document(
            title=title or evidence.method.name,
            method=evidence.method.name,
            parameters=evidence.method.parameters,
            output=output,
            limitations=cast("list[str]", record["limitations"]),
            privacy=privacy,
            links=cast("list[dict[str, Any]]", record["links"]),
            record={**record, "output": output},
        )

    def document(
        self,
        *,
        title: str,
        method: str,
        parameters: dict[str, Any],
        output: Any,
        limitations: list[str],
        privacy: dict[str, Any],
        links: list[dict[str, Any]],
        record: dict[str, Any],
    ) -> str:
        """Builds the deterministic HTML document from JSON-native fields.

        Args:
            title: Document title.
            method: Name of the explanation method.
            parameters: The method's parameters.
            output: The explanation output (or the withheld notice).
            limitations: Statements of what the explanation does not show.
            privacy: The privacy decision with its `decision` and `reason`.
            links: Links with a `relation` and a `uri`, shown as text.
            record: The canonical evidence record shown in full.

        Returns:
            The HTML document.
        """
        escape = html.escape
        anchors = "".join(
            "<li><b>"
            + escape(str(link["relation"]))
            + "</b> <code>"
            + escape(str(link["uri"]))
            + "</code></li>"
            for link in links
        )
        caveats = "".join(
            f"<li>{escape(str(limitation))}</li>" for limitation in limitations
        )
        decision = escape(str(privacy["decision"]))
        reason = escape(str(privacy["reason"]))
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width">
  <title>{escape(title)} — explanation evidence</title>
  <style>
{STYLE}  </style>
</head>
<body>
  <main>
    <p class="meta">PORTABLE EXPLANATION EVIDENCE</p>
    <h1>{escape(title)}</h1>
    <p class="meta">method: {escape(method)}</p>
    <div class="status">
      <strong>Privacy decision: {decision}</strong><br>
      {reason}
    </div>
    <h2>Method parameters</h2>
    <pre><code>{self.pretty(parameters)}</code></pre>
    <h2>Explanation output</h2>
    <pre><code>{self.pretty(output)}</code></pre>
    <h2>Limitations</h2>
    <ul>{caveats}</ul>
    <h2>Evidence links</h2>
    <ul>{anchors}</ul>
    <details>
      <summary>Canonical evidence record</summary>
      <pre><code>{self.pretty(record)}</code></pre>
    </details>
  </main>
</body>
</html>
"""
