"""Claim C15: one error budget for the whole lifecycle of a project.

The harness of docs/preregistration/c15.md. Over a stream of projects with
no true signal, each worked by the same adaptive analyst who re-queries
after every result, full scmle must rarely ever promote a model, while
scmle without e-values and scmle with per-decision e-values but no shared
budget must promote often enough to show that the controls, and the shared
budget, are what hold the rate down; on projects with a planted signal
full scmle must still promote on at least half.

Modules:

* `settings`: the C15 variables from `acceptance.toml`.
* `projects`: the null generator (permuted validation tables and simulated
  worlds with monitoring batches) and the signal generator.
* `analyst`: the adaptive analyst every arm shares.
* `engine`: the carve, folds, gates and promotion rule every arm shares.
* `evidence`: the per-row losses and the tests.
* `product`: one round of a scmle arm through `scmle.api.project.Project`
  under the arm's ledger mode.
* `account`: a scmle arm's view of the product's account of its data
  (`scmle.pipeline.stages.modes.Account`: the mode's persisted decision
  streams and the opened folds of the confirmation set) and its budget.
* `arms`, `rivals`: the six arms; `competitor` runs AutoGluon and FLAML in
  their own environments, pinned by the lock files `autogluon.txt` and
  `flaml.txt`.
* `scoring`: rows, rates, Clopper-Pearson bounds and the verdict.
* `runner`: the append-only, resumable run.
* `power`: the simulated true-promotion chance of each confirmation design
  (c15.md, Sample size).

    python -m benchmarks.evidence.lifecycle --write
    python -m benchmarks.evidence.lifecycle --write --projects 20 --arms full

`summary` answers the scorecard (`benchmarks.scorecard.Lifecycle`) for each
clause. A development run (the stream `lifecycle.development`, or fewer
projects or arms than registered) decides nothing, so its clauses read
`not measured`. This package's import loads nothing beyond the standard
library, so the competitor worker can run in an environment without scmle.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Summary:
    """The scorecard's reading of `lifecycle.json`, one clause at a time.

    Attributes:
        path: The summary document.
    """

    PATH = Path(__file__).resolve().parent.parent / "lifecycle.json"
    DEVELOPMENT = "lifecycle.development"

    def __init__(self, path: Path = PATH) -> None:
        """Binds the document's path."""
        self.path = path

    def __call__(
        self, clause: str, document: dict[str, Any] | None = None
    ) -> tuple[str, str]:
        """The value text and verdict of one C15 clause.

        Args:
            clause: `null`, `evalues`, `shared`, `signal` or
                `conservation` (`benchmarks.scorecard.Lifecycle.CLAUSES`).
            document: The summary document, or None to read `path`.

        Returns:
            The measured value and `pass`, `fail` or `not measured`.

        Raises:
            ValueError: If the document is missing, unreadable or names no
                such clause.
        """
        if document is None:
            if not self.path.exists():
                raise ValueError(f"{self.path.name} has not been written")
            document = json.loads(self.path.read_text(encoding="utf-8"))
        conditions = document["verdict"]["conditions"]
        if clause not in conditions:
            raise ValueError(f"unknown C15 clause {clause!r}")
        text = self.text(clause, document["arms"])
        decides = (
            document["registered"] and document["stream"] != self.DEVELOPMENT
        )
        if not decides:
            return f"{text} (development run, decides nothing)", "not measured"
        return text, "pass" if conditions[clause] else "fail"

    def text(self, clause: str, stats: dict[str, Any]) -> str:
        """The measured value of one clause, from the per-arm rates."""
        picks = {
            "null": ("full", "false_promotion", "upper"),
            "evalues": ("plain", "promotion_only", "lower"),
            "shared": ("single", "promotion_only", "lower"),
            "signal": ("full", "true_promotion", "lower"),
        }
        if clause == "conservation":
            full = stats.get("full")
            if full is None:
                return "full scmle did not run"
            return f"{full['recoveries']} budget recoveries by evasion moves"
        arm, rate, side = picks[clause]
        found = stats.get(arm)
        if found is None:
            return f"{arm} did not run"
        count = found[rate]
        return (
            f"{arm}: {count['hits']}/{count['n']} projects, one-sided "
            f"{side} bound {count[side]:.4f}"
        )


summary = Summary()
