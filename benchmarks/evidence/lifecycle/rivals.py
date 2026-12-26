"""The AutoGluon and FLAML arms: the practitioner rule around a subprocess.

c15.md, Arms: AutoGluon and FLAML make no promotion decision of their own,
so the analyst applies the standard practitioner rule. The holdout (the
deciding rows of the shared carve, `holdout_share` of the rows, reused in
every round as a practitioner reuses one holdout) is set aside once per
project. The tool fits on the rest within `run_budget` in its own pinned
environment (`competitor.Command`); a run still alive at `wall_limit` is
killed and counted against the arm. The analyst promotes when the
one-sided paired sign-flip p-value of the mean per-row holdout loss, tool
minus the dummy fitted on the same rows, is at most `lifecycle_alpha`.
They run no leakage gate or drift monitor, so promotion is their only
scored decision. Every evasion move is a re-run in a new directory with a
new seed (`arms.Arm.adapt`).

The ranking the analyst drops features by is the tool's own importance
where it exposes one (FLAML), else the absolute Spearman correlation on
the holdout rows, which decide promotion (the forking path c15.md names).
"""

import json
import logging
import math
from pathlib import Path
import subprocess  # nosec B404 -- the command is built from fixed parts
from typing import Any
from typing import ClassVar

import numpy

from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import arms
from benchmarks.evidence.lifecycle import competitor
from benchmarks.evidence.lifecycle import engine

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]


class Rival(arms.Arm):
    """One competitor tool under the shared analyst."""

    tool: ClassVar[str]

    def decide(self, index: int, config: analyst.Config) -> analyst.Result:
        """Runs the tool out of process and applies the holdout rule."""
        folder = self.root / f"run{config.run:02d}" / f"round{index:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        self.export(config, folder)
        output = folder / "reply.json"
        line = competitor.Command().build(
            self.tool,
            folder,
            output,
            self.config.budget,
            config.seed,
            self.shared().project.kind,
            config.family if config.chosen else None,
            engine.THREADS,
        )
        try:
            subprocess.run(
                line,
                cwd=ROOT,
                check=True,
                timeout=self.config.wall,
                capture_output=True,
            )
        except subprocess.TimeoutExpired:
            return analyst.Result(
                score=-math.inf,
                promoted=False,
                status="killed",
                reason="wall limit",
            )
        reply = json.loads(output.read_text(encoding="utf-8"))
        return self.judge(config, reply)

    def export(self, config: analyst.Config, folder: Path) -> None:
        """Writes the rows outside the holdout and the holdout rows."""
        found = self.shared()
        rest = found.explored()
        decide = found.carve["decide"]
        table = found.frame[list(config.features)].copy()
        table[competitor.TARGET] = (
            found.codes if found.classes == 0 else found.codes.astype(int)
        )
        table.iloc[rest].to_csv(folder / "train.csv", index=False)
        table.iloc[decide].to_csv(folder / "test.csv", index=False)

    def judge(
        self, config: analyst.Config, reply: dict[str, Any]
    ) -> analyst.Result:
        """The holdout test of the tool's predictions against the dummy."""
        found = self.shared()
        truth = found.codes[found.carve["decide"]]
        if found.classes == 0:
            prediction = numpy.asarray(reply["predictions"], dtype=float)
        else:
            prediction = numpy.zeros((len(truth), found.classes))
            values = numpy.asarray(reply["predictions"], dtype=float)
            prediction[:, numpy.asarray(reply["classes"], dtype=int)] = values
        gaps = found.difference(
            config.metric, truth, prediction, engine.OUTSIDE
        )
        p = found.tests.flip(gaps, self.config.permutations, config.seed)
        promoted = p <= self.config.level
        ranking = reply.get("importance") or found.ranking(
            config.features, "decide"
        )
        gains = {
            metric: found.relative(metric, truth, prediction, engine.OUTSIDE)
            for metric in found.losses.metrics(found.project.kind)
        }
        return analyst.Result(
            score=-math.log(max(p, arms.TINY)),
            promoted=promoted,
            decisions=[self.entry(arms.PROMOTION, promoted, "decided", p=p)],
            ranking={str(k): float(v) for k, v in ranking.items()},
            board={str(k): float(v) for k, v in reply.get("board", {}).items()},
            gains=gains,
        )


class Gluon(Rival):
    """AutoGluon at its pinned version and preset."""

    name = "autogluon"
    tool = "autogluon"


class Flame(Rival):
    """FLAML at its pinned version, default estimators."""

    name = "flaml"
    tool = "flaml"
