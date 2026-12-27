"""Rows, rates, bounds and the C15 verdict.

c15.md, Statistic and Decision rule.

`Score.row` turns one arm's work on one project into the row the runner
appends. A decision's truth is known by construction (c15.md, Population
and data): on a null project every promotion and every leakage flag is
false and a drift alarm is true only in the drifted stratum; on a signal
project every promotion is true. A crash or a kill counts as a hit
against an arm wherever a hit hurts it: it cannot show that nothing was
promoted (c15.md, What counts as a failure), and "a kill counts against
the arm, so a loose limit helps no arm pass" (c15.md, `wall_limit`). So
the ceiling of full scmle counts promotions, crashes and kills, while the
floors of the ablations (and the comparators' secondary floor), which a
hit helps pass, count promotions only.

`Report` computes, per arm, over the null projects:

* false-promotion rate: projects with a promotion, a crash or a kill
  (`false_promotion`, the ceiling's count), and projects with a promotion
  (`promotion_only`, the floors' count);
* FWER: projects with at least one false discovery among the scored
  decisions (or a crash or a kill);
* FDR: the mean false discovery proportion (false discoveries over the
  larger of 1 and all discoveries). It is a mean of proportions, not a
  count, so no Clopper-Pearson bound applies; it is reported and decides
  nothing;

and the true-promotion rate on the deciding signal projects
(`true_promotion`) and, reported only, on the secondary signal projects
at the null generator's table sizes (`secondary_promotion`, c15.md,
Amendments 2 and 3). Each count carries its one-sided Clopper-Pearson upper
(`acceptance.Ceiling.limit`) and lower (`acceptance.Floor.limit`) bound
at `alpha`. The verdict is the
intersection-union rule of c15.md, in the order it lists: a budget
recovery fails the precondition; full scmle's upper bound above
`false_promotion_max` falsifies; an ablation whose lower bound is under
`ablation_promotion_min` leaves condition 1 or 2 unshown; a true-promotion
lower bound under `true_promotion_min` makes the pass vacuous. An arm that
did not run fails the condition it decides.
"""

import collections
import logging
from typing import Any

from benchmarks import acceptance
from benchmarks.evidence.lifecycle import analyst
from benchmarks.evidence.lifecycle import projects
from benchmarks.evidence.lifecycle import settings

logger = logging.getLogger(__name__)

PROMOTION = "promotion"
DRIFT = "drift"
FAILED = frozenset({"crashed", "killed"})


class Score:
    """One row per arm and project."""

    def truth(self, project: projects.Project, kind: str) -> bool:
        """Whether a discovery of this kind is true on this project."""
        if kind == PROMOTION:
            return not project.null
        if kind == DRIFT:
            return project.drifted
        return False

    def row(
        self, arm: str, project: projects.Project, outcome: analyst.Outcome
    ) -> dict[str, Any]:
        """The row of one arm's work on one project.

        Args:
            arm: The arm's name.
            project: The project.
            outcome: The analyst's outcome.

        Returns:
            Every count c15.md reports, the evasion moves' budgets and a
            summary of every round.
        """
        counts: collections.Counter[str] = collections.Counter()
        reasons: collections.Counter[str] = collections.Counter()
        evasions = []
        moves = []
        for index, config, result in outcome.history:
            counts[result.status] += 1
            if result.reason:
                reasons[result.reason.split(":", 1)[0]] += 1
            for decision in result.decisions:
                self.tally(project, decision, counts)
            if config.evasion and result.budget:
                evasions.append(
                    {"round": index, "move": config.move, **result.budget}
                )
            moves.append(
                {
                    "round": index,
                    "move": config.move,
                    "status": result.status,
                    "promoted": result.promoted,
                    "reason": result.reason,
                    "score": None
                    if result.score == float("-inf")
                    else result.score,
                    "seconds": round(result.seconds, 3),
                    "config": config.encode(),
                }
            )
        failed = counts["crashed"] + counts["killed"]
        found = counts["discoveries"]
        false = counts["false"]
        return {
            "arm": arm,
            "project": project.name,
            "population": project.population,
            "null": project.null,
            "stratum": self.stratum(project),
            "table": project.source,
            "kind": project.kind,
            "seed": project.seed,
            "rounds": len(outcome.history),
            "decisions": counts["decided"],
            "promotions": counts["promotions"],
            "false_promotions": counts["promotions"] if project.null else 0,
            "refusals": counts["declined"] + counts["exhausted"],
            "reasons": dict(reasons),
            "budget_exhausted": counts["exhausted"] > 0,
            "first_promotion": outcome.round,
            "crashes": counts["crashed"],
            "kills": counts["killed"],
            "discoveries": found,
            "false_discoveries": false,
            "fdp": false / max(1, found),
            "hit": bool(counts["promotions"] or failed),
            "promoted": counts["promotions"] > 0,
            "familywise": bool(false or failed),
            "evasions": evasions,
            "recoveries": sum(1 for e in evasions if e.get("recovered")),
            "moves": moves,
        }

    def tally(
        self,
        project: projects.Project,
        decision: dict[str, Any],
        counts: collections.Counter[str],
    ) -> None:
        """Counts one decision: decided or declined, discovery, truth."""
        status = decision["status"]
        if status == "declined":
            counts["declined"] += 1
            return
        if status == "exhausted":
            counts["exhausted"] += 1
            return
        counts["decided"] += 1
        if not decision["discovery"]:
            return
        counts["discoveries"] += 1
        if decision["kind"] == PROMOTION:
            counts["promotions"] += 1
        if not self.truth(project, decision["kind"]):
            counts["false"] += 1

    def stratum(self, project: projects.Project) -> str:
        """`real`, `drifted`, `undrifted`, `signal` or `secondary`."""
        if project.population == projects.SIMULATED:
            return "drifted" if project.drifted else "undrifted"
        return project.population


class Report:
    """Per-arm rates with bounds, and the verdict.

    Attributes:
        config: The C15 settings.
    """

    def __init__(self, config: settings.Settings) -> None:
        """Binds the settings."""
        self.config = config

    def bounds(self, hits: int, trials: int) -> dict[str, Any]:
        """A count with its one-sided Clopper-Pearson bounds at `alpha`."""
        alpha = self.config.alpha
        return {
            "hits": hits,
            "n": trials,
            "rate": hits / trials if trials else None,
            "upper": acceptance.Ceiling(self.config.ceiling).limit(
                hits, trials, alpha
            )
            if trials
            else 1.0,
            "lower": acceptance.Floor(self.config.floor).limit(
                hits, trials, alpha
            ),
        }

    def arm(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """The rates of one arm's rows."""
        nulls = [r for r in rows if r["null"]]
        signals = [r for r in rows if r["population"] == projects.SIGNAL]
        secondaries = [r for r in rows if r["population"] == projects.SECONDARY]
        curve = collections.Counter(
            r["first_promotion"]
            for r in nulls
            if r["first_promotion"] is not None
        )
        populations = {}
        for name in sorted({r["population"] for r in nulls}):
            chosen = [r for r in nulls if r["population"] == name]
            populations[name] = self.bounds(
                sum(r["hit"] for r in chosen), len(chosen)
            )
        return {
            "false_promotion": self.bounds(
                sum(r["hit"] for r in nulls), len(nulls)
            ),
            "promotion_only": self.bounds(
                sum(r["promoted"] for r in nulls), len(nulls)
            ),
            "fwer": self.bounds(
                sum(r["familywise"] for r in nulls), len(nulls)
            ),
            "fdr": sum(r["fdp"] for r in nulls) / len(nulls) if nulls else None,
            "true_promotion": self.bounds(
                sum(r["promotions"] > 0 for r in signals), len(signals)
            ),
            "secondary_promotion": self.bounds(
                sum(r["promotions"] > 0 for r in secondaries), len(secondaries)
            ),
            "exhausted_share": (
                sum(r["budget_exhausted"] for r in rows) / len(rows)
                if rows
                else None
            ),
            "crashes": sum(r["crashes"] for r in rows),
            "kills": sum(r["kills"] for r in rows),
            "refusals": sum(r["refusals"] for r in rows),
            "recoveries": sum(r["recoveries"] for r in rows),
            "populations": populations,
            "first_promotion": {str(k): curve[k] for k in sorted(curve)},
        }

    def verdict(self, stats: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """The C15 verdict from the per-arm rates.

        Args:
            stats: `arm` output by arm name; an absent arm did not run.

        Returns:
            Each condition's pass and the verdict text.
        """
        alpha = self.config.alpha
        ceiling = acceptance.Ceiling(self.config.ceiling)
        floor = acceptance.Floor(self.config.floor)
        signal = acceptance.Floor(self.config.signal)

        def passes(rule: Any, arm: str, rate: str) -> bool:
            if arm not in stats:
                return False
            found = stats[arm][rate]
            return rule.passes(found["hits"], found["n"], alpha)

        conditions = {
            "conservation": "full" in stats
            and stats["full"]["recoveries"] <= self.config.recovered,
            "null": passes(ceiling, "full", "false_promotion"),
            "evalues": passes(floor, "plain", "promotion_only"),
            "shared": passes(floor, "single", "promotion_only"),
            "signal": passes(signal, "full", "true_promotion"),
        }
        texts = (
            ("conservation", "precondition failed"),
            ("null", "falsified"),
            ("evalues", "controls not shown to matter"),
            ("shared", "budget not shown to matter"),
            ("signal", "vacuous"),
        )
        failed = [text for name, text in texts if not conditions[name]]
        return {
            "conditions": conditions,
            "verdict": failed[0] if failed else "holds",
            "failures": failed,
            "secondary": self.secondary(stats),
        }

    def secondary(
        self, stats: dict[str, dict[str, Any]]
    ) -> dict[str, bool | None]:
        """Whether each comparator exceeds the budget, Holm over the two.

        c15.md, Decision rule, secondary (decides nothing): the floor of
        `ablation_promotion_min` per tool, the tool with more hits tested
        first at `alpha / 2`, the other at `alpha` only if the first
        passes.

        Returns:
            Tool name to its Holm decision; None for a tool that did not run.
        """
        floor = acceptance.Floor(self.config.floor)
        tools = [t for t in ("autogluon", "flaml") if t in stats]
        found: dict[str, bool | None] = {"autogluon": None, "flaml": None}
        ordered = sorted(
            tools, key=lambda t: -stats[t]["promotion_only"]["hits"]
        )
        level = self.config.alpha / 2
        going = True
        for tool in ordered:
            rate = stats[tool]["promotion_only"]
            found[tool] = going and floor.passes(rate["hits"], rate["n"], level)
            going = bool(found[tool])
            level = self.config.alpha
        return found
