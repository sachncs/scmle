"""Findings and reports of the screen, and the refusals it can return."""

from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import logging
import math
from typing import Any

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen.fitting import Bootstrap
from scmle.assurance.admissibility.screen.fitting import Strata
from scmle.assurance.admissibility.screen.hypotheses import Skill
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.permutation import Permutations
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES
from scmle.assurance.admissibility.screen.settings import Budget
from scmle.assurance.admissibility.screen.settings import DATED
from scmle.assurance.admissibility.screen.settings import DECLARED
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.admissibility.screen.settings import WORDS
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import multiplicity
import scmle.assurance.ledger.budget
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """The screen's result for one column and one mechanism.

    Attributes:
        feature: Column name.
        mechanism: `skill` (cross-fitted AUC or R^2), `missingness`
            (Cramer's V) or `record_purity` (share of the commonest class
            among recorded values).
        statistic: Observed effect size; NaN when it was not computed
            because `cap` bounds it at or below its ceiling.
        p_value: Permutation (or analytic) p-value. When `complete` is False
            the run stopped early and this is the estimate from the
            permutations drawn so far, which lies above the largest
            threshold; it is 1 when no permutation was drawn because the
            observed statistic is not above the ceiling (`Pending.sift`).
        adjusted_p: Benjamini-Yekutieli adjusted p-value (1.0 when stopped
            early or never drawn).
        significant: Rejected by the Benjamini-Yekutieli step.
        lower: One-sided lower confidence bound of the effect size,
            computed for significant columns only.
        suspect: Significant and the bound exceeds the ceiling.
        complete: Whether all permutations were drawn.
        gate: Whether this suspicion may block: `gating` in a run's screen
            (`Vetting.vet`), `descriptive` when the caller gave no gates.
        cap: For a skill that was not fitted, the exact upper bound of any
            fitted skill set by the column's ties (`outcome.Problem.reach`), at
            or below the ceiling; None when the statistic was computed. It is a
            bound, not an observed effect, so `statistic` is NaN then.
    """

    feature: str
    mechanism: str
    statistic: float
    p_value: float
    adjusted_p: float
    significant: bool
    lower: float | None
    suspect: bool
    complete: bool
    gate: certificates.Authority
    cap: float | None = None

    @property
    def blocking(self) -> bool:
        """Whether this suspicion may stop a run (certified mechanism)."""
        return self.suspect and self.gate is certificates.Authority.GATING

    def describe(self, ceiling: float) -> str:
        """Writes one sentence for a profile: what was found, how to read it.

        Args:
            ceiling: The ceiling the lower bound exceeded.

        Returns:
            A sentence naming the column, the mechanism, the statistic,
            the bound, both p-values and whether the mechanism is certified,
            and stating that it is a suspicion and not proof.
        """
        what = WORDS[self.mechanism]
        if self.mechanism == DATED:
            return (
                f"feature '{self.feature}' is dated after the declared "
                f"prediction time: {what} {self.statistic:.3f} (the honest "
                f"share is {ceiling:.0f}; certified, may block). Its values "
                "were not known when the prediction is made; declare it "
                "unavailable at prediction (a date scheduled in advance, such "
                "as a due date, reads the same: give it as a lead time)"
            )
        if self.mechanism == DECLARED:
            return (
                f"feature '{self.feature}' is {what}: it cannot be read when "
                "the prediction is made (certified by the declaration, may "
                "block); exclude it (unavailable_at_prediction) or correct "
                "the declaration"
            )
        bound = "n/a" if self.lower is None else f"{self.lower:.3f}"
        status = (
            "certified, may block"
            if self.blocking
            else "uncertified mechanism: warning only"
        )
        return (
            f"feature '{self.feature}' is a leakage suspect: {what} "
            f"{self.statistic:.3f} (lower bound {bound} above the ceiling "
            f"{ceiling:.2f}; permutation p={self.p_value:.2g}, "
            f"Benjamini-Yekutieli adjusted p={self.adjusted_p:.2g}; "
            f"{status}). This is a suspicion, not proof: a strong legitimate "
            "predictor looks the same without provenance; review before "
            "trusting"
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Screen:
    """Result of the leakage screen over all candidate columns.

    Attributes:
        findings: One per tested column and mechanism.
        rows: Rows used.
        family: Number of hypotheses adjusted together.
        permutations: Permutations planned per hypothesis (0 if none were
            run); a hypothesis that stopped early drew fewer.
        alpha: Level of the Benjamini-Yekutieli step.
        gates: Gate status per mechanism.
        ceilings: Pre-registered ceilings by mechanism.
        notes: Plain statements of what was not done.
        unchecked: Columns the screen declined to test; they are unchecked,
            not clean.
        rationale: Why they were declined, for the warning.
        probe: Leak type to whether its plant was found on these rows; empty
            when no probe ran.
        seconds: The predicted seconds of the scan (`planning.Account.reckon`),
            what it takes of a time budget's share; 0 when it drew nothing.
    """

    findings: tuple[Finding, ...]
    rows: int
    family: int
    permutations: int
    alpha: float
    gates: Mapping[str, certificates.Authority]
    ceilings: Mapping[str, float]
    notes: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()
    rationale: str = ""
    probe: Mapping[str, bool] = dataclasses.field(default_factory=dict)
    seconds: float = 0.0

    @property
    def warning(self) -> str:
        """The loud statement of an incomplete screen, or an empty string."""
        if not self.unchecked:
            return ""
        return (
            f"leakage screen NOT RUN for {len(self.unchecked)} columns "
            f"({self.rationale}): these columns are unchecked, not "
            f"clean; {self.remedy}"
        )

    @property
    def remedy(self) -> str:
        """What would let the screen run, given why it did not."""
        if "too few rows" in self.rationale:
            return "add rows, or attest the columns"
        if self.rationale.startswith("screen not run"):
            return "fix the target or the columns, or attest them"
        return "raise --budget or screen fewer columns"

    @property
    def suspects(self) -> tuple[Finding, ...]:
        """Suspects, certified or not."""
        return tuple(f for f in self.findings if f.suspect)

    @property
    def blocking(self) -> tuple[Finding, ...]:
        """Suspects whose mechanism may block a run."""
        return tuple(f for f in self.findings if f.blocking)

    def follow(self, then: Callable[[Problem], "Screen"]) -> "Screen":
        """Answers a scan that was refused with this report.

        `outcome.Problem.follow` answers the same call for a scan whose
        outcome could be encoded, so the caller of `Refusal.pose` need not
        tell the two apart.

        Args:
            then: The rest of the scan; not called.

        Returns:
            This report.
        """
        del then
        return self

    def sentences(self) -> tuple[str, ...]:
        """Writes one sentence per suspect.

        Returns:
            The `describe` sentence of every suspect, in finding order.
        """
        return tuple(
            f.describe(self.ceilings[f.mechanism]) for f in self.suspects
        )

    def encode(self) -> dict[str, Any]:
        """Converts the report to a JSON-ready document.

        A suspicion is not a finding, and the document says so.

        Returns:
            A dict with a note, the rule, level, rows, family size,
            permutations, gates, ceilings, notes, unchecked columns,
            warning, suspect and blocking column names (each once, though
            a column may be suspect by several mechanisms), and the findings
            that are significant or suspect (an infinite lower bound is
            written as None).
        """
        return {
            "note": "statistical suspicion only; not proof of leakage",
            "rule": "benjamini-yekutieli",
            "alpha": self.alpha,
            "rows": self.rows,
            "family": self.family,
            "permutations": self.permutations,
            "gates": {k: v.value for k, v in self.gates.items()},
            "probe": dict(self.probe),
            "ceilings": dict(self.ceilings),
            "notes": list(self.notes),
            "unchecked": list(self.unchecked),
            "warning": self.warning,
            "suspects": list(dict.fromkeys(f.feature for f in self.suspects)),
            "blocking": list(dict.fromkeys(f.feature for f in self.blocking)),
            "findings": [
                {
                    "feature": f.feature,
                    "mechanism": f.mechanism,
                    "statistic": (
                        f.statistic if math.isfinite(f.statistic) else None
                    ),
                    "p_value": f.p_value,
                    "adjusted_p": f.adjusted_p,
                    "significant": f.significant,
                    "lower_bound": (
                        f.lower
                        if f.lower is not None and math.isfinite(f.lower)
                        else None
                    ),
                    "suspect": f.suspect,
                    "complete": f.complete,
                }
                for f in self.findings
                if f.significant or f.suspect
            ],
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Refusal:
    """The reports of a screen that tested nothing, with the reason.

    Attributes:
        cfg: Settings (`alpha` and the ceilings are recorded).
        gates: Gate status per mechanism.
    """

    cfg: leakage.Config
    gates: Mapping[str, certificates.Authority]

    def pose(
        self,
        frame: pandas.DataFrame,
        target: str,
        task: str,
        groups: numpy.ndarray | None,
        block: int | None,
        names: Sequence[Hashable],
    ) -> Problem | Screen:
        """Encodes the outcome of a scan, or says why it cannot be screened.

        Args:
            frame: The chosen rows, including the target.
            target: Target column.
            task: `classification` or `regression`.
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.
            names: Candidate columns, unchecked when the scan cannot run.

        Returns:
            The encoded outcome; a report that tested nothing (`abstain`) for
            an invalid outcome or too few rows of a class. Both answer
            `follow`, which goes on with the scan only for the outcome.
        """
        rows = len(frame)
        try:
            problem = Problem.form(frame[target], task, self.cfg, groups, block)
        except ValueError as error:
            # handled: returned as a refusal with the error text
            return self.abstain(rows, f"screen not run: {error}", names)
        if not problem.enough(problem.y):
            return self.abstain(
                rows, "screen not run: too few rows of a class", names
            )
        return problem

    def abstain(
        self, rows: int, note: str, names: Sequence[Hashable] = ()
    ) -> Screen:
        """Builds a report that tested nothing, and says why.

        The candidate columns are listed as unchecked, never as clean, so a
        screen that did not run is surfaced and `block` refuses it (ERR-2).

        Args:
            rows: Rows the screen saw.
            note: Why nothing was tested.
            names: The candidate columns that went untested.

        Returns:
            A report with no findings, a family of 0, `note` as its only note,
            and `names` as its unchecked columns with `note` as the reason.
        """
        logger.debug("screen abstains on %d rows", rows)
        return Screen(
            findings=(),
            rows=rows,
            family=0,
            permutations=0,
            alpha=self.cfg.alpha,
            gates=self.gates,
            ceilings=Pending.caps(self.cfg),
            notes=(note,),
            unchecked=tuple(str(n) for n in names),
            rationale=note,
        )

    def halt(
        self,
        rows: int,
        family: int,
        note: str,
        declined: tuple[str, ...],
        limit: str,
    ) -> Screen:
        """Builds the report of a screen that exceeded a limit.

        Args:
            rows: Rows the screen saw.
            family: Number of hypotheses that were to be adjusted together.
            note: Why the screen stopped.
            declined: The candidate columns that were not checked.
            limit: Name of the limit that was exceeded.

        Returns:
            A report with no findings, no permutations, and `note` as its only
            note.
        """
        logger.info(
            "screen declined (%s): %d columns unchecked", limit, len(declined)
        )
        return Screen(
            findings=(),
            rows=rows,
            family=family,
            permutations=0,
            alpha=self.cfg.alpha,
            gates=self.gates,
            ceilings=Pending.caps(self.cfg),
            notes=(note,),
            unchecked=declined,
            rationale=limit,
        )

    def exceed(
        self,
        size: tuple[int, int, int],
        limit: int,
        declined: tuple[str, ...],
    ) -> Screen:
        """Builds the report of a screen that needs too many permutations.

        Args:
            size: Rows the screen saw, hypotheses to adjust together, and the
                permutations they need.
            limit: The most permutations allowed (`MAX_PERMUTATIONS`).
            declined: The candidate columns that were not checked.

        Returns:
            A report with no findings that says the limit was exceeded.
        """
        n, family, total = size
        return self.halt(
            n,
            family,
            (
                f"{family} hypotheses need {total} permutations to resolve "
                f"the Benjamini-Yekutieli threshold; the limit is "
                f"{limit}. Nothing was flagged (power, not size, "
                "is lost): screen fewer columns"
            ),
            declined,
            "permutation limit",
        )

    def throttle(
        self,
        size: tuple[int, int, int],
        pending: list[Pending],
        problem: Problem,
        declined: tuple[str, ...],
        declared: float | None,
    ) -> Screen | None:
        """Refuses a scan whose cross-fitted fits exceed the budget's cap.

        Args:
            size: Rows the screen saw, hypotheses to adjust together, and the
                permutations each needs.
            pending: The hypotheses.
            problem: The encoded outcome.
            declined: The candidate columns that would not be checked.
            declared: Declared time budget in seconds, or None for no cap.

        Returns:
            A report with no findings that names the work limit, or None when
            the work fits under `Budget.allowance`.
        """
        n, family, total = size
        skill = sum(
            1
            for h in pending
            if h.mechanism == SKILL and h.statistic is not None and h.active
        )
        ways = problem.classes if problem.classes > BINARY_CLASSES else 1
        work = total * skill * ways
        cap = Budget(seconds=declared).allowance()
        if cap is None or work <= cap:
            return None
        return self.halt(
            n,
            family,
            (
                f"{family} hypotheses over {max(problem.classes, 1)} classes "
                f"need about {work} cross-fitted fits ({total} permutations "
                f"for {skill} columns); the limit is {cap}. "
                "Nothing was flagged (power, not size, is lost): screen "
                "fewer columns"
            ),
            declined,
            f"work limit for a {declared:g} s time budget",
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """The chosen rows of a scan, whose hypotheses are bounded and judged.

    Attributes:
        problem: The encoded outcome with its folds.
        frame: The chosen rows.
        classes: Class code of the binned outcome per row, and rows per
            class (`tally`).
        cfg: Settings.
        groups: Group label per row, or None.
        apart: Columns left out of every other column's rest.
    """

    problem: Problem
    frame: pandas.DataFrame
    classes: tuple[numpy.ndarray, numpy.ndarray]
    cfg: leakage.Config
    groups: numpy.ndarray | None
    apart: Sequence[Hashable] = ()

    def permute(
        self,
        pending: list[Pending],
        permutations: Permutations,
        total: int,
        block: int | None,
    ) -> None:
        """Draws the permutations of every pending hypothesis, in place.

        Args:
            pending: The hypotheses; each records its permutation counts.
            permutations: The permutation scheme at the family's level.
            total: Permutations to draw.
            block: Consecutive rows per time block, or None.
        """
        strata = Strata.assign(len(self.frame), self.groups, block)
        y, codes, seed = self.problem.y, self.classes[0], self.cfg.seed
        permutations.draw(pending, y, codes, strata, total, seed)

    @staticmethod
    def tally(
        outcome: pandas.Series, task: str
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Codes the binned outcome by class and counts the rows of each.

        Args:
            outcome: The target column of the chosen rows.
            task: `classification` or `regression` (binned by quartile).

        Returns:
            The class code per row and the rows per class.
        """
        classes = leakage.Target.named(task).bucket(outcome)
        codes = pandas.factorize(classes, sort=True)[0].astype("int64")
        return codes, numpy.bincount(codes).astype("float64")

    def conclude(
        self,
        pending: list[Pending],
        plan: tuple[int, Fraction],
        gates: Mapping[str, certificates.Authority],
    ) -> list[Finding]:
        """Adjusts the drawn p-values together and bounds the significant ones.

        A significant hypothesis is a suspect when its bound passes its ceiling;
        a skill hypothesis must also outrun the other columns (`Skill.rival`):
        the lower confidence bound of its paired skill difference over theirs
        (`Problem.margin`) must be at least zero, so a tie counts.

        Args:
            pending: The hypotheses, after their permutations were drawn.
            plan: Permutations planned per hypothesis, and the exact level of
                the Benjamini-Yekutieli step.
            gates: Gate status per mechanism.

        Returns:
            One finding per hypothesis of the family (`hypotheses.members`),
            in order; one out of it serves only the rest of a skill
            hypothesis's table (`Skill.rival`). A hypothesis that stopped
            early keeps its estimated p-value and an adjusted p-value of 1. A
            capped skill (`Pending.capped`) reports its tie bound as `cap` and
            a NaN statistic, since nothing was fitted.
        """
        total, alpha = plan
        family = Pending.members(pending)
        ps = [
            h.p_value
            if h.p_value is not None
            else (h.exceed + 1) / (h.drawn + 1)
            for h in family
        ]
        complete = [h.statistic is None or h.drawn == total for h in family]
        used = [
            p if done else 1.0 for p, done in zip(ps, complete, strict=True)
        ]
        adjustment = multiplicity.Adjustment.compute(
            used, scmle.assurance.ledger.budget.Correction.BY, alpha
        )
        findings = []
        for k, h in enumerate(family):
            significant = adjustment.rejected[k]
            bound: float | None = None
            suspect = False
            if significant:
                bound, suspect = self.weigh(h, pending)
            findings.append(
                Finding(
                    feature=h.feature,
                    mechanism=h.mechanism,
                    statistic=math.nan if h.capped else h.observed,
                    p_value=ps[k],
                    adjusted_p=adjustment.adjusted[k] if complete[k] else 1.0,
                    significant=significant,
                    lower=bound,
                    suspect=suspect,
                    complete=complete[k],
                    gate=gates[h.mechanism],
                    cap=h.observed if h.capped else None,
                )
            )
        return findings

    def weigh(
        self, h: Pending, pending: Sequence[Pending]
    ) -> tuple[float, bool]:
        """Bounds one hypothesis and says whether it can be a suspect.

        Neither the bound nor a skill hypothesis's margin over the rest of its
        table reads a permutation, so the answer is the same before and after
        the permutations; `conclude` asks it of a significant hypothesis.

        Args:
            h: The hypothesis.
            pending: The hypotheses of the family.

        Returns:
            The lower bound of its effect, and whether the bound passes its
            ceiling and, for skill, the column outruns the rest
            (`Problem.margin` at least zero).
        """
        cfg, problem, frame = self.cfg, self.problem, self.frame
        codes, totals = self.classes
        bound = h.floor(problem, frame, codes, totals, cfg, self.groups)
        suspect = bound > Pending.caps(cfg)[h.mechanism]
        rest = None
        if suspect and h.mechanism == SKILL and h.data is not None:
            rest = Skill(problem=problem).rival(h, pending, self.apart)
        if rest is not None and h.data is not None:
            path = f"leakage.screen.margin.{h.feature}"
            rng = randomness.Stream(
                seed=cfg.seed, component=path, index=0
            ).spawn()
            mine = Skill(problem=problem).reading(h, h.data, frame)
            draws = Bootstrap(rows=len(problem.y), groups=self.groups)
            suspect = draws.margin(problem, mine, rest, cfg, rng) >= 0
        return bound, suspect

    def settle(self, pending: Sequence[Pending]) -> tuple[str, ...]:
        """Stops, before drawing, each hypothesis that cannot be a suspect.

        A scan over its time limit would be declined whole, every column left
        unchecked, though its cost may sit in hypotheses that cannot block: a
        strong column matched by the rest of its table (APSFailure, 29 columns
        above the skill ceiling, every one with company, asked for two million
        fits). `weigh` reads no permutation, so it answers before the draw as
        after it; a hypothesis it rules out is stopped, as `Pending.sift` stops
        one at or below its ceiling. Its p-value is then read as 1, which is
        valid (`p' >= p`), so the Benjamini-Yekutieli control holds and only
        power over the others can be lost. `Scanner.scan` asks it only of a scan
        that would otherwise be declined, so a scan within its limit is
        unchanged.

        Args:
            pending: The hypotheses of the family, after `Pending.sift`;
                changed in place.

        Returns:
            The features of the stopped hypotheses, in family order.
        """
        stopped = []
        for h in pending:
            if h.statistic is None or not h.active:
                continue
            if not self.weigh(h, pending)[1]:
                h.active = False
                stopped.append(h.feature)
        return tuple(stopped)

    @staticmethod
    def omit(pending: Sequence[Pending]) -> tuple[str, ...]:
        """States how many columns were left out of the family, and why.

        Args:
            pending: The hypotheses, with the designs out of the family.

        Returns:
            One note when a column's skill was left out (`pairing.peak`), none
            otherwise.
        """
        count = sum(1 for h in pending if h.outside and len(h.columns) == 1)
        if not count:
            return ()
        note = (
            f"{count} columns cannot pass the skill ceiling under any pairing "
            "with the target and raise no skill hypothesis; none of them can "
            "be a skill suspect"
        )
        return (note,)

    def faint(self) -> tuple[str, ...]:
        """States the low power of a scan on fewer rows than `minimum`.

        Returns:
            One note when the rows are below `minimum`, none otherwise.
        """
        rows = len(self.frame)
        if rows >= self.cfg.minimum:
            return ()
        note = (
            f"low power: {rows} rows, fewer than {self.cfg.minimum}; the probe "
            "states which planted leaks these rows hide"
        )
        return (note,)
