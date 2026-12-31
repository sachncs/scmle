"""The run's leakage screen, read per mechanism (K5, K6 and K7).

The leakage screen (`scmle.assurance.admissibility.screen`) runs once per
project, on the development rows, before anything is trained, and its
report is kept in the dataset profile (`contracts.data.Portrait.leakage`).
These probes never screen again: each reads the findings of the
mechanisms its catalogue id names and turns them into a verdict, with the
screen's own threshold.

- `Contamination` (K5): rows copied across the split (the `duplication`
  mechanism).
- `Target` (K6): single-feature leakage and as-of availability (the
  `skill`, `missingness`, `record_purity` and `echo` mechanisms, and the
  `dated` and `declared` readings of the declarations).
- `Preprocessing` (K7): a target statistic computed before the split (the
  `encoding` mechanism: a target mean over a few rows).

The screen decides a suspect by its own rule: a finding significant at the
Benjamini-Yekutieli level `alpha` whose lower confidence bound exceeds the
mechanism's ceiling. A suspect raised by a mechanism with a current,
passing certificate (`gating`) is certified, and the run would block on it
under `leakage_policy = "block"`; that is the failing side here. A suspect
of a mechanism without such a certificate is a suspicion the screen does
not decide, so the verdict is unassessable with that reason, as it is when
the screen left columns untested or missed a planted leak of the kind on
these rows. Only a screen that tested every column, found every planted
leak of the kind and raised no suspicion of the kind passes.

The mechanism and planted-defect names are the stored keys of the screen
report (`screen.settings.MECHANISM_DEFECTS`, `DATED_DEFECT`); the
evaluation layer may not import the assurance layer that defines them.
"""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any
from typing import ClassVar
from typing import Self

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The stored authority of a mechanism with a current, passing certificate.
GATING = "gating"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Screen:
    """The leakage screen report of the dataset profile, as read back.

    Attributes:
        alpha: The Benjamini-Yekutieli level of the screen.
        rule: The multiplicity rule (`benjamini-yekutieli`).
        family: Hypotheses in the screen's family.
        rows: Development rows screened.
        permutations: Permutations drawn.
        gates: Mechanism to its stored authority (`gating` or
            `descriptive`).
        ceilings: Mechanism to the ceiling a lower bound must exceed.
        probe: Planted defect to whether the screen found it on these rows.
        unchecked: Columns the screen declined to test.
        blocking: Columns with a certified suspicion.
        findings: The significant or suspect findings, as stored.
    """

    alpha: float | None
    rule: str
    family: int
    rows: int
    permutations: int
    gates: Mapping[str, str]
    ceilings: Mapping[str, float]
    probe: Mapping[str, bool]
    unchecked: tuple[str, ...]
    blocking: frozenset[str]
    findings: tuple[Mapping[str, Any], ...]

    @classmethod
    def read(cls, layout: Mapping[str, Any]) -> Self:
        """Reads the stored screen report (`screen.report.Screen.encode`).

        Args:
            layout: The `leakage` mapping of the dataset profile.

        Returns:
            The report.
        """
        alpha = layout.get("alpha")
        return cls(
            alpha=None if alpha is None else float(alpha),
            rule=str(layout.get("rule", "")),
            family=int(layout.get("family", 0)),
            rows=int(layout.get("rows", 0)),
            permutations=int(layout.get("permutations", 0)),
            gates={str(k): str(v) for k, v in layout.get("gates", {}).items()},
            ceilings={
                str(k): float(v) for k, v in layout.get("ceilings", {}).items()
            },
            probe={str(k): bool(v) for k, v in layout.get("probe", {}).items()},
            unchecked=tuple(str(c) for c in layout.get("unchecked", ())),
            blocking=frozenset(str(c) for c in layout.get("blocking", ())),
            findings=tuple(dict(f) for f in layout.get("findings", ())),
        )

    def mine(self, mechanisms: frozenset[str]) -> tuple[Mapping[str, Any], ...]:
        """The findings of some mechanisms.

        Args:
            mechanisms: The stored mechanism names.

        Returns:
            The findings whose mechanism is one of them, in stored order.
        """
        return tuple(
            f for f in self.findings if f.get("mechanism") in mechanisms
        )

    def certified(self, finding: Mapping[str, Any]) -> bool:
        """Whether a suspect finding is certified and may block a run.

        A reading of the declarations (`dated`, `declared`) has no
        statistical gate of its own in `gates`; the screen lists its column
        as blocking when the declaration decides it.

        Args:
            finding: A stored finding.

        Returns:
            True when the finding is a suspect, its column is blocking and
            its mechanism's authority (if stored) is `gating`.
        """
        return (
            bool(finding.get("suspect"))
            and str(finding.get("feature")) in self.blocking
            and self.gates.get(str(finding.get("mechanism")), GATING) == GATING
        )


class Screened(probe.Probe):
    """The intermediate base of the probes that read the leakage screen.

    It declares no ids. A subclass names its mechanisms and the planted
    defects the screen checks for them; `assess` reads the screen and
    `judge` rules on it.

    Attributes:
        mechanisms: The stored mechanism names the test reads.
        defects: The planted defects the screen checks on the run's rows
            for those mechanisms (`screen.settings.MECHANISM_DEFECTS`).
        bar: Ceiling on the count of certified suspects, 0. Derivation:
            the screen's own rule; a certified suspect is the leak the run
            blocks on under `leakage_policy = "block"` (section 3.2, the
            leakage gate: "as today").
    """

    axis = verdict.Axis.DATA
    cost = verdict.Cost.CHEAP
    citations = ("[31]",)
    passes = 0.0
    mechanisms: ClassVar[frozenset[str]]
    defects: ClassVar[frozenset[str]]
    bar: ClassVar[float] = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reads the screen of the dataset profile and rules on it.

        Args:
            inputs: The evaluation data, with the dataset profile.

        Returns:
            Unassessable without a profile or a screen report, else the
            ruling of `judge`.
        """
        if inputs.profile is None:
            return self.refuse(
                "no dataset profile reached the assessment, so the leakage "
                "screen's result is not known"
            )
        layout = inputs.profile.leakage
        if not layout:
            return self.refuse(
                "the leakage screen did not run on this project: the "
                "dataset profile holds no screen report"
            )
        return self.judge(Screen.read(layout))

    def judge(self, screen: Screen) -> verdict.Verdict:
        """Turns the screen's findings of the test's mechanisms into a verdict.

        Args:
            screen: The screen report.

        Returns:
            Fail when a certified suspect of the mechanisms exists;
            unassessable when an uncertified suspect exists, when columns
            went untested or when a planted leak of the kind was missed on
            these rows; else pass. The statistic is the count of certified
            suspects.
        """
        found = screen.mine(self.mechanisms)
        suspects = [f for f in found if f.get("suspect")]
        certified = [f for f in suspects if screen.certified(f)]
        count = float(len(certified))
        detail: dict[str, object] = {
            "alpha": screen.alpha,
            "rule": screen.rule,
            "family": screen.family,
            "rows": screen.rows,
            "permutations": screen.permutations,
            "mechanisms": sorted(self.mechanisms),
            "ceilings": {
                m: screen.ceilings[m]
                for m in sorted(self.mechanisms)
                if m in screen.ceilings
            },
            "significant": sum(bool(f.get("significant")) for f in found),
            "suspects": len(suspects),
            "certified": len(certified),
            "columns": sorted({str(f.get("feature")) for f in certified}),
            "unchecked": len(screen.unchecked),
        }
        threshold = verdict.Ceiling(name="suspects", value=self.bar)
        if threshold.breached(count, count):
            return self.issue(
                verdict.Status.FAIL,
                statistic=count,
                low=count,
                high=count,
                threshold=threshold,
                detail=detail,
            )
        reason = self.doubt(screen, len(suspects))
        if reason:
            return self.refuse(reason, detail)
        return self.issue(
            verdict.Status.PASS,
            statistic=count,
            low=count,
            high=count,
            threshold=threshold,
            detail=detail,
        )

    def doubt(self, screen: Screen, suspects: int) -> str:
        """Why the screen cannot clear the test's mechanisms, if it cannot.

        Args:
            screen: The screen report.
            suspects: Suspects of the mechanisms, none of them certified.

        Returns:
            The reason, or "" when the screen clears them.
        """
        if suspects:
            return (
                f"{suspects} suspicion(s) raised by a mechanism without a "
                "current certificate: suspicion only, which the screen "
                "does not decide"
            )
        if screen.unchecked:
            return (
                f"the screen left {len(screen.unchecked)} column(s) "
                "untested, so they are not shown clean"
            )
        missed = sorted(d for d in self.defects if screen.probe.get(d) is False)
        if missed:
            return (
                f"on these rows the screen did not find the planted "
                f"{', '.join(missed)}: a leak of that kind may remain "
                "undetected"
            )
        return ""


class Contamination(Screened):
    """K5: rows copied across the split, read from the leakage screen.

    The screen's `duplication` mechanism counts exact pairs of rows beyond
    what rows sampled from a population can hold (the Cauchy-Schwarz bound
    on their singletons and triples, ceiling 1), with its planted
    `leak_duplicates` check. Catalogue id K5, reference [31] of
    ml_testing.md.
    """

    name = "leakage_contamination"
    ids = ("K5",)
    mechanisms = frozenset({"duplication"})
    defects = frozenset({"leak_duplicates"})


class Target(Screened):
    """K6: single-feature target leakage and as-of availability.

    The screen's `skill` (a single feature's out-of-fold skill against a
    permutation null), `missingness` (gaps recorded for one outcome),
    `record_purity` (a rare record that names its outcome) and `echo` (a
    noisy copy of the target) mechanisms, and the `dated` (values after the
    declared prediction time) and `declared` (known only after the outcome)
    readings, with their planted checks. Catalogue id K6, reference [31]
    of ml_testing.md.
    """

    name = "leakage_target"
    ids = ("K6",)
    mechanisms = frozenset(
        {"skill", "missingness", "record_purity", "echo", "dated", "declared"}
    )
    defects = frozenset(
        {
            "leak_copy",
            "leak_threshold",
            "leak_missing_for_class",
            "leak_rare_record",
            "leak_noisy_copy",
            "leak_dated",
        }
    )


class Preprocessing(Screened):
    """K7: a target statistic computed before the split.

    The screen's `encoding` mechanism: a group-constant column that
    predicts its group's target mean more precisely than that mean's own
    sampling noise allows (precision ceiling 1) was computed from the
    outcomes, the signature of an encoding fitted before the split, with
    its planted `leak_target_mean` check. Whether the pipeline fits its own
    steps inside the folds is not read here: no stored check records it.
    Catalogue id K7, reference [31] of ml_testing.md.
    """

    name = "leakage_preprocessing"
    ids = ("K7",)
    mechanisms = frozenset({"encoding"})
    defects = frozenset({"leak_target_mean"})
