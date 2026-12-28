"""The stability filter as the pre-registered second stage of a charter run.

`governed.Governance.govern` calls `Prefilter` after exploration and the
negative control and before `C` is opened. The stage re-runs the survivors
over the declared specification grid on the exploration set and, when the
charter's `Procedure.stability_filter` is true and the verdicts are allowed to
gate, withdraws the `fragile` survivors from the family tested on `C`.

Error control (see `confirm.STAGE_TWO_STATEMENT` and the "Second stage"
section of `scmle.assurance.ledger.confirm`). The stage reads the exploration
features and target and the charter, and nothing else; it is handed no `C`
and no `F`. Its verdict is therefore a function of `X`, the charter and the
seed. Under the assumption already made for confirmation, that the rows of `C`
are independent of those of `X`, withdrawing hypotheses on that basis leaves
the confirmation rule's guarantee over the remaining family at
``alpha_confirm``, spends no alpha, and cannot create a false discovery. It
can lose power: a true effect that is `fragile` is not tested. A `fragile`
verdict is a statement about the declared grid, not about truth.

When the verdicts may gate. The stability rule's operating characteristics
were measured for `stability.DEFAULT_RULE` only
(`scmle/certificates/f6_certificates.json`). The filter acts only if a
current passing certificate exists and the chartered thresholds equal that
rule; otherwise the request is recorded as not applied, with the reason, and
the verdicts stay warnings. Findings the estimator cannot assess
(multiclass targets, fewer than `MIN_SPECS` specifications, columns beyond
`MAX_FINDINGS`) are never withdrawn.

Diagnostics. Whether or not the filter is requested, the stage returns the
stability checks, the two overall shift checks and the per-column shift tests
as wealth-free ledger diagnostics. They describe `X` against a reference
sample and are uncertified for the per-column tests (descriptive).
"""

from collections.abc import Callable
from collections.abc import Sequence
import dataclasses
import logging

from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import ledger
from scmle.assurance.robustness import qualify
from scmle.assurance.robustness import shift
from scmle.assurance.robustness import stability
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

FILTER_ID = "f6-stability-filter"
FEATURE_SHIFT_ID = "f6-shift-feature"
MAX_FEATURE_ROWS = 200


@dataclasses.dataclass
class Prefilter:
    """The second stage handed to `governed.Governance.govern`.

    Attributes:
        compute: Runs the robustness stage for the given survivor columns on
            the exploration set (a closure over `X`; it must not read `C`).
        requested: The charter's `stability_filter`.
        rows: Number of exploration rows, for the diagnostics.
        seed: Charter seed.
        found: The robustness results, set when the stage has run.
        applied: Whether the filter was requested and allowed to gate.
        note: What the stage did, for the report.
    """

    compute: Callable[[tuple[str, ...]], qualify.Robustness]
    requested: bool
    rows: int
    seed: int
    found: qualify.Robustness | None = None
    applied: bool = False
    note: str = ""

    def shifts(self, result: shift.Shift) -> tuple[qualification.Check, ...]:
        """Per-column shift tests as checks (descriptive, never gating).

        Args:
            result: The shift result over the `rows` exploration rows.

        Returns:
            One check per column, at most `MAX_FEATURE_ROWS`, rejected ones
            first.
        """
        ordered = sorted(
            enumerate(result.features), key=lambda item: not item[1].rejected
        )
        return tuple(
            qualification.Check(
                identifier=f"{FEATURE_SHIFT_ID}:{row.column}",
                null=f"'{row.column}' has the same distribution "
                "in the exploration rows and the reference sample",
                statistic=row.statistic,
                p_value=row.p_value,
                interval=None,
                effect=row.effect,
                n=self.rows,
                decision=(
                    qualification.Decision.WARN
                    if row.rejected
                    else qualification.Decision.PASS
                ),
                subset=qualification.Subset.EXPLORATION,
                seeds=randomness.Stream(
                    seed=self.seed, component=FEATURE_SHIFT_ID, index=index
                ).path(),
                tier=qualification.Tier.UNVERIFIED,
            )
            for index, row in ordered[:MAX_FEATURE_ROWS]
        )

    def gather(
        self, found: qualify.Robustness
    ) -> tuple[tuple[str, qualification.Check], ...]:
        """Collects stability and shift results as ledger diagnostics.

        Only checks that read the exploration set are returned; the ledger
        refuses any other.

        Args:
            found: The robustness results.

        Returns:
            (source, check) pairs: the per-finding stability checks, the
            classifier and kernel shift checks that exist, then the
            per-column shift checks, restricted to those whose set is the
            exploration set.
        """
        out: list[tuple[str, qualification.Check]] = [
            (stability.DETECTOR_ID, finding.check)
            for finding in found.findings
            if finding.check is not None
        ]
        for name, check in (
            (shift.C2ST_ID, found.shift.c2st),
            (shift.MMD_ID, found.shift.mmd),
        ):
            if check is not None:
                out.append((name, check))
        out.extend(
            (FEATURE_SHIFT_ID, check) for check in self.shifts(found.shift)
        )
        return tuple(
            (source, check)
            for source, check in out
            if check.subset is qualification.Subset.EXPLORATION
        )

    def __call__(
        self, survivors: Sequence[ledger.Hypothesis]
    ) -> confirm.Withdrawal:
        """Assesses the survivors on `X` and withdraws the fragile ones.

        Sets `found`, `applied` and `note` as a side effect.

        Args:
            survivors: The frozen survivors; those without a feature column
                are not assessed.

        Returns:
            The withdrawal. Its reasons name each fragile survivor (by
            hypothesis id) only when the filter is applied, and are empty
            otherwise. It also carries the rule record and the diagnostics,
            and is accounted only when the filter was requested.
        """
        columns = tuple(h.spec.column for h in survivors if h.spec.column)
        found = self.compute(columns)
        self.found = found
        gating = found.gate is certificates.Authority.GATING
        self.applied = self.requested and gating
        fragile = set(found.fragile)
        reasons: dict[str, str] = {}
        if self.applied:
            by_name = {f.name: f for f in found.findings}
            for hypothesis in survivors:
                name = hypothesis.spec.column
                if name in fragile:
                    reasons[hypothesis.identifier] = (
                        f"fragile across the declared grid: "
                        f"{by_name[name].reason}"
                    )
        if not self.requested:
            self.note = (
                "not applied: the charter does not ask for fragile survivors "
                "to be withdrawn"
            )
        elif not gating:
            self.note = (
                "requested but not applied: the stability rule has no "
                "current passing certificate for these thresholds, so "
                "fragile verdicts are warnings"
                + (
                    f" ({found.note or found.store_note})"
                    if (found.note or found.store_note)
                    else ""
                )
            )
        else:
            logger.info(
                "stability filter withdrew %d of %d survivors",
                len(reasons),
                len(survivors),
            )
            self.note = (
                f"applied before C was opened: {len(reasons)} of "
                f"{len(survivors)} survivors withdrawn as fragile; the "
                "verdicts read the exploration set only"
            )
        record = {
            "name": FILTER_ID,
            "requested": self.requested,
            "applied": self.applied,
            "gate": found.gate.value,
            "thresholds": found.rule.encode(),
            "assessed": [f.name for f in found.findings],
            "fragile": sorted(fragile),
            "note": self.note,
        }
        return confirm.Withdrawal(
            reasons=reasons,
            rule=record,
            diagnostics=self.gather(found),
            accounted=self.requested,
        )
