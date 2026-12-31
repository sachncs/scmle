"""The assurance section: the holistic suite, its opt-ins, gates and opt-outs.

The default holistic suite (plan/research/ml_testing.md section 3.1) runs in
every project, so the section is on by default. `extended` opts into the
costly groups of section 3.3, each with its own time budget; `gates` holds
the variables of the default release gates of section 3.2; `optout` names
the gates the user opts out of, each with the reason recorded in the card
and the coverage matrix; `budget` is the default suite's share of the run
budget. Unknown keys and unknown gate names are refused.
"""

import logging
import math
from typing import ClassVar

import pydantic

from scmle.contracts import errors
from scmle.contracts.tasks import sections

logger = logging.getLogger(__name__)

GATES = frozenset(
    {
        "baseline",
        "calibration",
        "card",
        "corruption",
        "coverage",
        "differential",
        "explanations",
        "fairness",
        "identifiers",
        "intervals",
        "leakage",
        "performance",
        "privacy",
    }
)
"""The gate names an opt-out may name; mirrors the registry of
`scmle.evaluation.holistic.bars.Gate` (one gate per row of section 3.2),
which this layer cannot import."""

SHARE = 0.20
"""Default share the default suite may spend of the seconds it divides with
the search: the time budget less preparation, the search's first honest
trial and the other post-training reserve (`scmle.runtime.budget.HOLISTIC`).
Derivation: section 4.3 counts 2-3 extra fits (A2 references, G6 quantile,
C30 proxy) plus prediction passes for the default suite, beside roughly 12
fits of a search (2 leaders x 6 configurations, `sections.Search`), so
about 3 / 15 = 0.20 of the seconds search and suite share; past it the
suite reports `truncated` or `skipped`, never a silent omission (decision
L6)."""


class Extended(sections.Section):
    """The opt-in groups of section 3.3, each with a time budget.

    A group is off when its budget is None; a positive budget in seconds
    opts it in, and a test cut short by its budget reports `truncated` or
    `skipped(budget)` (decision L6).

    Attributes:
        evasion: Evasion and certification, D0-D16, D18, D19 (needs the
            `art` extra).
        poisoning: Poisoning and extraction, E1-E5, F1-F2.
        privacy: Strong privacy over the shared reference pool, G2-G5,
            G7-G11, G13-G18.
        fairness: Advanced fairness, C6-C9, C11-C13, C16, C17, C20-C26 and
            mitigations CM2, CM4, CM5, CM8-CM11, CM13.
        explanations: Explanation robustness, H4-H6, H8, H10-H14, H16, H18,
            H22, H24, H25, H27, H28.
        shift: Shift and stress, I3, I4, I5, I7, I12, J5.
        labels: Labels and slices, K3, K4, L3.
        comparison: Comparison and benchmarks, A4, M2, M5.
    """

    closed: ClassVar[bool] = True

    evasion: float | None = pydantic.Field(default=None, gt=0)
    poisoning: float | None = pydantic.Field(default=None, gt=0)
    privacy: float | None = pydantic.Field(default=None, gt=0)
    fairness: float | None = pydantic.Field(default=None, gt=0)
    explanations: float | None = pydantic.Field(default=None, gt=0)
    shift: float | None = pydantic.Field(default=None, gt=0)
    labels: float | None = pydantic.Field(default=None, gt=0)
    comparison: float | None = pydantic.Field(default=None, gt=0)

    def chosen(self) -> dict[str, float]:
        """Returns the groups opted into, with their budgets.

        Returns:
            Group name to its budget in seconds, for every group whose
            budget is set.
        """
        return {
            name: budget
            for name, budget in self.model_dump().items()
            if budget is not None
        }


class Gates(sections.Section):
    """The variables of the default release gates (section 3.2).

    Attributes:
        floor: Bound the held-out metric's interval must clear (A1).
            Derivation: user-declared, so there is no default; None leaves
            the performance gate exempt.
        margin: Bar the lower bound of the delta over the simple baseline
            must exceed (A2). Derivation: 0 (section 3.2), so any improvement
            the interval shows counts.
        alpha: Per-test size: J1's p-value is held to it, and J10 builds
            its group conformal regions at nominal coverage 1 - alpha and
            holds them to 1 - alpha - slack, probe and gate alike. The
            other probes' intervals are at the fixed `probe.LEVEL`, 0.95.
            Derivation: section 0, 0.05.
        ece: Bar on the lower bound of the ECE interval (J1). Derivation:
            0.02, the practical floor above the estimator's bias at
            n >= 1000 (per [178]).
        cover: Floor on marginal interval coverage (J9). Derivation: the C3
            floor, 0.93 (section 0).
        slack: Shortfall below nominal coverage tolerated for a declared
            group (J10). Derivation: 0.05 (section 3.2).
        fragile: Largest metric drop tolerated on a declared stressor (I6).
            Derivation: 0.10, the existing corruption tolerance.
        leak: Bar on the lower bound of the membership attack AUC (G1).
            Derivation: 0.60, a membership advantage of about 0.2 under
            equal-variance Gaussians, where Yeom's bound says the
            generalization gap is non-trivial.
        pii: Ceiling on the CP lower bound of a column's PII hit rate
            (G20). Derivation: 0.005465 (`probe.NOISE`), the midpoint
            between the measured clean false-hit bound 0.00093
            (`probe.CLEAN`) and the planted row rate 0.01 of section 2.7:
            a ceiling at the planted rate could never flag a unit whose
            rate is exactly that rate, since its lower bound lies below it.
        beta: One minus the confidence of the audited epsilon lower bound
            (G13, G14). Derivation: 0.05 (section 3.2).
    """

    closed: ClassVar[bool] = True

    floor: float | None = None
    margin: float = 0.0
    alpha: float = pydantic.Field(default=0.05, gt=0.0, lt=1.0)
    ece: float = pydantic.Field(default=0.02, ge=0.0, lt=1.0)
    cover: float = pydantic.Field(default=0.93, gt=0.0, le=1.0)
    slack: float = pydantic.Field(default=0.05, ge=0.0, lt=1.0)
    fragile: float = pydantic.Field(default=0.10, gt=0.0, le=1.0)
    leak: float = pydantic.Field(default=0.60, gt=0.5, le=1.0)
    pii: float = pydantic.Field(default=0.005465, ge=0.0, lt=1.0)
    beta: float = pydantic.Field(default=0.05, gt=0.0, lt=1.0)

    @pydantic.field_validator("floor", "margin")
    @classmethod
    def finite(cls, value: float | None) -> float | None:
        """Checks that a declared bound is a finite number.

        Args:
            value: The declared bound, or None.

        Returns:
            The value unchanged.

        Raises:
            InputError: If it is infinite or not a number.
        """
        if value is not None and not math.isfinite(value):
            logger.debug("refused a gate bound that is not finite")
            raise errors.InputError("a gate bound must be a finite number")
        return value


class Assurance(sections.Section):
    """The holistic suite, its opt-ins, gate variables and opt-outs.

    Attributes:
        extended: The opt-in groups of section 3.3 and their budgets.
        gates: The variables of the default release gates.
        optout: Gate name to the reason the user opts out of it; the
            gate is still examined and its outcome recorded beside the
            opt-out, but it does not block release.
        budget: The default suite's share of the seconds it divides with
            the search (`SHARE`).
    """

    closed: ClassVar[bool] = True

    extended: Extended = pydantic.Field(default_factory=Extended)
    gates: Gates = pydantic.Field(default_factory=Gates)
    optout: dict[str, str] = pydantic.Field(default_factory=dict)
    budget: float = pydantic.Field(default=SHARE, gt=0.0, lt=1.0)

    @pydantic.field_validator("optout")
    @classmethod
    def excused(cls, value: dict[str, str]) -> dict[str, str]:
        """Checks that every opt-out names a known gate and gives a reason.

        Args:
            value: Gate name to the declared reason.

        Returns:
            The opt-outs with each reason stripped of surrounding space.

        Raises:
            InputError: If a gate name is unknown or a reason is blank.
        """
        unknown = sorted(set(value) - GATES)
        if unknown:
            logger.debug("refused opt-out of unknown gates %s", unknown)
            raise errors.InputError(
                f"assurance.optout names unknown gates {unknown}; "
                f"known: {sorted(GATES)}"
            )
        blank = sorted(
            name for name, reason in value.items() if not reason.strip()
        )
        if blank:
            logger.debug("refused opt-outs without a reason %s", blank)
            raise errors.InputError(
                "assurance.optout needs a reason for each gate; none for "
                f"{blank}"
            )
        return {name: reason.strip() for name, reason in value.items()}
