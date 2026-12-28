"""The results of every leakage test on one feature and on a table."""

from collections.abc import Hashable
from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any
from typing import Self

import pandas

from scmle.assurance.admissibility.leakage.conditional import Conditional
from scmle.assurance.admissibility.leakage.missingness import Missingness
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.skill import Skill
from scmle.assurance.detectors import certificates
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """All leakage tests for one feature.

    Attributes:
        feature: Feature name.
        skill: Skill test.
        conditional: Conditional test, run for suspects.
        missingness: Missingness test, when the feature has gaps.
        suspect: Either the skill or the missingness test called it one.
        escalated: A suspect that also keeps its signal given the others.
    """

    feature: str
    skill: Skill
    conditional: Conditional | None
    missingness: Missingness | None
    suspect: bool
    escalated: bool

    @property
    def checks(self) -> tuple[qualification.Check, ...]:
        """Every ledger record of this feature."""
        parts = (self.skill, self.conditional, self.missingness)
        return tuple(p.check for p in parts if p is not None)

    @classmethod
    def assess(
        cls,
        feature: pandas.Series,
        others: pandas.DataFrame,
        target: pandas.Series,
        task: str,
        cfg: Config,
        groups: pandas.Series | None = None,
        block: int | None = None,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        subset: qualification.Subset = qualification.Subset.EXPLORATION,
    ) -> Self:
        """Runs the skill, missingness and (for suspects) conditional tests.

        Args:
            feature: The feature.
            others: The other admitted features.
            target: The outcome.
            task: `classification` or `regression`.
            cfg: Settings.
            groups: Group label per row.
            block: Consecutive rows per time block.
            gate: Whether the detector has a current certificate.
            subset: Set the rows belong to.

        Returns:
            The assessment. A feature is a suspect when its skill test or
            its missingness test says so, and is escalated when the
            conditional test, run for suspects only, finds it keeps its
            signal.
        """
        skill = Skill.probe(
            feature, target, task, cfg, groups, block, gate, subset
        )
        gaps = Missingness.test(feature, target, task, cfg, gate, subset)
        suspect = skill.suspect or (gaps is not None and gaps.suspect)
        conditional = (
            Conditional.condition(
                feature, others, target, task, cfg, groups, block, subset
            )
            if suspect
            else None
        )
        escalated = conditional is not None and conditional.signal and suspect
        return cls(
            feature=str(feature.name),
            skill=skill,
            conditional=conditional,
            missingness=gaps,
            suspect=suspect,
            escalated=escalated,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Assessments:
    """Leakage tests for many features, reported as suspicions only.

    Attributes:
        assessments: One per feature, in the order given.
        gate: Whether decisions were allowed to quarantine.
    """

    assessments: tuple[Assessment, ...]
    gate: certificates.Authority

    @property
    def suspects(self) -> dict[str, bool]:
        """Suspicion per feature."""
        return {a.feature: a.suspect for a in self.assessments}

    @property
    def checks(self) -> tuple[qualification.Check, ...]:
        """Every ledger record."""
        return tuple(c for a in self.assessments for c in a.checks)

    @classmethod
    def scan(
        cls,
        frame: pandas.DataFrame,
        target: str,
        task: str,
        cfg: Config,
        features: Sequence[Hashable] | None = None,
        groups: pandas.Series | None = None,
        block: int | None = None,
        gate: certificates.Authority = certificates.Authority.DESCRIPTIVE,
        subset: qualification.Subset = qualification.Subset.EXPLORATION,
    ) -> Self:
        """Tests every feature of the exploration set for leakage suspicion.

        Args:
            frame: Exploration-set data including the target.
            target: Name of the target column.
            task: `classification` or `regression`.
            cfg: Settings.
            features: Columns to test; defaults to all but the target.
            groups: Group label per row.
            block: Consecutive rows per time block.
            gate: Whether the detector has a current certificate.
            subset: Set the rows belong to.

        Returns:
            The report, with one assessment per tested feature in the order
            given, recording `gate` as passed (see `Config.adjudicate` for
            deriving it from the certificates).

        Raises:
            ValueError: If `features` names a column that is missing or is
                the target, or a test rejects its inputs.
        """
        names = [c for c in frame.columns if c != target]
        chosen = names if features is None else list(features)
        unknown = [c for c in chosen if c not in names]
        if unknown:
            logger.debug("refused %d unknown feature column(s)", len(unknown))
            raise errors.InputError(f"not feature columns: {unknown}")
        outcomes = frame[target]
        assessments = tuple(
            Assessment.assess(
                frame[name],
                frame[[c for c in chosen if c != name]],
                outcomes,
                task,
                cfg,
                groups,
                block,
                gate,
                subset,
            )
            for name in chosen
        )
        logger.info(
            "leakage scan of %d feature(s), gate %s", len(chosen), gate.value
        )
        return cls(assessments=assessments, gate=gate)

    def encode(self) -> dict[str, Any]:
        """Converts the report to a JSON-ready document.

        A suspicion is not a finding, and the document says so.

        Returns:
            A dict with a note, the gate value and, per feature, the
            suspect, escalated and low-power flags, the skill, its lower
            bound (None when not finite) and p-value, the conditional and
            missingness p-values and the missingness Cramer's V (each None
            when that test did not run).
        """
        return {
            "note": "statistical suspicion only; not proof of leakage",
            "gate": self.gate.value,
            "features": [
                {
                    "feature": a.feature,
                    "suspect": a.suspect,
                    "escalated": a.escalated,
                    "skill": a.skill.skill,
                    "skill_lower_bound": (
                        a.skill.floor if math.isfinite(a.skill.floor) else None
                    ),
                    "skill_p_value": a.skill.p_value,
                    "low_power": a.skill.power,
                    "conditional_p_value": None
                    if a.conditional is None
                    else a.conditional.p_value,
                    "missingness_p_value": None
                    if a.missingness is None
                    else a.missingness.p_value,
                    "missingness_cramers_v": None
                    if a.missingness is None
                    else a.missingness.association,
                }
                for a in self.assessments
            ],
        }
