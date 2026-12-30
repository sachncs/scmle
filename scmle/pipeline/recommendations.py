"""User-facing recommendations derived from the dataset profile.

The planner decides which experiments to run; recommendations tell the
person what they might change about the data or the project specification.
They are advice, never automatic actions.
"""

import abc
import dataclasses
import inspect
import logging
from typing import Any
from typing import ClassVar

from scmle.contracts import data
from scmle.contracts import tasks

logger = logging.getLogger(__name__)

SMALL_DATA_ROWS = 500
MISSING_SHARE = 0.30
DUPLICATE_SHARE = 0.10
SEVERE_IMBALANCE = 10.0


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Recommendation:
    """One piece of advice.

    Attributes:
        topic: Short area name (for example `imbalance`).
        message: What to consider and why.
        setting: The specification field that would change, if any.
    """

    topic: str
    message: str
    setting: str = ""

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-serializable mapping.

        Returns:
            A dict of the topic, message and setting.
        """
        return dataclasses.asdict(self)


class Advisor(abc.ABC):
    """Produces recommendations from one aspect of the profile.

    Every concrete subclass registers itself in definition order, which is
    the order its advice is collected in (`ruleset`).

    Attributes:
        rules: Every registered rule class, in definition order.
    """

    rules: ClassVar[list[type["Advisor"]]] = []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers a concrete rule.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        if not inspect.isabstract(cls):
            Advisor.rules.append(cls)

    @classmethod
    def ruleset(cls) -> tuple["Advisor", ...]:
        """Returns the standard recommendation rules.

        Returns:
            One instance of each registered rule, in the order they are
            applied.
        """
        return tuple(rule() for rule in Advisor.rules)

    @classmethod
    def recommend(
        cls,
        profile: data.Portrait,
        spec: tasks.Config,
        rules: tuple["Advisor", ...] | None = None,
    ) -> tuple[Recommendation, ...]:
        """Collects the recommendations of every rule.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force.
            rules: Rules to apply; the standard ones (`ruleset`) by default.

        Returns:
            All applicable recommendations, in rule order.
        """
        found: list[Recommendation] = []
        for rule in rules if rules is not None else cls.ruleset():
            found.extend(rule.advise(profile, spec))
        logger.debug("%d recommendations from the profile", len(found))
        return tuple(found)

    @abc.abstractmethod
    def advise(
        self, profile: data.Portrait, spec: tasks.Config
    ) -> list[Recommendation]:
        """Returns the recommendations that apply, possibly none.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force.

        Returns:
            The recommendations; empty if the rule has nothing to say.
        """


class Imbalance(Advisor):
    """Suggests decision and metric choices for rare positive classes."""

    def advise(
        self, profile: data.Portrait, spec: tasks.Config
    ) -> list[Recommendation]:
        """Advises on a severely imbalanced binary target.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force.

        Returns:
            Advice on the metric, and on the decision threshold if none is set,
            when the target is binary with an imbalance ratio of at least
            `SEVERE_IMBALANCE`; otherwise empty.
        """
        ratio = float(profile.summary.get("imbalance_ratio", 0.0))
        binary = profile.summary.get("task") == str(tasks.Task.BINARY)
        if not binary or ratio < SEVERE_IMBALANCE:
            return []
        advice = [
            Recommendation(
                topic="imbalance",
                message=f"the target is imbalanced ({ratio:.1f}:1); accuracy "
                "hides failures on the rare class, so rank models by pr_auc "
                "or log_loss rather than accuracy",
                setting="metric",
            )
        ]
        if spec.decision.objective == "none":
            advice.append(
                Recommendation(
                    topic="imbalance",
                    message="choose a decision threshold from your real costs "
                    "instead of the default 0.5",
                    setting="decision.objective",
                )
            )
        return advice


class Missingness(Advisor):
    """Flags columns that are mostly missing."""

    def advise(
        self,
        profile: data.Portrait,
        spec: tasks.Config,  # noqa: ARG002 -- Advisor.advise interface
    ) -> list[Recommendation]:
        """Advises on heavy missingness.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force. Unused.

        Returns:
            One recommendation when the overall missing rate reaches
            `MISSING_SHARE` or a quality finding reports a column mostly
            missing; otherwise empty.
        """
        overall = float(
            profile.overview.get("missingness", {}).get("overall_rate", 0.0)
        )
        heavy = [f for f in profile.quality if "% missing" in f]
        if overall < MISSING_SHARE and not heavy:
            return []
        return [
            Recommendation(
                topic="missing values",
                message="some data is missing at a high rate; check whether it "
                "is missing for a reason that will also hold at prediction "
                "time, and whether the source can be improved",
                setting="data.excluded",
            )
        ]


class Leakage(Advisor):
    """Points at leakage hypotheses raised by the profile."""

    def advise(
        self, profile: data.Portrait, spec: tasks.Config
    ) -> list[Recommendation]:
        """Advises when leakage hypotheses exist and are not blocking.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force.

        Returns:
            Advice naming the suspects, plus advice to block training if the
            leakage policy is not `block`; empty if there are no suspects.
        """
        suspects = tuple(profile.leakage.get("suspects", ()))
        if not suspects:
            return []
        advice = [
            Recommendation(
                topic="leakage",
                message="possible leakage (a statistical suspicion, not proof) "
                "in "
                + ", ".join(suspects)
                + ". List columns that are only known after the outcome in "
                "data.unavailable",
                setting="data.unavailable",
            )
        ]
        if spec.leakage != "block":
            advice.append(
                Recommendation(
                    topic="leakage",
                    message="set leakage='block' to refuse to train while a "
                    "certified suspicion is unresolved",
                    setting="leakage",
                )
            )
        return advice


class Duplication(Advisor):
    """Flags heavily duplicated rows."""

    def advise(
        self, profile: data.Portrait, spec: tasks.Config
    ) -> list[Recommendation]:
        """Advises when many rows are exact duplicates.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force.

        Returns:
            One recommendation when the duplicate share reaches
            `DUPLICATE_SHARE` and no group column is set; otherwise empty.
        """
        share = float(
            profile.overview.get("quality", {}).get("duplicate_share", 0.0)
        )
        if share < DUPLICATE_SHARE or spec.data.group:
            return []
        return [
            Recommendation(
                topic="duplicates",
                message=f"{share:.0%} of rows are exact duplicates; duplicates "
                "can appear in both training and validation folds and inflate "
                "scores. Deduplicate, or set data.group if rows "
                "belong to the same entity",
                setting="data.group",
            )
        ]


class Scarcity(Advisor):
    """Warns that estimates from few rows are noisy."""

    def advise(
        self,
        profile: data.Portrait,
        spec: tasks.Config,  # noqa: ARG002 -- Advisor.advise interface
    ) -> list[Recommendation]:
        """Advises on small development sets.

        Args:
            profile: Profile of the development partition.
            spec: The project specification in force. Unused.

        Returns:
            One recommendation when there are fewer than `SMALL_DATA_ROWS` rows;
            otherwise empty (also when the row count is unknown).
        """
        rows = int(profile.overview.get("shape", {}).get("rows", 0))
        if rows == 0 or rows >= SMALL_DATA_ROWS:
            return []
        return [
            Recommendation(
                topic="small data",
                message=f"only {rows} development rows: scores are noisy, so "
                "treat small differences between models as ties and prefer the "
                "'one_standard_error' selection rule",
                setting="selection.uncertainty",
            )
        ]
