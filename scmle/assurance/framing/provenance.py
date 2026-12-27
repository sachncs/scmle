"""Where a drafted field came from, and the tier its claims may reach.

An LLM-drafted field has no error rate the instrument can derive. A claim
that depends on one stays `unverified` while the charter is unsigned. Costs
read from data are `unverified` as well. Fields written by a
person or filled by a deterministic rule do not cap the tier.
"""

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import enum
import json
import logging
from pathlib import Path
from typing import Any

from scmle.assurance.framing import costs
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)


class Filling(enum.StrEnum):
    """How a charter field was filled."""

    TEMPLATE = "template"
    LLM = "llm"
    DATA = "data"
    HUMAN = "human"

    @classmethod
    def grade(
        cls,
        ceiling: qualification.Tier,
        sources: Iterable["Filling"],
        *,
        signed: bool,
        cost_from_data: bool = False,
    ) -> qualification.Tier:
        """Highest tier a claim may carry given the fields it depends on.

        Args:
            ceiling: The tier the test itself supports.
            sources: Source of each field the claim depends on.
            signed: Whether the charter carries a verified signature.
            cost_from_data: Whether a cost entry was read from data.

        Returns:
            `unverified` if an unsigned LLM field or a data-derived cost is
            involved, otherwise `ceiling`.
        """
        if cost_from_data:
            return qualification.Tier.UNVERIFIED
        if not signed and cls.LLM in set(sources):
            return qualification.Tier.UNVERIFIED
        return ceiling

    @classmethod
    def attribute(
        cls, sources: Mapping[str, "Filling"], pending: Sequence[str]
    ) -> dict[str, "Filling"]:
        """Records where every drafted or open field came from.

        Args:
            sources: Where each drafted slot came from.
            pending: Slots left at a placeholder.

        Returns:
            `sources`, plus `template` for each open item without a source.
        """
        return {
            **sources,
            **{n: cls.TEMPLATE for n in pending if n not in sources},
        }

    @classmethod
    def cap(
        cls,
        draft: str | None,
        charter: str,
        model: costs.Tariff,
        *,
        signed: bool,
    ) -> tuple[qualification.Tier, dict[str, Any]]:
        """Finds the highest tier the inputs of the baseline claim allow.

        Reads `framing_draft.json` when given. A draft that does not
        describe this charter (its hash differs, because a person edited
        the charter) keeps its field sources, since the edit is not known to
        have replaced an LLM field; the charter's signature is what lifts
        the cap.

        Args:
            draft: Path of the framing draft, or None when none was named.
            charter: Hash of the charter being run.
            model: The charter's cost model.
            signed: Whether the charter carries a verified signature.

        Returns:
            The tier ceiling, and a JSON-ready explanation holding the
            ceiling, whether the charter is signed, the LLM-filled fields,
            the costs not given by a person, and how the draft relates to
            the charter.

        Raises:
            ConfigError: If the draft cannot be read, is not valid JSON,
                lacks a `fields` mapping, or names an unknown field source.
        """
        fields: dict[str, str] = {}
        note = "no framing draft was named: no field is known to be LLM-filled"
        if draft:
            try:
                stored = json.loads(Path(draft).read_text(encoding="utf-8"))
                fields = {str(k): str(v) for k, v in stored["fields"].items()}
                for value in fields.values():
                    cls(value)
            except (OSError, ValueError, KeyError, AttributeError) as error:
                logger.debug("refused an unreadable framing draft")
                raise errors.ConfigError(
                    f"cannot read framing draft {draft}: {error}"
                ) from error
            note = (
                "the draft describes this charter"
                if stored.get("charter_hash") == charter
                else "the charter differs from the draft (edited after "
                "drafting)"
            )
        sources = [cls(v) for v in fields.values()]
        tier = cls.grade(
            qualification.Tier.CONFIRMED,
            sources,
            signed=signed,
            cost_from_data=bool(model.unreviewed),
        )
        logger.info("baseline claim tier ceiling: %s", tier.value)
        return tier, {
            "tier_ceiling": tier.value,
            "charter_signed": signed,
            "llm_fields": sorted(
                k for k, v in fields.items() if v == cls.LLM.value
            ),
            "cost_entries_not_from_a_person": list(model.unreviewed),
            "draft": note,
        }
