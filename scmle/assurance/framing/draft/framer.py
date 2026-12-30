"""The framing of a request into a draft charter."""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import logging
from typing import Any

import numpy
import pandas

from scmle.assurance.framing import baseline
from scmle.assurance.framing import costs
from scmle.assurance.framing import provenance
from scmle.assurance.framing import questions
from scmle.assurance.framing import refusal
from scmle.assurance.framing.draft import filling
from scmle.assurance.framing.draft import records
from scmle.contracts import errors

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Framer:
    """Drafts a charter from a request, reading only `X` rows.

    Attributes:
        request: The request and the source description.
        sample: Exploration rows only.
        cost: The costs, if a person supplied them.
        column: Column of the current process's 0/1 decisions.
        pilot: Actions of a rule fitted on `X`, used only to test whether
            the unknown cost threshold changes the verdict.
        human: Slots a person fixed, which override every other source.
        sampler: Optional LLM slot-filler (or a replay of recorded drafts).
        tau: Calibrated ambiguity threshold; without it an LLM draft is
            refused, because no refusal rule is on file.
        k: Drafts to draw.
    """

    request: records.Request
    sample: pandas.DataFrame
    cost: costs.Tariff | None = None
    column: str | None = None
    pilot: Sequence[int] | None = None
    human: Mapping[str, Any] | None = None
    sampler: refusal.Sampler | None = None
    tau: float | None = None
    k: int = refusal.DEFAULT_K

    @staticmethod
    def screen(
        slots: Mapping[str, Any], checks: Sequence[records.Probe]
    ) -> tuple[str, Mapping[str, Any]] | None:
        """Finds why a draft must be refused before its charter is built.

        Args:
            slots: The drafted slots.
            checks: The data-side checks on the slots.

        Returns:
            The reason and its detail when a blocking check failed, or else
            when a critical slot is unfilled; None when neither applies.
        """
        blocked = [c for c in checks if not c.ok and c.blocking]
        if blocked:
            return (
                "a blocking data-side check failed",
                {"failed": [c.name for c in blocked]},
            )
        unfilled = [f for f in records.CRITICAL_FIELDS if not slots.get(f)]
        if unfilled:
            return (
                (
                    "critical slots cannot be filled from the request and "
                    "the schema"
                ),
                {
                    "unfilled": unfilled,
                    "ask": dict.fromkeys(unfilled, "name the column"),
                },
            )
        return None

    def frame(self) -> records.Draft:
        """Drafts the charter.

        Returns:
            The draft. It is `refused` when named columns are missing, a
            blocking check fails, a critical slot cannot be filled, or the
            LLM drafts disagree by more than `tau`.
        """
        stopped = self.mismatch()
        if stopped is not None:
            return stopped
        slots = self.request.prefill(self.sample)
        sources = dict.fromkeys(slots, provenance.Filling.TEMPLATE)
        llm, discarded, stopped = self.consult(slots, sources)
        if stopped is not None:
            return stopped
        slots.update(self.human or {})
        sources.update(
            dict.fromkeys(self.human or {}, provenance.Filling.HUMAN)
        )
        checks = filling.Sample(
            frame=self.sample, source=self.request.source
        ).vet(slots)
        held = self.screen(slots, checks)
        if held is not None:
            return records.Draft.refused(*held, checks, llm, discarded)
        try:
            charter, pending = self.request.assemble(slots, self.cost)
        except (ValueError, KeyError, TypeError, errors.ConfigError) as error:
            # handled: returned as refused draft with error
            return records.Draft.refused(
                "the draft does not form a valid charter",
                {"error": str(error)},
                checks,
                llm,
                discarded,
            )
        profile, asked, robust = self.interview(slots["target"], pending)
        status = records.ISSUED if not pending else records.WITH_QUESTIONS
        logger.debug("framing drafted a charter: %s", status)
        return records.Draft(
            status=status,
            charter=charter,
            fields=provenance.Filling.attribute(sources, pending),
            checks=checks,
            questions=tuple(asked),
            robust=tuple(robust),
            pending=tuple(pending),
            baseline=profile,
            refusal=None,
            llm=llm,
            discarded=tuple(discarded),
        )

    def mismatch(self) -> records.Draft | None:
        """Refuses a request whose columns do not match the source or sample.

        Returns:
            A refused draft when the request names columns the source does
            not have or the sample lacks declared columns; otherwise None.
        """
        source = self.request.source
        named = [
            c
            for c in records.BACKTICKED.findall(self.request.text)
            if " " not in c
        ]
        missing = [c for c in named if c not in source.columns]
        if missing:
            return records.Draft.refused(
                "request names columns the source does not have",
                {"missing_columns": missing},
            )
        absent = [c for c in source.columns if c not in self.sample.columns]
        if absent:
            return records.Draft.refused(
                "the data sample lacks declared columns",
                {"missing_columns": absent},
            )
        return None

    def consult(
        self,
        slots: dict[str, Any],
        sources: dict[str, provenance.Filling],
    ) -> tuple[dict[str, Any] | None, list[str], records.Draft | None]:
        """Asks the LLM slot-filler for slots and keeps the ones that pass.

        Slots the template left empty are filled from the consensus of the
        drafts, unless the consensus fails a blocking data-side check.

        Args:
            slots: The slots drafted so far; filled in place.
            sources: Where each slot came from; updated in place.

        Returns:
            The LLM record (None without a sampler), what was discarded, and
            a refused draft when the ambiguity is above `tau` or no `tau` is
            on file (otherwise None).
        """
        if self.sampler is None:
            return None, [], None
        source = self.request.source
        poll = refusal.Poll.instruct(
            self.sampler, self.request.text, source.columns
        )
        samples = poll.draw(self.k)
        agreed = refusal.Consensus.reach(self.sample, samples)
        llm = {
            "model_id": self.sampler.model,
            "prompt": poll.prompt,
            "samples": samples,
            "samples_hash": poll.digest(samples),
            "ambiguity": agreed.ambiguity,
            "agreement": agreed.agreement,
            "tau": self.tau,
            "tier": "unverified",
        }
        if agreed.refuse(self.tau):
            stopped = records.Draft.refused(
                "ambiguity above tau, or no calibrated tau on file",
                {
                    "ambiguity": agreed.ambiguity,
                    "tau": self.tau,
                    "conflicts": list(agreed.conflicts),
                },
                llm=llm,
            )
            return llm, [], stopped
        discarded: list[str] = []
        proposal = {
            name: value
            for name, value in agreed.values.items()  # noqa: PD011 -- `Consensus.values` is a dataclass field, not a pandas attribute
            if value not in (None, "", [])
        }
        trial = filling.Sample(frame=self.sample, source=source).vet(proposal)
        if any(not c.ok and c.blocking for c in trial):
            logger.debug("discarded the llm draft: a blocking check failed")
            discarded.append("llm draft failed a blocking data-side check")
        else:
            for name, value in proposal.items():
                if name not in slots:
                    slots[name] = value
                    sources[name] = provenance.Filling.LLM
        return llm, discarded, None

    def interview(
        self, target: str, pending: list[str]
    ) -> tuple[
        dict[str, Any] | None,
        list[questions.Question],
        list[questions.Robust],
    ]:
        """Profiles the baseline on `X` and asks for the unknown threshold.

        Args:
            target: The target column.
            pending: Items still open; changed in place, by adding
                `baseline_decision_column` when there is no baseline column
                and by removing `cost_model` when the threshold question is
                asked and answered by the data.

        Returns:
            The baseline profile (None when it cannot be measured), the
            questions that remain for a person, and the robust verdicts.
        """
        profile = None
        asked: list[questions.Question] = []
        robust: list[questions.Robust] = []
        column = self.column
        if column and column in self.sample.columns and self.cost:
            profile = baseline.Selectivity.gauge(
                pandas.to_numeric(
                    self.sample[target], errors="coerce"
                ).to_numpy(),
                self.sample[column].to_numpy(),
                self.cost,
            )
        elif not column:
            pending.append("baseline_decision_column")
        if (
            self.cost is None
            and column in self.sample.columns
            and self.pilot is not None
        ):
            outcome = pandas.to_numeric(self.sample[target], errors="coerce")
            seen = outcome.notna().to_numpy()
            contest = questions.Contest(
                outcome.to_numpy()[seen],
                numpy.asarray(self.pilot)[seen],
                self.sample[column].to_numpy()[seen],
            )
            asked, robust = questions.Unknown.ask(
                [
                    questions.Unknown(
                        name="cost_threshold",
                        low=records.COST_RANGE[0],
                        high=records.COST_RANGE[1],
                        form="a threshold t = c_FP / (c_FP + c_FN) in (0, 1)",
                        verdict=contest.verdict,
                    )
                ]
            )
            if not asked:
                pending.remove("cost_model")
        return profile, asked, robust
