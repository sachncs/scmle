"""Tells an infrastructure fault from bad data from a worse model.

The three have different owners and different responses, so mixing them up
costs time: restarting a service does not fix a drifted feed, and retraining
does not fix a failing dependency. `Classification.classify` reads the
breached `Signal` rows and answers with one of

``none``
    Nothing breached.
``infrastructure``, ``data_quality``, ``model_performance``
    Breaches of exactly one kind.
``mixed``
    Breaches of more than one kind. The classifier does not rank them: a
    data fault can cause a performance drop and an outage can bias the labels
    that arrive, so which came first is a question for the responder, and
    guessing would send them to the wrong runbook.
``indeterminate``
    There are signals and every one of them lacked enough data to be
    judged. An empty list of signals gives ``none``.

Caveats are returned with the verdict where it rests on less than it seems
to: drift with no labels yet does not show harm, a performance drop while
some data-quality signals could not be judged does not exclude a data cause,
and an infrastructure fault with no loss observed says nothing about quality.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import logging
from typing import Any
from typing import ClassVar

import scmle.operations.signals

logger = logging.getLogger(__name__)


class Verdict(enum.StrEnum):
    """What the breached signals add up to."""

    NONE = "none"
    INFRASTRUCTURE = "infrastructure"
    DATA_QUALITY = "data_quality"
    MODEL_PERFORMANCE = "model_performance"
    MIXED = "mixed"
    INDETERMINATE = "indeterminate"


class Reading:
    """How one verdict reads: its first response, severity and caveats.

    One subclass per verdict registers itself under `verdict`; `of` finds it.

    Attributes:
        verdict: The verdict this reading belongs to.
        response: The suggested first step.
        readings: Every reading class by its verdict.
    """

    verdict: ClassVar[Verdict]
    response: ClassVar[str] = ""
    readings: ClassVar[dict[Verdict, type["Reading"]]] = {}

    def __init_subclass__(cls, **options: Any) -> None:
        """Registers the subclass under its verdict.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        Reading.readings[cls.verdict] = cls

    @classmethod
    def of(cls, verdict: Verdict) -> "Reading":
        """The reading of a verdict.

        Args:
            verdict: The verdict.

        Returns:
            An instance of the subclass registered for the verdict.
        """
        return cls.readings[verdict]()

    def severity(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],
        categories: Sequence[scmle.operations.signals.Category],  # noqa: ARG002 -- Reading.severity interface
    ) -> str:
        """How urgent the verdict is.

        Args:
            breached: The breached signals, by name.
            categories: Kinds with at least one breached signal.

        Returns:
            ``critical`` when `availability` is breached, else ``warning``.
        """
        return "critical" if "availability" in breached else "warning"

    def caveats(  # handled: most verdicts leave nothing open
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],  # noqa: ARG002 -- Reading.caveats interface
        unobserved: Sequence[str],  # noqa: ARG002 -- Reading.caveats interface
    ) -> list[str]:
        """Lists what the verdict leaves open.

        Args:
            breached: The breached signals, by name.
            unobserved: Names of the signals with insufficient data.

        Returns:
            Messages for what the verdict cannot exclude; empty here.
        """
        return []


class Calm(Reading):
    """Nothing breached."""

    verdict = Verdict.NONE
    response = "no action"

    def severity(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],  # noqa: ARG002 -- Reading.severity interface
        categories: Sequence[scmle.operations.signals.Category],  # noqa: ARG002 -- Reading.severity interface
    ) -> str:
        """How urgent the verdict is.

        Args:
            breached: The breached signals, by name.
            categories: Kinds with at least one breached signal.

        Returns:
            ``info``: no signal breached.
        """
        return "info"


class Infrastructure(Reading):
    """Breaches of the runtime and its dependencies only."""

    verdict = Verdict.INFRASTRUCTURE
    response = (
        "check the runtime and its dependencies; restart or roll back the "
        "release"
    )

    def caveats(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],  # noqa: ARG002 -- Reading.caveats interface
        unobserved: Sequence[str],
    ) -> list[str]:
        """Lists what the verdict leaves open.

        Args:
            breached: The breached signals, by name.
            unobserved: Names of the signals with insufficient data.

        Returns:
            That model quality was not observed when `windowed_loss` is
            unobserved; empty otherwise.
        """
        if "windowed_loss" in unobserved:
            return ["model quality was not observed during the fault"]
        return []


class Quality(Reading):
    """Breaches of the data only."""

    verdict = Verdict.DATA_QUALITY
    response = (
        "inspect the upstream feed and the request schema; do not retrain "
        "on this data"
    )

    def caveats(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],
        unobserved: Sequence[str],
    ) -> list[str]:
        """Lists what the verdict leaves open.

        Args:
            breached: The breached signals, by name.
            unobserved: Names of the signals with insufficient data.

        Returns:
            That drift is not harm when the breaches are only
            `feature_psi_max` or `unseen_category_rate` and `windowed_loss` is
            unobserved; empty otherwise.
        """
        drift = set(breached) <= {"feature_psi_max", "unseen_category_rate"}
        if "windowed_loss" in unobserved and drift:
            return [
                (
                    "drift is not harm: no outcomes have arrived to show an "
                    "effect on the model"
                )
            ]
        return []


class Performance(Reading):
    """Breaches of the model's loss only."""

    verdict = Verdict.MODEL_PERFORMANCE
    response = (
        "open a retraining proposal through the escalation path; a person "
        "decides"
    )

    def caveats(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],  # noqa: ARG002 -- Reading.caveats interface
        unobserved: Sequence[str],
    ) -> list[str]:
        """Lists what the verdict leaves open.

        Args:
            breached: The breached signals, by name.
            unobserved: Names of the signals with insufficient data.

        Returns:
            That a data cause is not excluded when any data signal is
            unobserved; empty otherwise.
        """
        unjudged = sorted(
            name
            for name in unobserved
            if name
            in {
                "feature_psi_max",
                "feature_missing_increase",
                "unseen_category_rate",
            }
        )
        if unjudged:
            return [
                "a data cause is not excluded: "
                + ", ".join(unjudged)
                + " could not be judged"
            ]
        return []


class Mixed(Reading):
    """Breaches of more than one kind."""

    verdict = Verdict.MIXED
    response = (
        "more than one kind of fault; start with infrastructure, then data, "
        "and keep the performance question open"
    )

    def severity(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],
        categories: Sequence[scmle.operations.signals.Category],
    ) -> str:
        """How urgent the verdict is.

        Args:
            breached: The breached signals, by name.
            categories: Kinds with at least one breached signal.

        Returns:
            ``critical`` when `availability` is breached or one of the kinds
            is infrastructure, else ``warning``.
        """
        infrastructure = scmle.operations.signals.Category.INFRASTRUCTURE
        if infrastructure in categories:
            return "critical"
        return super().severity(breached, categories)


class Indeterminate(Reading):
    """Every signal lacked enough data to be judged."""

    verdict = Verdict.INDETERMINATE
    response = "collect more data"

    def severity(
        self,
        breached: Mapping[str, scmle.operations.signals.Signal],  # noqa: ARG002 -- Reading.severity interface
        categories: Sequence[scmle.operations.signals.Category],  # noqa: ARG002 -- Reading.severity interface
    ) -> str:
        """How urgent the verdict is.

        Args:
            breached: The breached signals, by name.
            categories: Kinds with at least one breached signal.

        Returns:
            ``warning``: nothing could be judged.
        """
        return "warning"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Classification:
    """The verdict and the evidence behind it.

    Attributes:
        verdict: See `Verdict`.
        categories: Kinds with at least one breached signal, ordered by
            value.
        breached: Names of the breached signals, sorted.
        unobserved: Names of signals with too little data, sorted.
        caveats: What the verdict does not establish.
        severity: ``info`` for no breach, ``warning`` for any other verdict
            (including indeterminate), ``critical`` when `availability` is
            breached or the verdict is mixed with an infrastructure breach.
        response: The suggested first step; ``no action`` for no breach and
            ``collect more data`` for an indeterminate verdict.
    """

    verdict: Verdict
    categories: tuple[scmle.operations.signals.Category, ...]
    breached: tuple[str, ...]
    unobserved: tuple[str, ...]
    caveats: tuple[str, ...]
    severity: str
    response: str

    def encode(self) -> dict[str, Any]:
        """Returns a JSON-ready record.

        Returns:
            The verdict, categories, breached and unobserved signal names,
            caveats, severity and response, with enums as their values.
        """
        return {
            "verdict": self.verdict.value,
            "categories": [c.value for c in self.categories],
            "breached": list(self.breached),
            "unobserved": list(self.unobserved),
            "caveats": list(self.caveats),
            "severity": self.severity,
            "response": self.response,
        }

    @classmethod
    def classify(
        cls, signals: Sequence[scmle.operations.signals.Signal]
    ) -> "Classification":
        """Classifies a set of signals (see the module docstring).

        Args:
            signals: The evaluated signals.

        Returns:
            The verdict with its categories, breached and unobserved
            signals, caveats, severity and recommended response. No signals
            at all gives the ``none`` verdict.
        """
        breached = {s.name: s for s in signals if s.breached}
        unobserved = tuple(
            sorted(
                s.name
                for s in signals
                if s.status is scmle.operations.signals.Status.INSUFFICIENT_DATA
            )
        )
        categories = tuple(
            sorted(
                {s.category for s in breached.values()}, key=lambda c: c.value
            )
        )
        if signals and len(unobserved) == len(signals):
            verdict = Verdict.INDETERMINATE
        elif not categories:
            verdict = Verdict.NONE
        elif len(categories) > 1:
            verdict = Verdict.MIXED
        else:
            verdict = Verdict(categories[0].value)  # pyright: ignore[reportGeneralTypeIssues]  # pyright keeps tuple[()] after the not-categories branch
        reading = Reading.of(verdict)
        logger.debug("classified %d signals as %s", len(signals), verdict.value)
        return cls(
            verdict=verdict,
            categories=categories,
            breached=tuple(sorted(breached)),
            unobserved=unobserved,
            caveats=tuple(reading.caveats(breached, unobserved)),
            severity=reading.severity(breached, categories),
            response=reading.response,
        )

    def notification(
        self,
        incident: str,
        version: str,
        digest: str,
        trace: str,
        sent: str,
    ) -> dict[str, Any]:
        """Builds the document a pager or ticket sender posts.

        Args:
            incident: Identifier of the incident.
            version: Version of the model that is served.
            digest: Digest of the served artifact.
            trace: Trace id of the evaluation.
            sent: Timestamp of the notification.

        Returns:
            The notification fields: severity, verdict, a one-line summary
            (`<verdict>: <breached names>`, or `no breached signal`),
            breached signals, caveats, response and the identifying fields
            (`incident_id`, `model_version`, `artifact_digest`, `trace_id`,
            `sent_at`).
        """
        return {
            "incident_id": incident,
            "severity": self.severity,
            "verdict": self.verdict.value,
            "summary": (
                f"{self.verdict.value}: "
                + (", ".join(self.breached) or "no breached signal")
            ),
            "breached": list(self.breached),
            "caveats": list(self.caveats),
            "response": self.response,
            "model_version": version,
            "artifact_digest": digest,
            "trace_id": trace,
            "sent_at": sent,
        }
