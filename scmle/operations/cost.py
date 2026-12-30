"""Cost by service and deployed version, from declared rates.

The numbers are an estimate: measured usage multiplied by rates that the
operator declares. They are not a bill and do not know discounts, taxes,
free tiers or shared costs. The report says so, names the rates it used and
keeps services and versions apart so a release can be judged by what it cost.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
from typing import Any

from scmle.contracts import errors

logger = logging.getLogger(__name__)

GIB = 1024**3
STATEMENT = (
    "Estimate: measured usage times declared rates. Not a bill; discounts, "
    "taxes, free tiers and shared costs are not modelled."
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rates:
    """Unit prices the operator declares.

    Attributes:
        vcpu_second: Price of one vCPU for one second.
        gib_second: Price of one GiB of memory for one second.
        per_thousand_requests: Price of 1000 requests.
        per_gb_egress: Price of one GB leaving the provider.
        currency: Currency code.
        source: Where the rates came from (a price page and a date).
    """

    vcpu_second: float
    gib_second: float
    per_thousand_requests: float = 0.0
    per_gb_egress: float = 0.0
    currency: str = "USD"
    source: str = ""

    def __post_init__(self) -> None:
        """Rates must be finite and not negative; a source is required.

        Raises:
            ValueError: If a rate is not finite or is negative, or the source
                is blank.
        """
        for name in (
            "vcpu_second",
            "gib_second",
            "per_thousand_requests",
            "per_gb_egress",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise errors.InputError(
                    f"{name} must be finite and not negative"
                )
        if not self.source.strip():
            raise errors.InputError("say where the rates come from")

    def report(self, usages: Sequence["Usage"]) -> dict[str, Any]:
        """Cost grouped by service and, inside it, by deployed version.

        Usage records for the same service and version are added together.

        Args:
            usages: The usage records.

        Returns:
            The currency, the rates, the cost per service (with each
            version's components and totals), the grand total and a
            statement of what the figures are.
        """
        services: dict[str, dict[str, dict[str, float]]] = {}
        for usage in usages:
            versions = services.setdefault(usage.service, {})
            current = versions.setdefault(
                usage.version,
                {"compute": 0.0, "memory": 0.0, "requests": 0.0, "egress": 0.0},
            )
            for name, value in usage.cost(self).items():
                if name != "total":
                    current[name] += value
        output: dict[str, Any] = {}
        grand = 0.0
        for service, versions in sorted(services.items()):
            total = 0.0
            shown = {}
            for version, parts in sorted(versions.items()):
                parts["total"] = sum(parts.values())
                shown[version] = {k: round(v, 6) for k, v in parts.items()}
                total += parts["total"]
            output[service] = {"versions": shown, "total": round(total, 6)}
            grand += total
        logger.debug(
            "costed %d usage records over %d services",
            len(usages),
            len(services),
        )
        return {
            "currency": self.currency,
            "rates": dataclasses.asdict(self),
            "services": output,
            "total": round(grand, 6),
            "statement": STATEMENT,
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Usage:
    """Measured usage of one deployed version of one service.

    Attributes:
        service: Service name.
        version: Deployed model/application version.
        vcpu_seconds: Allocated vCPUs times seconds the revision ran.
        gib_seconds: Allocated GiB times seconds the revision ran.
        requests: Requests served.
        egress_gb: Data sent out, in GB.
    """

    service: str
    version: str
    vcpu_seconds: float
    gib_seconds: float
    requests: float = 0.0
    egress_gb: float = 0.0

    def __post_init__(self) -> None:
        """Usage must be finite and not negative.

        Raises:
            ValueError: If a usage amount is not finite or is negative.
        """
        for name in ("vcpu_seconds", "gib_seconds", "requests", "egress_gb"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise errors.InputError(
                    f"{name} must be finite and not negative"
                )

    @classmethod
    def allocate(
        cls,
        service: str,
        version: str,
        vcpus: float,
        memory_gib: float,
        seconds: float,
        requests: float = 0.0,
        egress_gb: float = 0.0,
    ) -> "Usage":
        """Usage of a revision that held an allocation for ``seconds``.

        Args:
            service: Service name.
            version: Deployed version.
            vcpus: Number of virtual CPUs allocated.
            memory_gib: Memory allocated, in GiB.
            seconds: How long the allocation was held.
            requests: Number of requests served.
            egress_gb: Data sent out, in GB.

        Returns:
            The usage, with vCPU-seconds and GiB-seconds computed from the
            allocation.
        """
        return cls(
            service=service,
            version=version,
            vcpu_seconds=vcpus * seconds,
            gib_seconds=memory_gib * seconds,
            requests=requests,
            egress_gb=egress_gb,
        )

    def cost(self, rates: Rates) -> dict[str, float]:
        """The cost of this usage, by component and in total.

        Args:
            rates: The unit rates.

        Returns:
            A mapping with the cost of `compute`, `memory`, `requests` and
            `egress` and their `total`, in the rates' currency, rounded to
            six decimals.
        """
        parts = {
            "compute": self.vcpu_seconds * rates.vcpu_second,
            "memory": self.gib_seconds * rates.gib_second,
            "requests": self.requests / 1000.0 * rates.per_thousand_requests,
            "egress": self.egress_gb * rates.per_gb_egress,
        }
        parts["total"] = sum(parts.values())
        return {name: round(value, 6) for name, value in parts.items()}
