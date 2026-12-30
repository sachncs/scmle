"""The claim "deployed" and the reconciliation behind it."""

import logging
from typing import Any

from scmle.deploy import observation
from scmle.deploy.release_state import promotion
from scmle.deploy.release_state import rollback
from scmle.deploy.release_state import status
from scmle.governance import deployment_ledger
from scmle.governance import registry

logger = logging.getLogger(__name__)


class Registry(promotion.Promotion, rollback.Rollback):
    """Release state, promotion, rollback and reconciliation for a registry."""

    def live(
        self,
        model: str,
        environment: str,
        seen: observation.Observation,
    ) -> int:
        """Returns the version the registry says is deployed, if confirmed.

        Args:
            model: Model name.
            environment: Environment name.
            seen: What the platform reports.

        Returns:
            The version recorded for the environment.

        Raises:
            DisagreementError: If the registry records no deployment or any
                finding of `reconcile` applies.
        """
        report = self.reconcile(model, environment, seen)
        recorded = self.environment(model, environment)
        if recorded is None or not report.consistent:
            raise status.DisagreementError(
                f"{model} is not confirmed deployed in {environment}",
                {"findings": [f.encode() for f in report.findings]},
            )
        return int(recorded["version"])

    # -- reconcile ---------------------------------------------------------

    def recall(self, model: str, environment: str) -> dict[str, Any] | None:
        """Returns the newest confirmed ledger event for the environment.

        Args:
            model: Model name.
            environment: Environment name.

        Returns:
            A copy of the newest promoted or rolled-back event for the model
            and environment, or None if there is no ledger or no such event.
        """
        if self.ledger is None:
            return None
        for row in reversed(self.ledger.rows):
            body = row["body"]
            if (
                row["kind"] == deployment_ledger.DEPLOYMENT
                and body.get("model") == model
                and body.get("environment") == environment
                and body.get("event") in ("promoted", "rolled_back")
            ):
                return dict(body)
        return None

    def compare(
        self,
        model: str,
        environment: str,
        recorded: dict[str, Any],
        seen: observation.Observation,
    ) -> list[status.Finding]:
        """Compares what the registry records with a platform observation.

        Args:
            model: Model name.
            environment: Environment name.
            recorded: What the registry records as running there.
            seen: What the platform reports.

        Returns:
            One finding per disagreement in revision, digest, traffic share or
            release state.
        """
        findings: list[status.Finding] = []
        if seen.revision != recorded["revision"]:
            findings.append(
                status.Finding(
                    kind="revision_mismatch",
                    detail=(
                        f"registry says {recorded['revision']}, the platform "
                        f"serves {seen.revision}"
                    ),
                )
            )
        if seen.image_digest != recorded["image_digest"]:
            findings.append(
                status.Finding(
                    kind="digest_mismatch",
                    detail=(
                        f"registry says {recorded['image_digest']}, the "
                        f"platform runs {seen.image_digest}"
                    ),
                )
            )
        share = seen.portion(recorded["revision"])
        if share != status.FULL_ROLLOUT:
            findings.append(
                status.Finding(
                    kind="traffic_split",
                    detail=f"the recorded revision holds {share}% of traffic",
                )
            )
        known = self.states(model)
        production = environment == status.PRODUCTION_ENVIRONMENT
        if (
            production
            and known.get(recorded["version"]) is not status.State.PRODUCTION
        ):
            findings.append(
                status.Finding(
                    kind="state_mismatch",
                    detail=(
                        f"v{recorded['version']} is deployed but its state "
                        f"is {known.get(recorded['version'], 'unknown')}"
                    ),
                )
            )
        for number, state in known.items():
            if (
                production
                and state is status.State.PRODUCTION
                and number != recorded["version"]
            ):
                findings.append(
                    status.Finding(
                        kind="state_mismatch",
                        detail=(
                            f"v{number} is in production state but the "
                            f"environment records v{recorded['version']}"
                        ),
                    )
                )
        return findings

    def crown(
        self, model: str, recorded: dict[str, Any] | None
    ) -> list[status.Finding]:
        """Checks that the champion alias names the confirmed version.

        Args:
            model: Model name.
            recorded: What the registry records as running in production, or
                None when it records nothing.

        Returns:
            An `alias_not_deployed` finding when the champion alias points at
            a version the runtime has not confirmed, else nothing.
        """
        champion = self.store.aliases(model).get(registry.CHAMPION)
        expected = None if recorded is None else recorded["version"]
        if champion is None or champion == expected:
            return []
        return [
            status.Finding(
                kind="alias_not_deployed",
                detail=(
                    f"the champion alias points at v{champion}, which "
                    f"the runtime has not confirmed (confirmed: "
                    f"{expected})"
                ),
            )
        ]

    def journal(
        self, model: str, environment: str, recorded: dict[str, Any] | None
    ) -> list[status.Finding]:
        """Checks that the ledger's last confirmed event matches the registry.

        Args:
            model: Model name.
            environment: Environment name.
            recorded: What the registry records as running there, or None when
                it records nothing.

        Returns:
            A `ledger_missing` or `ledger_disagrees` finding, or nothing when
            there is no ledger or it agrees.
        """
        if self.ledger is None:
            return []
        event = self.recall(model, environment)
        if event is None and recorded is not None:
            return [
                status.Finding(
                    kind="ledger_missing",
                    detail="the ledger has no confirmed deployment event",
                )
            ]
        if event is not None and (
            recorded is None
            or (event["version"], event["revision"], event["image_digest"])
            != (
                recorded["version"],
                recorded["revision"],
                recorded["image_digest"],
            )
        ):
            return [
                status.Finding(
                    kind="ledger_disagrees",
                    detail=(
                        f"the ledger's last event is v{event['version']} "
                        f"{event['revision']}"
                    ),
                )
            ]
        return []

    def reconcile(
        self,
        model: str,
        environment: str,
        seen: observation.Observation,
    ) -> status.Reconciliation:
        """Compares the registry and the ledger with a platform observation.

        Every disagreement is a finding; none is repaired. The finding kinds
        are `no_registry_record`, `revision_mismatch`, `digest_mismatch`,
        `traffic_split`, `state_mismatch`, `not_ready`, `alias_not_deployed`,
        `ledger_missing` and `ledger_disagrees`.

        Args:
            model: Model name.
            environment: Environment name.
            seen: What the platform reports.

        Returns:
            The report listing every disagreement; consistent if there is none.
        """
        findings: list[status.Finding] = []
        recorded = self.environment(model, environment)
        if recorded is None:
            findings.append(
                status.Finding(
                    kind="no_registry_record",
                    detail=(
                        f"the platform runs {seen.image_digest} but the "
                        f"registry records no deployment of {model} in "
                        f"{environment}"
                    ),
                )
            )
        else:
            findings.extend(self.compare(model, environment, recorded, seen))
        if not seen.ready:
            findings.append(
                status.Finding(
                    kind="not_ready",
                    detail="the platform does not report ready",
                )
            )
        if environment == status.PRODUCTION_ENVIRONMENT:
            findings.extend(self.crown(model, recorded))
        findings.extend(self.journal(model, environment, recorded))
        logger.info(
            "reconciled %s in %s: %d findings",
            model,
            environment,
            len(findings),
        )
        return status.Reconciliation(
            model=model, environment=environment, findings=tuple(findings)
        )
