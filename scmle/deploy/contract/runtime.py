"""What a platform reports as running, its conformance and the adapter."""

import abc
import dataclasses
import logging

from scmle.contracts import errors
from scmle.deploy.contract import deployment
from scmle.deploy.contract import references

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Runtime:
    """What a platform says is running, in the spec's own terms.

    Attributes:
        spec: Digest of the spec the runtime was started from.
        image: Digest of the running image.
        digest: Digest of the running model bundle.
        version: Version of the running model.
        ready: Whether the service reports itself ready.
        secrets: Names of the secrets mounted.
        immutable: Whether the root filesystem is read-only.
        unprivileged: Whether the container runs as a non-root user.
        memory: Memory limit actually applied; None if unknown.
        limit: CPU limit actually applied; None if unknown.
    """

    __module__ = "scmle.deploy.contract"  # the path pinned signatures name

    spec: str
    image: str
    digest: str
    version: str
    ready: bool
    secrets: tuple[str, ...] = ()
    immutable: bool = True
    unprivileged: bool = True
    memory: int | None = None
    limit: float | None = None

    def __post_init__(self) -> None:
        """Validates the digests the report carries.

        Raises:
            ConfigError: If the spec, image or bundle digest is not a
                `sha256:<64 hex>` digest.
        """
        references.Field(value=self.spec, name="report.spec_digest").digest()
        references.Field(value=self.image, name="report.image_digest").digest()
        references.Field(
            value=self.digest, name="report.bundle_digest"
        ).digest()

    def divergences(self, spec: deployment.Deployment) -> list[str]:
        """Lists the differences in what runs: spec, image, bundle, readiness.

        Args:
            spec: What was meant to run.

        Returns:
            One message per difference; empty if the identity matches.
        """
        problems = []
        if self.spec != spec.digest():
            problems.append("runtime was started from a different spec")
        if self.image != spec.image.digest:
            problems.append(f"image digest {self.image} != {spec.image.digest}")
        if self.digest != spec.bundle.digest:
            problems.append(
                f"bundle digest {self.digest} != {spec.bundle.digest}"
            )
        if self.version != spec.bundle.version:
            problems.append("model version differs from the spec")
        if not self.ready:
            problems.append("service is not ready")
        return problems

    def mounts(self, spec: deployment.Deployment) -> list[str]:
        """Lists the differences in which secrets are mounted.

        Args:
            spec: What was meant to run.

        Returns:
            One message per difference; empty if the mounted secrets match.
        """
        problems = []
        expected = {secret.name for secret in spec.secrets if secret.required}
        missing = sorted(expected - set(self.secrets))
        if missing:
            problems.append(
                f"required secrets not mounted: {', '.join(missing)}"
            )
        extra = sorted(set(self.secrets) - {s.name for s in spec.secrets})
        if extra:
            problems.append(f"undeclared secrets mounted: {', '.join(extra)}")
        return problems

    def diff(self, spec: deployment.Deployment) -> list[str]:
        """Lists the differences in filesystem, user and resource limits.

        Args:
            spec: What was meant to run.

        Returns:
            One message per difference; empty if isolation and limits conform.
        """
        problems = []
        if not self.immutable:
            problems.append("root filesystem is writable")
        if not self.unprivileged:
            problems.append("container runs as root")
        if (
            self.memory is not None
            and self.memory > spec.resources.limits.memory
        ):
            problems.append("memory limit exceeds the spec")
        if self.limit is not None and self.limit > spec.resources.limits.cpu:
            problems.append("cpu limit exceeds the spec")
        return problems

    def audit(self, spec: deployment.Deployment) -> list[str]:
        """Lists every way the running service differs from the spec.

        An empty list means the platform runs exactly what the spec says. The
        comparison is on digests and limits, never on tags or names.

        Args:
            spec: What was meant to run.

        Returns:
            One message per difference; empty if the runtime conforms.
        """
        problems = [
            *self.divergences(spec),
            *self.mounts(spec),
            *self.diff(spec),
        ]
        logger.debug("runtime audit found %d differences", len(problems))
        return problems


class Provider(abc.ABC):
    """What a platform adapter implements; nothing else is provider-specific.

    Attributes:
        provider: Name of the platform, used in messages.
    """

    provider: str = ""

    @abc.abstractmethod
    def support(self) -> tuple[references.Architecture, ...]:
        """Lists the architectures the platform can run.

        Returns:
            The supported architectures.
        """

    @abc.abstractmethod
    def apply(self, spec: deployment.Deployment) -> Runtime:
        """Makes the platform run `spec` and reports what runs.

        Args:
            spec: The deployment to run.

        Returns:
            The state the platform reports after applying the spec.
        """

    @abc.abstractmethod
    def observe(self) -> Runtime:
        """Reads the running state back from the platform.

        Returns:
            The state the platform currently reports.
        """

    def deploy(self, spec: deployment.Deployment) -> Runtime:
        """Applies `spec` and refuses a platform that does not conform.

        Args:
            spec: The deployment to run.

        Returns:
            The runtime report after the spec was applied and found to conform.

        Raises:
            ConfigError: If the platform cannot run an image architecture.
            ArtifactError: If the reported state differs from the spec.
        """
        missing = set(spec.image.architectures) - set(self.support())
        if missing:
            logger.debug(
                "%s cannot run %d image architectures",
                self.provider or "adapter",
                len(missing),
            )
            raise errors.ConfigError(
                f"{self.provider or 'adapter'} cannot run "
                + ", ".join(sorted(item.value for item in missing))
            )
        report = self.apply(spec)
        problems = report.audit(spec)
        if problems:
            logger.error(
                "deployment differs from its spec in %d ways", len(problems)
            )
            raise errors.ArtifactError(
                "deployment does not match its spec: " + "; ".join(problems),
                {"problems": problems},
            )
        logger.info("%s runs the spec it was given", self.provider or "adapter")
        return report
