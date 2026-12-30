"""Authorization for the prediction service: scopes, tenant, rate limits.

`Gateway.check` is the one decision point. It runs before a request body is
read and answers with a `Principal` or raises `DeniedError`. Whatever the
cause, the body a caller sees is the one `DeniedError.body` returns: a fixed
message per status (401, 403, 429), with no reason, key id, claim or token
fragment in it. The precise reason goes to the audit log, which the caller
cannot read.

Probe paths (`/livez`, `/readyz`) are public by design: they disclose only
liveness and readiness. Every other path needs a token with the scope the
route table names; a path missing from the table is denied.

Tenant isolation: see `docs/TENANT_ISOLATION.md`. The tenant a verified
token names also confines storage: `Gateway.confine` hands a caller only the
namespace of its own tenant (`scmle.storage.tenancy`).
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import functools
import hashlib
import ipaddress
import logging
import threading
import time
from typing import ClassVar
from typing import NoReturn
from typing import TypedDict

from scmle.contracts import errors
from scmle.security import jwt
from scmle.security import tokens
import scmle.security.audit
from scmle.storage import objectstore
from scmle.storage import tenancy

logger = logging.getLogger(__name__)

PUBLIC_PATHS = frozenset({"/livez", "/readyz"})
SCOPE_READ = "model:read"
SCOPE_PREDICT = "model:predict"
SCOPE_ADMIN = "model:admin"
DEFAULT_ROUTES: Mapping[tuple[str, str], str] = {
    ("GET", "/health"): SCOPE_READ,
    ("GET", "/schema"): SCOPE_READ,
    ("POST", "/predict"): SCOPE_PREDICT,
    ("POST", "/v1/predict"): SCOPE_PREDICT,
}
MAX_TRACKED_CLIENTS = 10_000


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Address:
    """The address a server binds.

    Attributes:
        host: A host name or IP address.
    """

    host: str

    def local(self) -> bool:
        """Reports whether the address is reachable only from this machine.

        Returns:
            True for `localhost` and for loopback IP addresses; False for any
            other name or address, including a string that is not an IP
            address.
        """
        if self.host == "localhost":
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            # handled: non-IP host string returns False, documented
            return False

    def insist(self, gateway: "Gateway | None") -> None:
        """Refuses to expose a backend without authentication.

        A server may run without a gateway only on a loopback address.

        Args:
            gateway: The configured gateway, if any.

        Raises:
            ConfigError: If the address is reachable from other machines and
                there is no gateway.
        """
        if gateway is None and not self.local():
            raise errors.ConfigError(
                f"refusing to listen on {self.host!r} without "
                "authentication: set SCMLE_AUTH_KEYS_FILE (or "
                "SCMLE_AUTH_HS256_SECRET) with SCMLE_AUTH_ISSUER and "
                "SCMLE_AUTH_AUDIENCE, or bind a loopback address"
            )


class Body(TypedDict):
    """The fixed, caller-safe error body of a refused request.

    Attributes:
        error: The error message.
        category: The refusal's category.
    """

    error: str
    category: str


class DeniedError(errors.ScmleError):
    """A request was refused before it reached the model.

    A subclass per HTTP status names the fixed, caller-safe message and the
    response headers.

    Attributes:
        status: HTTP status (401, 403 or 429).
        message: The fixed message a caller sees.
        label: The fixed error category a caller sees.
        reason: Precise cause for the audit log; never sent to the caller.
        backoff: Seconds to wait, for 429.
        principal: The verified caller, if authentication had succeeded.
    """

    category = "auth"
    status: ClassVar[int]
    message: ClassVar[str]
    label: ClassVar[str]

    def __init__(
        self,
        reason: str,
        *,
        backoff: float | None = None,
        principal: jwt.Principal | None = None,
    ) -> None:
        """Initializes the refusal.

        Args:
            reason: Cause for the audit log.
            backoff: Seconds until the caller may retry.
            principal: The verified caller, when the refusal came after
                authentication (for the audit row).
        """
        super().__init__(self.message)
        self.principal = principal
        self.reason = reason
        self.backoff = backoff

    @property
    def body(self) -> Body:
        """The fixed, caller-safe error body."""
        return {"error": self.message, "category": self.label}

    @property
    def headers(self) -> dict[str, str]:  # handled: a 403 sends none
        """The response headers for the refusal; none by default."""
        return {}


class UnauthenticatedError(DeniedError):
    """Missing or invalid credentials (401)."""

    status = 401
    message = "authentication required"
    label = "unauthenticated"

    @property
    def headers(self) -> dict[str, str]:
        """The bearer challenge."""
        return {"WWW-Authenticate": 'Bearer realm="scmle"'}


class ForbiddenError(DeniedError):
    """A verified caller may not take this route (403)."""

    status = 403
    message = "forbidden"
    label = "forbidden"


class ThrottledError(DeniedError):
    """Too many requests, or too many failed attempts (429)."""

    status = 429
    message = "too many requests"
    label = "overloaded"

    @property
    def headers(self) -> dict[str, str]:
        """A ``Retry-After`` of `backoff` rounded up to whole seconds (>= 1)."""
        wait = max(1, int(-(-(self.backoff or 1.0) // 1)))
        return {"Retry-After": str(wait)}


class Limiter:
    """A token bucket per key, with an injectable clock.

    Each key may make `rate` requests per second on average and bursts of up to
    `burst`. State is kept in memory for at most `MAX_TRACKED_CLIENTS` keys;
    when full the least recently refilled half is dropped, which can only make
    the limiter more lenient to those keys, never lock one out.

    Attributes:
        rate: Requests per second refilled.
        burst: Bucket capacity.
        clock: Monotonic seconds.
        buckets: Level and last-refill time of each tracked key.
        lock: Guards the buckets.
    """

    def __init__(
        self,
        rate: float,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initializes the limiter.

        Args:
            rate: Requests per second refilled.
            burst: Bucket capacity.
            clock: Monotonic seconds.

        Raises:
            ConfigError: If rate is not positive or burst is less than 1.
        """
        if rate <= 0 or burst < 1:
            raise errors.ConfigError("rate and burst must be positive")
        self.rate = rate
        self.burst = burst
        self.clock = clock
        self.buckets: dict[str, tuple[float, float]] = {}
        self.lock = threading.Lock()

    def take(self, key: str) -> float | None:
        """Takes one token from the bucket of a key.

        A key seen for the first time starts with a full bucket. A refused
        call takes nothing.

        Args:
            key: The bucket to take from (for example a subject or client key).

        Returns:
            None if allowed, otherwise seconds until a token is available.
        """
        now = self.clock()
        with self.lock:
            level, stamp = self.buckets.get(key, (float(self.burst), now))
            level = min(float(self.burst), level + (now - stamp) * self.rate)
            if level >= 1.0:
                self.buckets[key] = (level - 1.0, now)
                self.trim()
                return None
            self.buckets[key] = (level, now)
            return (1.0 - level) / self.rate

    def trim(self) -> None:
        """Bounds memory by dropping the stalest half of the keys.

        Nothing is dropped while at most `MAX_TRACKED_CLIENTS` keys are tracked.
        """
        if len(self.buckets) <= MAX_TRACKED_CLIENTS:
            return
        stale = sorted(self.buckets, key=lambda name: self.buckets[name][1])
        for name in stale[: len(stale) // 2]:
            del self.buckets[name]


class Gateway:
    """Authenticates, authorizes and rate-limits requests, and audits them.

    Attributes:
        verifier: Verifies bearer tokens.
        tenant: The one tenant this deployment serves, or None.
        routes: Scope needed per `(method, path)`.
        limiter: Per-subject request limit.
        throttle: Per-client limit on failed authentication attempts.
        audit: Where decisions are recorded, or None.
    """

    def __init__(
        self,
        verifier: jwt.Verifier,
        *,
        tenant: str | None = None,
        routes: Mapping[tuple[str, str], str] = DEFAULT_ROUTES,
        limiter: Limiter | None = None,
        throttle: Limiter | None = None,
        audit: scmle.security.audit.Log | None = None,
    ) -> None:
        """Initializes the gateway.

        Args:
            verifier: Verifies bearer tokens.
            tenant: The one tenant this deployment serves. When set, a token
                whose tenant claim differs, or is absent, is refused (403).
            routes: Scope needed per `(method, path)`.
            limiter: Per-subject request limit (default 20/s, burst 40).
            throttle: Per-client limit on failed authentication
                attempts (missing or invalid credentials), so that guessing
                credentials is slowed (default 2/s, burst 10).
            audit: Where decisions are recorded.
        """
        self.verifier = verifier
        self.tenant = tenant
        self.routes = dict(routes)
        self.limiter = limiter or Limiter(20.0, 40)
        self.throttle = throttle or Limiter(2.0, 10)
        self.audit = audit

    @classmethod
    def assemble(cls, environ: Mapping[str, str]) -> "Gateway | None":
        """Builds the gateway the environment asks for.

        The keys come from `Config.keystore`. The revocation file, if named,
        is re-read on each token verification rather than here. The audit
        log is opened from the audit file (in memory if none is named).

        Args:
            environ: The environment (`SCMLE_AUTH_*`, `SCMLE_TENANT`,
                `SCMLE_AUDIT_FILE`).

        Returns:
            The gateway, or None if no key source is configured.

        Raises:
            ConfigError: If keys are configured without an issuer and audience,
                the key file or inline secret is unusable (for example an HS256
                secret under 32 bytes), `SCMLE_TENANT` is not a valid tenant
                name, or a key is bound to another tenant than `SCMLE_TENANT`.
        """
        settings = Config.load(environ)
        if not settings.configured:
            return None
        if not settings.issuer or not settings.audience:
            raise errors.ConfigError(
                "SCMLE_AUTH_ISSUER and SCMLE_AUTH_AUDIENCE are required with "
                "authentication keys"
            )
        keys = settings.keystore()
        source: Callable[[], tokens.Revocations] | None = None
        if settings.revocations:
            source = functools.partial(
                tokens.Revocations.read, settings.revocations
            )
        verifier = jwt.Verifier(
            keys, settings.issuer, settings.audience, revocations=source
        )
        log = scmle.security.audit.Log.open(settings.audit or None)
        logger.info(
            "authentication gateway assembled with %d keys", len(keys.keys)
        )
        return cls(verifier, tenant=settings.tenant or None, audit=log)

    def check(
        self,
        method: str,
        path: str,
        authorization: str | None,
        remote: str,
        request_id: str,
    ) -> jwt.Principal | None:
        """Decides whether a request may proceed.

        Args:
            method: HTTP method.
            path: Request path; anything after a ``?`` is ignored.
            authorization: The ``Authorization`` header value, if any.
            remote: The peer address.
            request_id: Request id for the audit row.

        Returns:
            The verified principal, or None for a ``GET`` of a public path
            (which is not audited). Every other decision, allowed or
            denied, is recorded in the audit log when there is one.

        Raises:
            DeniedError: With status 401, 403 or 429.
        """
        route = path.split("?", 1)[0]
        if method == "GET" and route in PUBLIC_PATHS:
            return None
        try:
            principal = self.decide(method, route, authorization, remote)
        except DeniedError as denied:
            logger.debug(
                "refused %s %s with %d: %s",
                method,
                route,
                denied.status,
                denied.reason,
            )
            if self.audit is not None:
                self.audit.access(
                    denied.principal,
                    route,
                    scmle.security.audit.DENIED,
                    denied.status,
                    denied.reason,
                    request_id,
                )
            raise
        if self.audit is not None:
            self.audit.access(
                principal,
                route,
                scmle.security.audit.ALLOWED,
                200,
                "ok",
                request_id,
            )
        return principal

    def decide(
        self,
        method: str,
        route: str,
        authorization: str | None,
        remote: str,
    ) -> jwt.Principal:
        """Decides without auditing.

        Checks in order: the credentials, the route table, the scope, the
        tenant and the caller's rate limit.

        Args:
            method: HTTP method.
            route: Request path without query string.
            authorization: The ``Authorization`` header value, if any.
            remote: The peer address.

        Returns:
            The verified caller.

        Raises:
            DeniedError: With status 401 for missing or invalid credentials,
                403 for a route not in the table, a missing scope or a tenant
                mismatch, and 429 when the caller is rate-limited or the
                client has made too many failed attempts.
        """
        token = None
        if authorization is not None:
            scheme, separator, value = authorization.partition(" ")
            if scheme.lower() == "bearer" and separator and value.strip():
                token = value.strip()
        if token is None:
            self.refuse("no_credentials", remote)
        try:
            principal = self.verifier.verify(token or "")
        except tokens.TokenError as error:
            # handled: token error goes to refuse(), which raises DeniedError
            # 401
            self.refuse(error.reason, remote)
        required = self.routes.get((method, route))
        if required is None:
            raise ForbiddenError("route_not_allowed", principal=principal)
        if required not in principal.scopes:
            raise ForbiddenError(
                f"missing_scope:{required}", principal=principal
            )
        if self.tenant is not None and principal.tenant != self.tenant:
            raise ForbiddenError("tenant_mismatch", principal=principal)
        wait = self.limiter.take(principal.subject)
        if wait is not None:
            raise ThrottledError(
                "rate_limited", backoff=wait, principal=principal
            )
        return principal

    def refuse(self, reason: str, remote: str) -> NoReturn:
        """Counts a failed authentication, then raises (429 when guessing).

        Args:
            reason: The precise cause, for the audit log.
            remote: The peer address, counted against the failure limit.

        Raises:
            UnauthenticatedError: Always, unless the client has made too many
                failed attempts.
            ThrottledError: If the client has made too many failed attempts.
        """
        # A fixed-size key, so the limiter never stores the raw address.
        client = hashlib.sha256(remote.encode()).hexdigest()[:16]
        wait = self.throttle.take(client)
        if wait is not None:
            raise ThrottledError("too_many_failures", backoff=wait)
        raise UnauthenticatedError(reason)

    def confine(
        self, store: objectstore.Depot, principal: jwt.Principal
    ) -> tenancy.Tenancy:
        """Gives a verified caller the namespace of its own tenant.

        The tenant comes from the token only. A caller of another tenant
        than the deployment's, or with no tenant, gets no store at all, so
        no key it names can reach another tenant's objects.

        Args:
            store: The shared store.
            principal: The caller `check` verified.

        Returns:
            The store confined to the caller's tenant.

        Raises:
            DeniedError: With status 403 if the caller has no tenant, its
                tenant differs from the deployment's, or the name is not a
                valid tenant name.
        """
        tenant = principal.tenant
        if tenant is None:
            raise ForbiddenError("no_tenant", principal=principal)
        if self.tenant is not None and tenant != self.tenant:
            raise ForbiddenError("tenant_mismatch", principal=principal)
        try:
            return tenancy.Tenancy(store, tenant)
        except tenancy.TenantError:
            raise ForbiddenError(
                "invalid_tenant", principal=principal
            ) from None

    def rotate(self, keys: tokens.Keystore, actor: str, reason: str) -> None:
        """Replaces the verifier's trusted keys and audits the change.

        The audit row, written only when there is an audit log, lists the
        key ids before and after.

        Args:
            keys: The new key set.
            actor: Who rotated.
            reason: Why (free text for the audit row).
        """
        previous = sorted(self.verifier.keys.keys)
        self.verifier.keys = keys
        if self.audit is not None:
            self.audit.admin(
                actor,
                "key_rotation",
                reason=reason,
                kids_before=previous,
                kids_after=sorted(keys.keys),
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Authentication settings read from the environment.

    Attributes:
        jwks: JWKS file path, or empty.
        secret: Inline HS256 secret (local or small deployments).
        issuer: Required issuer.
        audience: Required audience.
        tenant: The tenant this deployment serves, or empty.
        revocations: Revocation file path, or empty.
        audit: Audit ledger path, or empty for memory only.
    """

    jwks: str
    secret: str
    issuer: str
    audience: str
    tenant: str
    revocations: str
    audit: str

    @classmethod
    def load(cls, environ: Mapping[str, str]) -> "Config":
        """Reads the authentication variables of an environment.

        These are `SCMLE_AUTH_KEYS_FILE`, `SCMLE_AUTH_HS256_SECRET`,
        `SCMLE_AUTH_ISSUER`, `SCMLE_AUTH_AUDIENCE`, `SCMLE_TENANT`,
        `SCMLE_AUTH_REVOKED_FILE` and `SCMLE_AUDIT_FILE`.

        Args:
            environ: The environment; absent variables read as empty.

        Returns:
            The settings.
        """
        names = {
            "jwks": "SCMLE_AUTH_KEYS_FILE",
            "secret": "SCMLE_AUTH_HS256_SECRET",  # nosec B105 - a name
            "issuer": "SCMLE_AUTH_ISSUER",
            "audience": "SCMLE_AUTH_AUDIENCE",
            "tenant": "SCMLE_TENANT",
            "revocations": "SCMLE_AUTH_REVOKED_FILE",
            "audit": "SCMLE_AUDIT_FILE",
        }
        return cls(**{k: environ.get(v, "") for k, v in names.items()})

    @property
    def configured(self) -> bool:
        """Whether any key source is configured."""
        return bool(self.jwks or self.secret)

    def keystore(self) -> tokens.Keystore:
        """Loads the configured keys, checked against the tenant.

        A keys file takes precedence over an inline HS256 secret, which
        becomes the key `env`.

        Returns:
            The trusted keys.

        Raises:
            ConfigError: If the key file or inline secret is unusable (for
                example an HS256 secret under 32 bytes), the tenant is not a
                valid tenant name, or a key is bound to another tenant.
        """
        if self.jwks:
            keys = tokens.Keystore.read(self.jwks)
        else:
            keys = tokens.Keystore(
                [tokens.Symmetric(kid="env", secret=self.secret.encode())]
            )
        if self.tenant:
            try:
                tenancy.Tenant(name=self.tenant)
            except tenancy.TenantError as error:
                raise errors.ConfigError(str(error)) from error
            foreign = sorted(
                key.kid
                for key in keys.keys.values()
                if key.tenant not in (None, self.tenant)
            )
            if foreign:
                raise errors.ConfigError(
                    f"keys {foreign} are bound to another tenant than "
                    f"{self.tenant!r}"
                )
        return keys
