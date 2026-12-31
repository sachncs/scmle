"""The prediction service behind the gateway: scopes, tenants, limits, audit."""

import json
import pathlib
import re
import shutil
import urllib.error
import urllib.request

import pytest

from scmle.contracts import errors
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import verify
from scmle.governance import deployment_ledger
from scmle.security import access
from scmle.security import audit
from scmle.security import jwt
from scmle.security import tokens
from scmle.serving import runtime
from scmle.serving import server
from tests import support_identity

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "security-test-signing-key-31c9"
# Hex digests in the log can contain short words, so the rejected credential
# must be a string no digest can contain.
BAD_TOKEN = "not-a-token-zz"


class TestSecurityService:
    """The security service tests."""

    @pytest.fixture(scope="module")
    def reference(self):
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        return parity.Model(spec=golden.spec).handwrite()

    @staticmethod
    def make_gateway(clock, **options):
        check = jwt.Verifier(
            tokens.Keystore(
                [
                    tokens.Key.jwk(
                        support_identity.SupportIdentity.hs_jwk("hs-1")
                    ),
                    tokens.Key.jwk(
                        support_identity.SupportIdentity.rsa_jwk("k1", "rs-1")
                    ),
                ]
            ),
            support_identity.ISSUER,
            support_identity.AUDIENCE,
            clock=clock,
        )
        log = audit.Log.open(None, clock=clock)
        return access.Gateway(check, audit=log, **options)

    @staticmethod
    def bearer(clock, **claims):
        return tokens.Symmetric(
            kid="hs-1", secret=support_identity.HS_SECRET
        ).sign(support_identity.SupportIdentity.claims_at(clock.now, **claims))

    @staticmethod
    def call(base, path, token=None, payload=None):
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(base + path, data, headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                return (
                    reply.status,
                    json.loads(reply.read()),
                    dict(reply.headers),
                )
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read()), dict(error.headers)

    @pytest.fixture
    def service(self, reference):
        clock = support_identity.Clock()
        gateway = self.make_gateway(clock, tenant="acme")
        adapter = server.Service(reference, gateway=gateway)
        adapter.start()
        try:
            yield adapter, gateway, clock
        finally:
            adapter.stop()

    @staticmethod
    def record_of(reference):
        return [dict.fromkeys(reference.features, 0.5)]

    def test_probes_are_public_and_everything_else_needs_a_token(self, service):
        # Enforces docs/TENANT_ISOLATION.md:23.
        # Enforces README.md:293.
        # Enforces website/src/pages/docs/tenant-isolation.astro:29.
        # Enforces website/src/pages/docs/threat-model.astro:19.
        # Enforces website/src/pages/docs/operations.astro:8.
        adapter, ignored, clock = service
        assert self.call(adapter.address, "/livez")[0] == 200
        assert self.call(adapter.address, "/readyz")[0] == 200
        for path in ("/health", "/schema"):
            status, body, headers = self.call(adapter.address, path)
            assert status == 401 and body["error"] == "authentication required"
            assert headers["WWW-Authenticate"].startswith("Bearer")
        assert (
            self.call(adapter.address, "/predict", None, {"records": []})[0]
            == 401
        )
        assert (
            self.call(adapter.address, "/health", self.bearer(clock))[0] == 200
        )

    def test_predict_works_with_the_scope_and_not_without(
        self, service, reference
    ):
        # Enforces website/src/pages/docs/threat-model.astro:19.
        adapter, ignored, clock = service
        payload = {"records": self.record_of(reference)}
        ok = self.call(adapter.address, "/predict", self.bearer(clock), payload)
        assert ok[0] == 200 and ok[1]["record_count"] == 1
        read_only = self.bearer(clock, scope="model:read")
        status, body, ignored = self.call(
            adapter.address, "/predict", read_only, payload
        )
        assert status == 403 and body["error"] == "forbidden"

    def test_error_bodies_never_say_why(self, service, reference):
        # Enforces docs/TENANT_ISOLATION.md:61.
        # Enforces docs/SERVICE_SLO.md:29.
        # Enforces website/src/pages/docs/service.astro:50.
        # Enforces website/src/pages/docs/tenant-isolation.astro:35.
        # Enforces website/src/pages/docs/threat-model.astro:20.
        adapter, ignored, clock = service
        payload = {"records": self.record_of(reference)}
        bodies = []
        for token in (
            self.bearer(clock, exp=int(clock.now) - 3600),
            self.bearer(clock, aud="x"),
            self.bearer(clock) + "tamper",
            "garbage",
            None,
        ):
            status, body, ignored = self.call(
                adapter.address, "/predict", token, payload
            )
            assert status == 401
            bodies.append({k: v for k, v in body.items() if k != "request_id"})
        assert all(b == bodies[0] for b in bodies)
        text = json.dumps(bodies[0])
        for word in ("expired", "audience", "signature", "hs-1", "issuer"):
            assert word not in text

    def test_a_token_of_another_tenant_is_forbidden(self, service, reference):
        # Enforces docs/TENANT_ISOLATION.md:11 and docs/TENANT_ISOLATION.md:28.
        # Enforces website/src/pages/docs/tenant-isolation.astro:30.
        # Enforces website/src/pages/docs/tenant-isolation.astro:22.
        adapter, gateway, clock = service
        payload = {"records": self.record_of(reference)}
        other = self.bearer(clock, tenant="globex")
        assert self.call(adapter.address, "/predict", other, payload)[0] == 403
        none = self.bearer(clock, tenant=None)
        assert self.call(adapter.address, "/predict", none, payload)[0] == 403
        reasons = [
            r["body"]["reason"] for r in gateway.audit.rows(audit.ACCESS)
        ]
        assert reasons == ["tenant_mismatch", "tenant_mismatch"]

    def test_the_rate_limit_answers_429_with_retry_after(self, reference):
        # Enforces website/src/pages/docs/threat-model.astro:21.
        clock = support_identity.Clock()
        ticks = support_identity.Clock(0.0)
        gateway = self.make_gateway(
            clock, limiter=access.Limiter(1.0, 2, clock=ticks)
        )
        adapter = server.Service(reference, gateway=gateway)
        adapter.start()
        try:
            token = self.bearer(clock)
            codes = [
                self.call(adapter.address, "/health", token)[0]
                for ignored in range(3)
            ]
            assert codes == [200, 200, 429]
            status, ignored, headers = self.call(
                adapter.address, "/health", token
            )
            assert status == 429 and int(headers["Retry-After"]) >= 1
            ticks.now += 2.0
            assert self.call(adapter.address, "/health", token)[0] == 200
        finally:
            adapter.stop()

    def test_guessing_credentials_is_slowed(self, reference):
        # Enforces website/src/pages/docs/threat-model.astro:21.
        clock = support_identity.Clock()
        ticks = support_identity.Clock(0.0)
        gateway = self.make_gateway(
            clock, throttle=access.Limiter(1.0, 3, clock=ticks)
        )
        adapter = server.Service(reference, gateway=gateway)
        adapter.start()
        try:
            codes = [
                self.call(adapter.address, "/health", f"guess{n}")[0]
                for n in range(5)
            ]
            assert codes == [401, 401, 401, 429, 429]
        finally:
            adapter.stop()

    def test_the_request_size_limit_still_applies_behind_the_gateway(
        self,
        reference,
    ):
        # Enforces website/src/pages/docs/threat-model.astro:21.
        clock = support_identity.Clock()
        adapter = server.Service(
            reference, gateway=self.make_gateway(clock), payload=64
        )
        adapter.start()
        try:
            big = {"records": self.record_of(reference) * 20}
            assert (
                self.call(adapter.address, "/predict", self.bearer(clock), big)[
                    0
                ]
                == 413
            )
        finally:
            adapter.stop()

    def test_audit_records_activation_access_and_admin_in_a_valid_chain(
        self, reference, tmp_path
    ):
        # Enforces docs/TENANT_ISOLATION.md:64.
        # Enforces website/src/pages/docs/tenant-isolation.astro:36.
        clock = support_identity.Clock()
        path = tmp_path / "audit.jsonl"
        log = audit.Log.open(path, clock=clock)
        check = jwt.Verifier(
            tokens.Keystore(
                [
                    tokens.Key.jwk(
                        support_identity.SupportIdentity.hs_jwk("hs-1")
                    )
                ]
            ),
            support_identity.ISSUER,
            support_identity.AUDIENCE,
            clock=clock,
        )
        gateway = access.Gateway(check, audit=log)
        adapter = server.Service(reference, gateway=gateway)
        adapter.start()
        try:
            self.call(adapter.address, "/health", self.bearer(clock))
            self.call(adapter.address, "/health", BAD_TOKEN)
        finally:
            adapter.stop()
        gateway.rotate(
            tokens.Keystore(
                [
                    tokens.Key.jwk(
                        support_identity.SupportIdentity.rsa_jwk("k1", "rs-2")
                    )
                ]
            ),
            actor="ops",
            reason="scheduled",
        )
        loaded = deployment_ledger.Ledger.load(path)
        rows = [r["body"] for r in loaded.rows if r["kind"] == "audit"]
        assert [r["event"] for r in rows] == [
            "activation",
            "access",
            "access",
            "admin",
        ]
        assert rows[0]["artifact_digest"] == adapter.digest
        assert rows[1]["outcome"] == "allowed" and rows[1]["actor"] == "alice"
        assert rows[2]["outcome"] == "denied"
        assert rows[2]["reason"] == "malformed"
        assert rows[3]["kids_before"] == ["hs-1"] and rows[3]["kids_after"] == [
            "rs-2"
        ]
        assert "Bearer" not in path.read_text() and BAD_TOKEN not in json.dumps(
            rows[2:3]
        )

    def test_an_edited_audit_row_breaks_the_chain(self, tmp_path):
        # Enforces docs/TENANT_ISOLATION.md:84.
        # Enforces website/src/pages/docs/tenant-isolation.astro:45.
        log = audit.Log.open(tmp_path / "a.jsonl")
        log.admin("ops", "one")
        log.admin("ops", "two")
        lines = (tmp_path / "a.jsonl").read_text().splitlines()
        lines[1] = lines[1].replace('"one"', '"uno"')
        (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
        with pytest.raises(deployment_ledger.MisuseError):
            deployment_ledger.Ledger.load(tmp_path / "a.jsonl")

    def test_a_failed_activation_is_audited(self, tmp_path):
        clock = support_identity.Clock()
        gateway = self.make_gateway(clock)

        def failing(readiness):
            raise errors.ArtifactError("bundle is tampered with")

        adapter = server.Service(loader=failing, gateway=gateway)
        adapter.start()
        try:
            adapter.loading.join(10)
        finally:
            adapter.stop()
        row = gateway.audit.rows(audit.ACTIVATION)[0]["body"]
        assert row["outcome"] == "denied" and "tampered" in row["reason"]

    def test_no_unauthenticated_server_can_listen_beyond_loopback(
        self, reference
    ):
        # Enforces docs/TENANT_ISOLATION.md:108.
        # Enforces docs/API_STABILITY.md:214.
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:192.
        # Enforces README.md:293.
        # Enforces website/src/learn/what-scmle-cannot-do.html:46-47.
        # Enforces website/src/pages/docs/api-stability.astro:75.
        # Enforces website/src/pages/docs/architecture.astro:102.
        # Enforces website/src/pages/docs/tenant-isolation.astro:55.
        # Enforces website/src/pages/docs/threat-model.astro:19.
        with pytest.raises(errors.ConfigError, match="without authentication"):
            server.Service(reference, host="0.0.0.0")  # nosec B104
        for host in ("127.0.0.1", "::1", "localhost"):
            server.Service(reference, host=host)
        clock = support_identity.Clock()
        server.Service(
            reference,
            host="0.0.0.0",
            gateway=self.make_gateway(clock),  # nosec B104
        )

    def test_the_runtime_default_host_needs_authentication(self):
        # Enforces docs/TENANT_ISOLATION.md:108.
        # Enforces website/src/pages/docs/tenant-isolation.astro:55.
        plain = runtime.Settings(environ={}).service()
        assert plain["host"] == "0.0.0.0" and plain["gateway"] is None  # nosec B104
        with pytest.raises(errors.ConfigError, match="without authentication"):
            access.Address(host=plain["host"]).insist(plain["gateway"])
        secured = runtime.Settings(
            environ={
                "SCMLE_AUTH_HS256_SECRET": support_identity.HS_SECRET.decode(),
                "SCMLE_AUTH_ISSUER": support_identity.ISSUER,
                "SCMLE_AUTH_AUDIENCE": support_identity.AUDIENCE,
                "SCMLE_TENANT": "acme",
            }
        ).service()
        access.Address(host=secured["host"]).insist(secured["gateway"])
        assert secured["gateway"].tenant == "acme"

    def test_authentication_settings_need_an_issuer_and_audience(self):
        with pytest.raises(errors.ConfigError, match="ISSUER"):
            access.Gateway.assemble(
                {"SCMLE_AUTH_HS256_SECRET": support_identity.HS_SECRET.decode()}
            )
        assert access.Gateway.assemble({}) is None

    def test_the_shipped_compose_file_publishes_no_port_and_secures_the_apis(
        self,
    ):
        # Enforces docs/TENANT_ISOLATION.md:108.
        # Enforces website/src/pages/docs/tenant-isolation.astro:42.
        text = (ROOT / "compose.yaml").read_text(encoding="utf-8")
        assert not re.search(r"^\s*ports:", text, re.MULTILINE)
        demo = (ROOT / "deploy" / "local" / "demo.env").read_text()
        for name in ("SCMLE_AUTH_HS256_SECRET", "SCMLE_AUTH_ISSUER"):
            assert name in demo
        services = re.split(
            r"\n  (?=[a-z-]+:\n)", text.split("services:", 1)[1]
        )
        for block in services:
            if "serve.py" in block:
                assert "demo.env" in block, block.splitlines()[0]

    def test_the_generated_image_does_not_turn_authentication_off(
        self, reference, tmp_path
    ):
        # Enforces website/src/pages/docs/tenant-isolation.astro:55.
        folder = tmp_path / "svc"
        packaging.Service.scaffold(reference, folder, key=KEY)
        for name in ("Dockerfile", "serve.py", "README.md"):
            text = (folder / name).read_text(encoding="utf-8").lower()
            assert "auth_disabled" not in text and "no-auth" not in text

    def test_a_tampered_artifact_never_loads_in_production(
        self, reference, tmp_path
    ):
        folder = tmp_path / "svc"
        packaging.Service.scaffold(reference, folder, key=KEY)
        environ = {"SCMLE_ENV": "production", "SCMLE_SIGNING_KEY": KEY}
        assert verify.Verified.inspect(folder, environ).signed
        for name in (
            "model/pipeline.joblib",
            "requirements.lock",
            "provenance.json",
        ):
            copy = tmp_path / ("copy-" + name.replace("/", "-"))
            shutil.copytree(folder, copy)
            path = copy / name
            if name == "provenance.json":
                document = json.loads(path.read_text(encoding="utf-8"))
                document["statement"]["predicate"]["builder"] = "someone-else"
                path.write_text(json.dumps(document), encoding="utf-8")
            else:
                with path.open("ab") as handle:
                    handle.write(b"\n ")
            with pytest.raises(errors.ArtifactError):
                verify.Verified.inspect(copy, environ)
        wrong = {**environ, "SCMLE_SIGNING_KEY": "another-key-entirely-0000"}
        with pytest.raises(errors.ArtifactError):
            verify.Verified.inspect(folder, wrong)

    def test_the_modality_service_is_gated_the_same_way(self, tmp_path):
        # Enforces docs/API_STABILITY.md:214.
        # Enforces website/src/pages/docs/api-stability.astro:75.
        from scmle.api import project
        from scmle.serving import modality
        from tests.unit import test_modality_serving

        reference = test_modality_serving.ModalityServing.adapter()
        predictor = project.Modality(
            reference,
            test_modality_serving.KEY,
            experimental_opt_in=True,
            directory=tmp_path,
        ).run(test_modality_serving.BUDGET)
        open_host = modality.Service(
            predictor,
            test_modality_serving.DocumentDecoder(),
            host="0.0.0.0",  # nosec B104
        )
        with pytest.raises(errors.ConfigError, match="without authentication"):
            open_host.start()
        clock = support_identity.Clock()
        service = modality.Service(
            predictor, test_modality_serving.DocumentDecoder()
        )
        service.protect(self.make_gateway(clock))
        service.start()
        try:
            assert self.call(service.address, "/livez")[0] == 200
            assert self.call(service.address, "/health")[0] == 401
            assert (
                self.call(service.address, "/health", self.bearer(clock))[0]
                == 200
            )
            payload = {"samples": []}
            assert (
                self.call(service.address, "/predict", None, payload)[0] == 401
            )
            assert (
                self.call(
                    service.address, "/predict", self.bearer(clock), payload
                )[0]
                == 422
            )
        finally:
            service.stop()
