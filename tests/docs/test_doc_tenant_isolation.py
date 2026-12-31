"""Guarantees of docs/TENANT_ISOLATION.md that no other test enforced."""

import json
import os
import pathlib
import time
import urllib.error
import urllib.request

import pytest

from scmle.contracts import errors
from scmle.deploy import parity
from scmle.governance import deployment_ledger
from scmle.runners import roles
from scmle.security import access
from scmle.security import audit
from scmle.security import jwt
from scmle.security import tokens
from scmle.serving import server
from scmle.storage import objectstore
from scmle.storage import tenancy
from tests import support_identity

ROOT = pathlib.Path(__file__).resolve().parents[2]
# A feature value no digest, id or timestamp of the audit file can contain.
MARKER = 0.918273645546372


class Leaky(objectstore.Disk):
    """A backend whose listing ignores the prefix it is given."""

    def catalog(self, prefix=""):
        return super().catalog("")


class TestDocTenantIsolation:
    """The doc tenant isolation tests."""

    @pytest.fixture(scope="module")
    def reference(self):
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        return parity.Model(spec=golden.spec).handwrite()

    @staticmethod
    def gateway(clock, log=None, **options):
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
        log = log or audit.Log.open(None, clock=clock)
        return access.Gateway(check, audit=log, tenant="acme", **options)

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
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    @pytest.fixture
    def service(self, reference):
        clock = support_identity.Clock()
        gate = self.gateway(clock)
        adapter = server.Service(reference, gateway=gate)
        adapter.start()
        try:
            yield adapter, gate, clock
        finally:
            adapter.stop()

    @staticmethod
    def records(reference, value=0.5):
        return [dict.fromkeys(reference.features, value)]

    @staticmethod
    def without_id(body):
        return {k: v for k, v in body.items() if k != "request_id"}

    def test_the_tenant_comes_from_the_token_not_the_request(
        self, service, reference
    ):
        """Enforces docs/TENANT_ISOLATION.md:18 (both sentences).

        A token of another tenant stays forbidden whether the request names this
        deployment's tenant in the path, the query or the body; a token of this
        tenant cannot move to another tenant by naming it either.

        Also enforces website/src/pages/docs/tenant-isolation.astro:24.
        Also enforces website/src/pages/docs/tenant-isolation.astro:22.
        """
        adapter, gate, clock = service
        payload = {"records": self.records(reference)}
        foreign = self.bearer(clock, tenant="globex")
        for path, body in (
            ("/predict", payload),
            ("/predict?tenant=acme", payload),
            ("/acme/predict", payload),
            ("/predict", {**payload, "tenant": "acme"}),
        ):
            assert self.call(adapter.address, path, foreign, body)[0] == 403, (
                path
            )
        own = self.bearer(clock)
        assert self.call(adapter.address, "/predict", own, payload)[0] == 200
        assert self.call(
            adapter.address, "/predict?tenant=globex", own, payload
        )[0] in (
            400,
            404,
        )
        assert self.call(
            adapter.address, "/predict", own, {**payload, "tenant": "globex"}
        )[0] in (400, 404)
        allowed = [
            r["body"]
            for r in gate.audit.rows(audit.ACCESS)
            if r["body"]["outcome"] == "allowed"
        ]
        assert {r["tenant"] for r in allowed} == {"acme"}

    def test_the_probes_disclose_only_liveness_readiness_and_identity(
        self, service, reference
    ):
        """Enforces docs/TENANT_ISOLATION.md:23 (what the public paths say).

        Also enforces website/src/pages/docs/tenant-isolation.astro:29.
        """
        adapter = service[0]
        status, alive = self.call(adapter.address, "/livez")
        assert status == 200
        assert set(self.without_id(alive)) <= {
            "status",
            "busy",
            "stuck",
            "misses",
        }
        status, ready = self.call(adapter.address, "/readyz")
        assert status == 200
        assert set(self.without_id(ready)) <= {
            "ready",
            "phase",
            "completed",
            "notes",
            "reason",
            "workers",
            "model_version",
            "artifact_digest",
        }
        text = json.dumps([alive, ready])
        for secret in ("acme", "hs-1", "alice", *reference.features):
            assert secret not in text

    def test_before_it_is_ready_the_probe_gives_no_model_identity(self):
        """Enforces docs/TENANT_ISOLATION.md:23 (version and digest once ready)."""

        def failing(readiness):
            raise errors.ArtifactError("bundle is tampered with")

        adapter = server.Service(
            loader=failing, gateway=self.gateway(support_identity.Clock())
        )
        adapter.start()
        try:
            adapter.loading.join(10)
            status, body = self.call(adapter.address, "/readyz")
        finally:
            adapter.stop()
        assert status == 503
        assert "model_version" not in body and "artifact_digest" not in body

    def test_refusals_use_three_fixed_messages(self, reference):
        """Enforces docs/TENANT_ISOLATION.md:60 and docs/TENANT_ISOLATION.md:61.

        A missing scope and a foreign tenant give the same 403 body, so the body
        tells neither which check failed nor whether the other tenant exists.

        Also enforces website/src/pages/docs/tenant-isolation.astro:35.
        """
        clock = support_identity.Clock()
        ticks = support_identity.Clock(0.0)
        gate = self.gateway(clock, limiter=access.Limiter(1.0, 1, clock=ticks))
        adapter = server.Service(reference, gateway=gate)
        adapter.start()
        try:
            payload = {"records": self.records(reference)}
            unauthenticated = self.call(
                adapter.address, "/predict", None, payload
            )
            scope = self.call(
                adapter.address,
                "/predict",
                self.bearer(clock, scope="model:read"),
                payload,
            )
            tenant = self.call(
                adapter.address,
                "/predict",
                self.bearer(clock, tenant="globex", sub="bob"),
                payload,
            )
            own = self.bearer(clock, sub="carol")
            self.call(adapter.address, "/health", own)
            flood = self.call(adapter.address, "/health", own)
        finally:
            adapter.stop()
        assert unauthenticated[0] == 401
        assert unauthenticated[1]["error"] == "authentication required"
        assert scope[0] == tenant[0] == 403
        assert self.without_id(scope[1]) == self.without_id(tenant[1])
        assert scope[1]["error"] == "forbidden"
        assert flood[0] == 429 and flood[1]["error"] == "too many requests"
        for body in (unauthenticated[1], scope[1], tenant[1], flood[1]):
            text = json.dumps(self.without_id(body))
            for word in ("globex", "acme", "hs-1", "scope", "tenant", "model:"):
                assert word not in text

    def test_audit_rows_carry_the_request_id_and_never_a_body(
        self, reference, tmp_path
    ):
        """Enforces docs/TENANT_ISOLATION.md:64.

        Also enforces website/src/pages/docs/tenant-isolation.astro:36.
        """
        clock = support_identity.Clock()
        path = tmp_path / "audit.jsonl"
        gate = self.gateway(clock, audit.Log.open(path, clock=clock))
        adapter = server.Service(reference, gateway=gate)
        adapter.start()
        token = self.bearer(clock)
        try:
            payload = {"records": self.records(reference, MARKER)}
            self.call(adapter.address, "/predict", token, payload)
            self.call(adapter.address, "/predict", token + "x", payload)
        finally:
            adapter.stop()
        text = path.read_text()
        assert str(MARKER) not in text and repr(MARKER)[:10] not in text
        assert token not in text and "Bearer" not in text
        loaded = deployment_ledger.Ledger.load(path)
        rows = [r["body"] for r in loaded.rows if r["kind"] == "audit"]
        access_rows = [r for r in rows if r["event"] == "access"]
        assert [r["outcome"] for r in access_rows] == ["allowed", "denied"]
        for row in access_rows:
            assert row["request_id"].startswith("srv-")
            assert row["route"] == "/predict"
        assert access_rows[0]["actor"] == "alice"

    @staticmethod
    def admin_rows(path, count):
        log = audit.Log.open(path)
        for index in range(count):
            log.admin("ops", f"step {index}")
        return path.read_text().splitlines()

    def test_the_chain_catches_edits_gaps_and_reordering_but_not_a_cut_tail(
        self,
        tmp_path,
    ):
        """Enforces docs/TENANT_ISOLATION.md:84.

        Also enforces website/src/pages/docs/tenant-isolation.astro:45.
        """
        path = tmp_path / "a.jsonl"
        lines = self.admin_rows(path, 4)
        gap = [lines[0], *lines[2:]]
        swapped = [lines[0], lines[2], lines[1], lines[3]]
        for changed in (gap, swapped):
            path.write_text("\n".join(changed) + "\n")
            with pytest.raises(deployment_ledger.MisuseError):
                deployment_ledger.Ledger.load(path)
        path.write_text("\n".join(lines[:-1]) + "\n")
        cut = deployment_ledger.Ledger.load(path)
        assert len(cut.rows) == len(lines) - 1

    def test_the_revocation_file_named_by_the_environment_is_read_per_request(
        self,
        tmp_path,
    ):
        """Enforces docs/TENANT_ISOLATION.md:105 and docs/TENANT_ISOLATION.md:81.

        Also enforces website/src/pages/docs/tenant-isolation.astro:10.
        Also enforces website/src/pages/docs/tenant-isolation.astro:44.
        """
        revoked = tmp_path / "revoked.json"
        revoked.write_text(json.dumps({"tokens": [], "subjects": []}))
        gate = access.Gateway.assemble(
            {
                "SCMLE_AUTH_HS256_SECRET": support_identity.HS_SECRET.decode(),
                "SCMLE_AUTH_ISSUER": support_identity.ISSUER,
                "SCMLE_AUTH_AUDIENCE": support_identity.AUDIENCE,
                "SCMLE_AUTH_REVOKED_FILE": str(revoked),
            }
        )
        claims = support_identity.SupportIdentity.claims_at(time.time())
        header = "Bearer " + tokens.Symmetric(
            kid="env", secret=support_identity.HS_SECRET
        ).sign(claims)

        def status():
            try:
                gate.check("GET", "/health", header, "127.0.0.1", "r")
            except access.DeniedError as denied:
                return denied.status
            return 200

        assert status() == 200
        revoked.write_text(json.dumps({"tokens": [claims["jti"]]}))
        assert status() == 401
        revoked.write_text(json.dumps({"subjects": ["someone-else"]}))
        assert status() == 200
        revoked.write_text("{ not json")
        assert status() == 401
        revoked.unlink()
        assert status() == 401

    def test_serving_and_training_roles_keep_to_their_prefixes(self, tmp_path):
        """Enforces docs/TENANT_ISOLATION.md:56.

        Also enforces website/src/pages/docs/tenant-isolation.astro:34.
        """
        inner = objectstore.Disk(str(tmp_path / "store"))
        inner.put("bundles/model/v1/manifest.json", b"{}")
        serving_store = roles.Store(inner, roles.SERVING_ROLE)
        training_store = roles.Store(inner, roles.TRAINING_ROLE)
        assert serving_store.get("bundles/model/v1/manifest.json")[0] == b"{}"
        serving_store.put("audit/trail.jsonl", b"row")
        for key in (
            "runs/r1/manifest.json",
            "artifacts/r1/checkpoint.bin",
            "bundles/model/v2/manifest.json",
        ):
            with pytest.raises(roles.DeniedError):
                serving_store.put(key, b"x")
        training_store.put("runs/r1/manifest.json", b"{}")
        training_store.put("artifacts/r1/checkpoint.bin", b"x")
        with pytest.raises(roles.DeniedError):
            training_store.get("bundles/model/v1/manifest.json")
        with pytest.raises(roles.DeniedError):
            training_store.put("bundles/model/v2/manifest.json", b"x")
        assert not inner.exists("bundles/model/v2/manifest.json")

    def test_each_tenant_reaches_only_its_own_prefix(self, tmp_path):
        """Enforces docs/TENANT_ISOLATION.md:37 (separate storage).

        A tenant's store is a namespace of the shared root that the token's
        tenant selects; no key, listing or link reaches another tenant's prefix.
        """
        clock = support_identity.Clock()
        shared = objectstore.Disk(str(tmp_path / "store"))
        tenancy.Tenancy(shared, "globex").put("bundles/m/v1.json", b"globex")
        gate = self.gateway(clock)
        principal = gate.check(
            "GET", "/health", "Bearer " + self.bearer(clock), "127.0.0.1", "r"
        )
        store = gate.confine(shared, principal)
        assert store.catalog() == []
        for key in (
            "../globex/bundles/m/v1.json",
            "tenants/globex/bundles/m/v1.json",
        ):
            with pytest.raises(objectstore.StoreError):
                store.get(key)
        store.put("bundles/m/v1.json", b"acme")
        assert shared.get("tenants/globex/bundles/m/v1.json")[0] == b"globex"
        foreign = gate.verifier.verify(self.bearer(clock, tenant="globex"))
        with pytest.raises(access.DeniedError):
            gate.confine(shared, foreign)

    def test_keys_are_relative_and_the_prefix_is_added_underneath(
        self, tmp_path
    ):
        """Enforces docs/TENANT_ISOLATION.md:40-43."""
        shared = objectstore.Disk(tmp_path / "root")
        acme = tenancy.Tenancy(shared, "acme")
        meta = acme.put("bundles/v1.json", b"acme")
        assert meta.key == "bundles/v1.json"
        assert shared.get("tenants/acme/bundles/v1.json")[0] == b"acme"
        assert [m.key for m in acme.catalog()] == ["bundles/v1.json"]
        # A key naming another namespace is never taken as the prefix.
        with pytest.raises(objectstore.StoreError):
            acme.put("tenants/globex/x.json", b"x")
        assert not shared.exists("tenants/globex/x.json")

    @pytest.mark.parametrize(
        "key",
        [
            "../globex/secret.json",
            "/tenants/globex/secret.json",
            "..\\globex\\secret.json",
            "..%2Fglobex%2Fsecret.json",
            "tenants/globex/secret.json",
        ],
        ids=["dots", "absolute", "backslash", "percent", "root"],
    )
    def test_a_crafted_key_and_a_listing_outside_are_refused(
        self, tmp_path, key
    ):
        """Enforces docs/TENANT_ISOLATION.md:43-45."""
        shared = objectstore.Disk(tmp_path / "root")
        acme = tenancy.Tenancy(shared, "acme")
        tenancy.Tenancy(shared, "globex").put("secret.json", b"globex")
        for operation in (
            lambda: acme.get(key),
            lambda: acme.put(key, b"x"),
            lambda: acme.delete(key),
        ):
            with pytest.raises(objectstore.StoreError):
                operation()
        leaky = Leaky(tmp_path / "leaky")
        tenancy.Tenancy(leaky, "globex").put("secret.json", b"globex")
        with pytest.raises(tenancy.TenantError):
            tenancy.Tenancy(leaky, "acme").catalog()

    def test_tenant_names_are_lowercase_dns_labels(self, tmp_path):
        """Enforces docs/TENANT_ISOLATION.md:46-47."""
        shared = objectstore.Disk(tmp_path / "root")
        tenancy.Tenancy(shared, "acme")
        for name in ("Acme", "ACME", "ac_me", "-acme", "acme-", "a" * 64):
            with pytest.raises(tenancy.TenantError):
                tenancy.Tenancy(shared, name)
        assert tenancy.Tenancy(shared, "a" * 63).put("x", b"1").key == "x"

    @pytest.mark.skipif(
        os.name == "nt", reason="symbolic links need privileges on Windows"
    )
    def test_a_local_store_refuses_any_path_through_a_symbolic_link(
        self, tmp_path
    ):
        """Enforces docs/TENANT_ISOLATION.md:55."""
        store = objectstore.Disk(tmp_path / "root")
        store.put("real/file.json", b"x")
        root = tmp_path / "root"
        (root / "door").symlink_to(root / "real", target_is_directory=True)
        (root / "copy.json").symlink_to(root / "real" / "file.json")
        for operation in (
            lambda: store.get("door/file.json"),
            lambda: store.put("door/new.json", b"x"),
            lambda: store.delete("door/file.json"),
            lambda: store.get("copy.json"),
            lambda: store.put("copy.json", b"y"),
        ):
            with pytest.raises(objectstore.EscapeError):
                operation()
        assert store.get("real/file.json")[0] == b"x"
