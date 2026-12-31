"""Keys and revocations fetched over the network, with a local server."""

import contextlib
import http.server
import json
import threading

import pytest

from scmle.contracts import errors
from scmle.security import jwt
from scmle.security import remote
from scmle.security import tokens
from tests import support_identity


class Documents:
    """What the stand-in identity provider serves, and how often."""

    def __init__(self):
        self.routes = {}
        self.hits = {}
        self.broken = False


class TestSecurityRemote:
    """The security remote tests."""

    @staticmethod
    @contextlib.contextmanager
    def serve(documents):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                documents.hits[self.path] = documents.hits.get(self.path, 0) + 1
                body = documents.routes.get(self.path)
                if documents.broken or body is None:
                    self.send_response(503 if documents.broken else 404)
                    self.end_headers()
                    return
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, message_format, *args):
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @staticmethod
    def provider(base, documents, keys=("k1",)):
        documents.routes["/.well-known/openid-configuration"] = {
            "issuer": base,
            "jwks_uri": f"{base}/jwks.json",
        }
        documents.routes["/jwks.json"] = {
            "keys": [
                support_identity.SupportIdentity.rsa_jwk(name, f"rs-{name}")
                for name in keys
            ]
        }

    def test_discovery_reads_the_jwks_uri_of_the_named_issuer(self):
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            found = remote.Fetcher().discover(base, http=True)
            assert found["jwks_uri"] == f"{base}/jwks.json"

    def test_discovery_refuses_a_document_for_another_issuer(self):
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            documents.routes["/.well-known/openid-configuration"]["issuer"] = (
                "https://evil.test"
            )
            with pytest.raises(errors.ConfigError):
                remote.Fetcher().discover(base, http=True)

    def test_plain_http_and_other_schemes_are_refused_by_default(self):
        for url in ("http://127.0.0.1:1/x", "file:///etc/passwd", "ftp://x/y"):
            with pytest.raises(errors.ConfigError):
                remote.Fetcher()(url)

    def test_a_fetch_failure_or_a_non_json_body_is_a_config_error(self):
        documents = Documents()
        with self.serve(documents) as base:
            with pytest.raises(errors.ConfigError):
                remote.Fetcher()(f"{base}/missing", http=True)
            documents.routes["/text"] = "not an object"
            assert remote.Fetcher()(f"{base}/text", http=True) == (
                "not an object"
            )
            documents.broken = True
            with pytest.raises(errors.ConfigError):
                remote.Fetcher()(f"{base}/jwks.json", http=True)

    def test_a_verifier_accepts_a_token_signed_by_a_fetched_key(self):
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            keys = remote.Keystore(f"{base}/jwks.json", clock=clock, http=True)
            check = jwt.Verifier(
                keys,
                support_identity.ISSUER,
                support_identity.AUDIENCE,
                clock=clock,
            )
            token = support_identity.SupportIdentity.rs256_token(
                "k1",
                "rs-k1",
                support_identity.SupportIdentity.claims_at(clock.now),
            )
            assert check.verify(token).key_id == "rs-k1"

    def test_the_key_set_is_cached_until_the_ttl_and_then_refreshed(self):
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            keys = remote.Keystore(
                f"{base}/jwks.json", ttl=60, clock=clock, http=True
            )
            keys.get("rs-k1")
            keys.get("rs-k1")
            assert documents.hits["/jwks.json"] == 1
            clock.now += 61
            keys.get("rs-k1")
            assert documents.hits["/jwks.json"] == 2

    def test_rotation_is_picked_up_for_an_unknown_kid_but_not_every_call(self):
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents, keys=("k1",))
            keys = remote.Keystore(
                f"{base}/jwks.json",
                ttl=3600,
                cooldown=10,
                clock=clock,
                http=True,
            )
            self.provider(base, documents, keys=("k1", "k2"))
            with pytest.raises(tokens.TokenError):
                keys.get("rs-k2")  # inside min_refresh: no new fetch
            assert documents.hits["/jwks.json"] == 1
            clock.now += 11
            assert keys.get("rs-k2").kid == "rs-k2"
            assert documents.hits["/jwks.json"] == 2

    def test_a_key_set_that_cannot_be_fetched_fails_closed_after_max_stale(
        self, caplog
    ):
        # Enforces website/src/pages/docs/security.astro:88.
        # Enforces website/src/pages/docs/tenant-isolation.astro:51.
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            keys = remote.Keystore(
                f"{base}/jwks.json",
                ttl=60,
                staleness=300,
                clock=clock,
                http=True,
            )
            documents.broken = True
            clock.now += 100  # past the ttl, inside max_stale: the cache serves
            with caplog.at_level("WARNING", logger=remote.__name__):
                assert keys.get("rs-k1").kid == "rs-k1"
            # ERR-16: the failed refresh used to be invisible until max_stale.
            assert any(
                "did not refresh" in r.getMessage() for r in caplog.records
            )
            clock.now += 400  # past max_stale: nothing is trusted
            with pytest.raises(tokens.TokenError) as raised:
                keys.get("rs-k1")
            assert raised.value.reason == remote.KEYS_UNAVAILABLE

    def test_the_first_fetch_must_succeed(self):
        documents = Documents()
        with self.serve(documents) as base, pytest.raises(errors.ConfigError):
            remote.Keystore(f"{base}/jwks.json", http=True)

    @staticmethod
    def revoke(documents, **fields):
        documents.routes["/revoked.json"] = {
            "tokens": [],
            "subjects": [],
            "key_ids": [],
            **fields,
        }

    def test_two_replicas_see_a_revocation_within_the_ttl(self):
        # Enforces website/src/pages/docs/tenant-isolation.astro:51.
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            self.revoke(documents)
            replicas = []
            for ignored in range(2):
                keys = remote.Keystore(
                    f"{base}/jwks.json", clock=clock, http=True
                )
                lists = remote.Revocations(
                    f"{base}/revoked.json", ttl=30, clock=clock, http=True
                )
                replicas.append(
                    jwt.Verifier(
                        keys,
                        support_identity.ISSUER,
                        support_identity.AUDIENCE,
                        revocations=lists,
                        clock=clock,
                    )
                )
            token = support_identity.SupportIdentity.rs256_token(
                "k1",
                "rs-k1",
                support_identity.SupportIdentity.claims_at(clock.now),
            )
            assert all(r.verify(token).subject == "alice" for r in replicas)
            self.revoke(documents, subjects=["alice"])
            assert all(
                r.verify(token) for r in replicas
            )  # cached, not yet seen
            clock.now += 31
            for replica in replicas:
                with pytest.raises(tokens.TokenError) as raised:
                    replica.verify(token)
                assert raised.value.reason == tokens.REVOKED

    def test_a_revocation_source_that_stays_down_stops_accepting_tokens(self):
        # Enforces website/src/pages/docs/security.astro:88.
        # Enforces website/src/pages/docs/tenant-isolation.astro:51.
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            self.provider(base, documents)
            self.revoke(documents)
            keys = remote.Keystore(f"{base}/jwks.json", clock=clock, http=True)
            lists = remote.Revocations(
                f"{base}/revoked.json",
                ttl=30,
                staleness=120,
                clock=clock,
                http=True,
            )
            check = jwt.Verifier(
                keys,
                support_identity.ISSUER,
                support_identity.AUDIENCE,
                revocations=lists,
                clock=clock,
            )
            first = support_identity.SupportIdentity.rs256_token(
                "k1",
                "rs-k1",
                support_identity.SupportIdentity.claims_at(clock.now),
            )
            assert check.verify(first).subject == "alice"  # the list is fetched
            documents.broken = True
            clock.now += 60  # stale but inside max_stale: still served
            token = support_identity.SupportIdentity.rs256_token(
                "k1",
                "rs-k1",
                support_identity.SupportIdentity.claims_at(clock.now),
            )
            assert check.verify(token).subject == "alice"
            clock.now += 200
            fresh = support_identity.SupportIdentity.rs256_token(
                "k1",
                "rs-k1",
                support_identity.SupportIdentity.claims_at(clock.now),
            )
            with pytest.raises(tokens.TokenError) as raised:
                check.verify(fresh)
            assert raised.value.reason == tokens.REVOCATION_UNAVAILABLE

    def test_a_malformed_revocation_document_is_refused(self):
        clock = support_identity.Clock()
        documents = Documents()
        with self.serve(documents) as base:
            documents.routes["/revoked.json"] = ["not", "an", "object"]
            with pytest.raises(errors.ConfigError):
                remote.Revocations(
                    f"{base}/revoked.json", clock=clock, http=True
                )()
