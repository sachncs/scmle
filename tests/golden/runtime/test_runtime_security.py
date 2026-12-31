"""Golden tests: tokens, access gateway, audit log, scanners, remote keys."""

import json
import pickle
import textwrap

import pandas

from scmle.security import access
from scmle.security import audit
from scmle.security import deserialisation
from scmle.security import jwt
from scmle.security import leaks
from scmle.security import remote
from scmle.security import tokens
from tests import support_identity

SECRET = b"k" * 40
NOW = 1_700_000_000.0


class Clock:
    """A settable clock."""

    def __init__(self, now=NOW):
        self.now = now

    def __call__(self):
        return self.now


class Fetch(remote.Fetcher):
    """A fake fetcher serving fixed JSON documents by URL."""

    def __init__(self, documents):
        self.documents = documents
        self.calls = []

    def __call__(self, url, **options):
        self.calls.append(url)
        document = self.documents[url]
        if isinstance(document, Exception):
            raise document
        return document


class Tokens:
    """Builds the tokens the tests verify."""

    @staticmethod
    def claims(**changes):
        claims = {
            "iss": "issuer",
            "aud": "service",
            "sub": "alice",
            "exp": NOW + 600,
            "iat": NOW - 10,
            "jti": "t1",
            "tenant": "acme",
            "scope": "model:read model:predict",
        }
        claims.update(changes)
        return {k: v for k, v in claims.items() if v is not None}

    @staticmethod
    def verifier(**options):
        keys = tokens.Keystore([tokens.Symmetric(kid="k1", secret=SECRET)])
        return jwt.Verifier(keys, "issuer", "service", clock=Clock(), **options)


class TestTokens:
    """Token signing and verification."""

    def test_verify(self, golden):
        verifier = Tokens.verifier(
            revocations=tokens.Revocations(tokens=["bad"], subjects=["eve"])
        )
        cases = {
            "good": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims()
            ),
            "expired": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(exp=NOW - 100)
            ),
            "future": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(nbf=NOW + 500)
            ),
            "issuer": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(iss="x")
            ),
            "audience": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(aud="x")
            ),
            "audiences": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(aud=["x", "service"])
            ),
            "nosubject": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(sub=None)
            ),
            "revoked": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(jti="bad")
            ),
            "subject": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(sub="eve")
            ),
            "unknownkey": tokens.Symmetric(kid="k9", secret=SECRET).sign(
                Tokens.claims()
            ),
            "badsignature": tokens.Symmetric(kid="k1", secret=b"z" * 40).sign(
                Tokens.claims()
            ),
            "scopes": tokens.Symmetric(kid="k1", secret=SECRET).sign(
                Tokens.claims(scope=None, scp=["a", "b"])
            ),
            "malformed": "abc.def",
            "garbage": "a.b.c",
        }
        golden.check(
            {
                "tokens": {
                    k: v for k, v in cases.items() if k in ("good", "scopes")
                },
                "results": {
                    name: golden.attempt(verifier.verify, token)
                    for name, token in cases.items()
                },
                "reasons": {
                    name: getattr(self.error(verifier, token), "reason", None)
                    for name, token in cases.items()
                },
                "short": golden.attempt(
                    tokens.Symmetric, kid="k", secret=b"short"
                ),
                "verifier": golden.attempt(
                    jwt.Verifier, Tokens.verifier().keys, "", "a"
                ),
                "emptystore": golden.attempt(tokens.Keystore, []),
            }
        )

    @staticmethod
    def error(verifier, token):
        try:
            verifier.verify(token)
        except tokens.TokenError as error:
            return error
        return None

    def test_keys(self, golden, tmp_path):
        public = [
            support_identity.SupportIdentity.rsa_jwk(name, f"rsa-{name}")
            for name in sorted(support_identity.KEYS)
        ]
        public.append(
            support_identity.SupportIdentity.hs_jwk("hs", tenant="acme", nbf=1)
        )
        document = {"keys": public}
        path = tmp_path / "jwks.json"
        path.write_text(json.dumps(document))
        store = tokens.Keystore.jwks(document)
        revoked = tmp_path / "revoked.json"
        revoked.write_text(
            json.dumps({"tokens": ["a"], "subjects": ["b"], "key_ids": ["c"]})
        )
        loaded = tokens.Revocations.read(revoked)
        key = tokens.Symmetric(
            kid="k", secret=SECRET, activation=NOW, expires=NOW + 10
        )
        name = min(support_identity.KEYS)
        rsaverifier = jwt.Verifier(
            store,
            support_identity.ISSUER,
            support_identity.AUDIENCE,
            clock=Clock(),
        )
        rs256 = support_identity.SupportIdentity.rs256_token(
            name, f"rsa-{name}", support_identity.SupportIdentity.claims_at(NOW)
        )
        golden.check(
            {
                "rs256": golden.attempt(rsaverifier.verify, rs256),
                "rs256tampered": golden.attempt(
                    rsaverifier.verify, rs256[:-6] + "AAAAAA"
                ),
                "kids": sorted(store.keys),
                "read": sorted(tokens.Keystore.read(path).keys),
                "algorithms": sorted(k.algorithm for k in store.keys.values()),
                "unknown": golden.attempt(store.get, "nope"),
                "short": golden.attempt(tokens.Symmetric, kid="k", secret=b"x"),
                "algorithm": golden.attempt(tokens.Key.kind, "none"),
                "duplicate": golden.attempt(tokens.Keystore, [key, key]),
                "early": golden.attempt(key.validate, NOW - 1),
                "valid": golden.attempt(key.validate, NOW + 1),
                "late": golden.attempt(key.validate, NOW + 11),
                "revocations": [
                    sorted(loaded.tokens),
                    sorted(loaded.subjects),
                    sorted(loaded.keys),
                ],
                "revokes": [
                    loaded.revokes({"kid": "c"}, {"sub": "z", "jti": "z"}),
                    loaded.revokes({"kid": "k"}, {"sub": "b"}),
                    loaded.revokes({"kid": "k"}, {"sub": "z", "jti": "q"}),
                ],
                "jwkerror": golden.attempt(tokens.Key.jwk, {"kty": "EC"}),
                "codec": [
                    tokens.Segment.pack(b"\x00\xffhello"),
                    tokens.Segment.pack(b"\x00\xffhello").decode(),
                    tokens.Segment("AQAB").number(),
                ],
                "badbase": golden.attempt(tokens.Segment("***").decode),
                "collect": sorted(
                    jwt.Claims(
                        mapping={
                            "scope": "a b",
                            "scp": ["c"],
                            "permissions": ["d"],
                        }
                    ).scopes()
                ),
                "quantify": [
                    jwt.Claims(mapping={"exp": 5}).number("exp"),
                    golden.attempt(
                        jwt.Claims(mapping={"exp": "x"}).number, "exp"
                    ),
                ],
                "coerce": [
                    tokens.Key.instant(3),
                    tokens.Key.instant(None),
                    golden.attempt(tokens.Key.instant, "x"),
                ],
            }
        )


class TestAccess:
    """The request gateway and limiter."""

    def test_gateway(self, golden):
        clock = Clock(0.0)
        log = audit.Log.open(None, clock=Clock())
        gateway = access.Gateway(
            Tokens.verifier(),
            tenant="acme",
            limiter=access.Limiter(1.0, 2, clock=clock),
            throttle=access.Limiter(1.0, 1, clock=clock),
            audit=log,
        )
        good = "Bearer " + tokens.Symmetric(kid="k1", secret=SECRET).sign(
            Tokens.claims()
        )
        reader = "Bearer " + tokens.Symmetric(kid="k1", secret=SECRET).sign(
            Tokens.claims(scope="model:read", sub="bob")
        )
        other = "Bearer " + tokens.Symmetric(kid="k1", secret=SECRET).sign(
            Tokens.claims(tenant="other", sub="carl")
        )
        requests = [
            ("GET", "/livez", None, "r1"),
            ("POST", "/predict", good, "r2"),
            ("POST", "/predict?x=1", good, "r3"),
            ("POST", "/predict", good, "r4"),
            ("POST", "/predict", reader, "r5"),
            ("GET", "/health", other, "r6"),
            ("GET", "/health", None, "r7"),
            ("GET", "/health", "Basic abc", "r8"),
            ("DELETE", "/unknown", good, "r9"),
        ]
        outcomes = []
        for method, path, header, request in requests:
            try:
                principal = gateway.check(
                    method, path, header, "10.0.0.1", request
                )
                outcomes.append({"allowed": principal})
            except access.DeniedError as denied:
                outcomes.append(
                    {
                        "status": denied.status,
                        "reason": denied.reason,
                        "backoff": denied.backoff,
                        "body": denied.body,
                        "headers": denied.headers,
                    }
                )
        limiter = access.Limiter(2.0, 2, clock=clock)
        takes = [limiter.take("a"), limiter.take("a"), limiter.take("a")]
        clock.now = 10.0
        takes.append(limiter.take("a"))
        gateway.rotate(
            tokens.Keystore([tokens.Symmetric(kid="k2", secret=SECRET)]),
            "ops",
            "scheduled",
        )
        golden.check(
            {
                "outcomes": outcomes,
                "takes": takes,
                "audit": log.rows(),
                "accessrows": len(log.rows(audit.ACCESS)),
                "local": {
                    h: access.Address(host=h).local()
                    for h in [
                        "127.0.0.1",
                        "localhost",
                        "::1",
                        "0.0.0.0",
                        "10.1.2.3",
                        "example.com",
                    ]
                },
                "insist": [
                    golden.attempt(
                        access.Address(host="127.0.0.1").insist, None
                    ),
                    golden.attempt(access.Address(host="0.0.0.0").insist, None),
                    golden.attempt(
                        access.Address(host="0.0.0.0").insist, gateway
                    ),
                ],
                "limiter": golden.attempt(access.Limiter, 0.0, 1),
            }
        )

    def test_assemble(self, golden, tmp_path):
        base = {"SCMLE_AUTH_HS256_SECRET": "s" * 40}
        full = {
            **base,
            "SCMLE_AUTH_ISSUER": "i",
            "SCMLE_AUTH_AUDIENCE": "a",
            "SCMLE_TENANT": "acme",
            "SCMLE_AUDIT_FILE": str(tmp_path / "audit.jsonl"),
        }
        built = access.Gateway.assemble(full)
        golden.check(
            {
                "none": access.Gateway.assemble({}),
                "config": access.Config.load(full),
                "configured": access.Config.load(full).configured,
                "missing": golden.attempt(access.Gateway.assemble, base),
                "short": golden.attempt(
                    access.Gateway.assemble,
                    {**full, "SCMLE_AUTH_HS256_SECRET": "x"},
                ),
                "tenant": golden.attempt(
                    access.Gateway.assemble,
                    {**full, "SCMLE_TENANT": "Bad Tenant!"},
                ),
                "built": [
                    built.tenant,
                    sorted(built.verifier.keys.keys),
                    built.verifier.issuer,
                    built.verifier.audience,
                    sorted(map(list, built.routes)),
                ],
            }
        )


class TestAudit:
    """The audit log."""

    def test_log(self, golden, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = audit.Log.open(path, clock=Clock())
        principal = jwt.Principal(
            subject="alice",
            tenant="acme",
            scopes=frozenset({"model:read"}),
            token="t1",
            key_id="k1",
            expires=NOW + 5,
        )
        rows = [
            log.activation("v1", "sha256:abc", note="x"),
            log.access(principal, "/predict", audit.ALLOWED, 200, "ok", "r1"),
            log.access(None, "/predict", audit.DENIED, 401, "missing", "r2"),
            log.admin("ops", "rotate", reason="why"),
        ]
        bad = golden.attempt(log.record, "nonsense")
        again = audit.Log.open(path, clock=Clock())
        golden.check(
            {
                "rows": rows,
                "bad": bad,
                "reloaded": again.rows(),
                "admin": again.rows(audit.ADMIN),
                "file": [
                    json.loads(line) for line in path.read_text().splitlines()
                ],
            }
        )


class TestDeserialisation:
    """The static deserialisation scanner."""

    def test_scan(self, golden, tmp_path):
        package = tmp_path / "pkg"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "loads.py").write_text(
            textwrap.dedent("""
            import io
            import pickle
            import joblib
            import yaml

            def raw(path):
                with open(path, "rb") as handle:
                    return pickle.load(handle)

            def trip(model):
                buffer = io.BytesIO()
                pickle.dump(model, buffer)
                buffer.seek(0)
                return pickle.load(buffer)

            def forward(path):
                return raw(path)

            def safe(text):
                return yaml.load(text, Loader=yaml.SafeLoader)

            def unsafe(text):
                return yaml.load(text)

            def jl(path):
                return joblib.load(path)
        """)
        )
        sites = deserialisation.Package(package).sites()
        out = tmp_path / "out.txt"
        golden.check(
            {
                "sites": sites,
                "verdicts": deserialisation.VERDICTS,
                "main": self.run(
                    deserialisation.Package.main, [str(package)], out
                ),
            }
        )

    @staticmethod
    def run(main, arguments, out):
        import contextlib
        import io

        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = main(arguments)
        return {"code": code, "stdout": json.loads(stream.getvalue())}


class TestLeaks:
    """The artifact leak scanner."""

    def test_scan(self, golden, tmp_path):
        frame = pandas.DataFrame(
            {
                "name": ["alice-smith", "bobby-jones", "alice-smith"],
                "colour": ["red", "red", "rare-colour"],
                "amount": [1.123456789012, 2.0, 3.5],
            }
        )
        found = leaks.Frame(frame).probes(
            {"colour": ["red"]}, secrets=["hunter2-secret"], floor=2
        )
        folder = tmp_path / "run"
        folder.mkdir()
        (folder / "model.json").write_text(
            json.dumps({"x": "alice-smith", "token": "hunter2-secret"})
        )
        (folder / "model.pkl").write_bytes(
            pickle.dumps({"amount": 1.123456789012})
        )
        (folder / "clean.txt").write_text("nothing here")
        report = leaks.Report.scan(folder, found)
        summary = report.encode()
        for finding in summary.get("findings", []):
            finding.pop("label", None)
        data = tmp_path / "data.csv"
        frame.to_csv(data, index=False)
        golden.check(
            {
                "probes": sorted(
                    [[p.kind, p.column, p.text, p.row] for p in found]
                ),
                "report": summary,
                "counts": report.counts(),
                "leaks": sorted(
                    [f.path, f.kind, f.column, f.form] for f in report.leaks()
                ),
                "precise": [
                    leaks.Real.precise(1.5),
                    leaks.Real.precise(1.123456789012),
                ],
                "long": [
                    leaks.Integer.long(12),
                    leaks.Integer.long(1234567890123),
                ],
                "missing": golden.attempt(
                    leaks.Report.scan, tmp_path / "none", []
                ),
                "main": TestDeserialisation.run(
                    leaks.Report.main,
                    [
                        str(folder),
                        "--data",
                        str(data),
                        "--secret",
                        "hunter2-secret",
                    ],
                    None,
                )["code"],
            }
        )


class TestRemote:
    """Remote key sets and revocation lists, with a fake fetcher."""

    def test_keystore(self, golden):
        clock = Clock()
        jwks = {
            "keys": [
                {
                    "kty": "oct",
                    "kid": "r1",
                    "alg": "HS256",
                    "k": tokens.Segment.pack(SECRET),
                }
            ]
        }
        fetch = Fetch(
            {
                "https://idp/.well-known/openid-configuration": {
                    "issuer": "https://idp",
                    "jwks_uri": "https://idp/jwks",
                },
                "https://idp/jwks": jwks,
                "https://idp/revoked": {
                    "tokens": ["x"],
                    "subjects": [],
                    "key_ids": [],
                },
            }
        )
        discovered = fetch.discover("https://idp")
        store = remote.Keystore("https://idp/jwks", clock=clock, fetch=fetch)
        known = store.get("r1").kid
        unknown = golden.attempt(store.get, "zz")
        clock.now += 1000
        refreshed = store.refresh()
        revocations = remote.Revocations(
            "https://idp/revoked", clock=clock, fetch=fetch
        )()
        golden.check(
            {
                "discovered": discovered,
                "known": known,
                "unknown": unknown,
                "refreshed": refreshed,
                "calls": fetch.calls,
                "revoked": sorted(revocations.tokens),
                "documents": golden.attempt(
                    tokens.Revocations.decode, {"tokens": "bad"}
                ),
                "http": golden.attempt(remote.Fetcher(), "http://idp/x"),
                "mismatch": golden.attempt(
                    Fetch(
                        {
                            "https://other/.well-known/openid-configuration": {
                                "issuer": "https://idp"
                            }
                        }
                    ).discover,
                    "https://other",
                ),
            }
        )
