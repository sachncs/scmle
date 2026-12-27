"""Characterisation of the deploy package: attestations, contract, gate.

Every public function of `scmle.deploy` is called on small fixed inputs
and its result, or the error it raises, is compared with `data/*.json`.
"""

import datetime
import json
import pathlib

from scmle.deploy import attest
from scmle.deploy import base_image
from scmle.deploy import context
from scmle.deploy import contract
from scmle.deploy import control
from scmle.deploy import gate
from scmle.deploy import livetests
from scmle.deploy import lockfile
from scmle.deploy import mocks
from scmle.deploy import observation
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import provenance
from scmle.deploy import record
from scmle.deploy import release
from scmle.deploy import release_state
from scmle.deploy import verify
from scmle.deploy.contract import deployment
from scmle.deploy.contract import references
from scmle.deploy.release_state import status
from scmle.governance import deployment_ledger
from tests import support_release
from tests import support_runtime

DATA = pathlib.Path(__file__).parent / "data"
KEY = "golden-signing-key"
IMAGE = "sha256:" + "a" * 64
BUNDLE = "sha256:" + "b" * 64
NOW = "2026-11-05T10:00:00+00:00"


class Service:
    """A small service folder with the material files."""

    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "Dockerfile").write_text("FROM python:3.12\n")
        (self.root / "serve.py").write_text("print('serve')\n")
        (self.root / "requirements.txt").write_text("scmle==1.0\n")


class Spec:
    """A deployment spec with optional changes."""

    def make(self, **changes):
        values = {
            "version": "1.2.0",
            "environment": "staging",
            "image": contract.Image(
                repository="registry.example/scmle-svc", digest=IMAGE
            ),
            "bundle": contract.Bundle(
                model="churn", version="v3", digest=BUNDLE, signed=True
            ),
            "resources": contract.Resources(
                requests=contract.Quota(cpu=0.5, memory=256),
                limits=contract.Quota(cpu=1.0, memory=512),
            ),
            "config": {"PORT": "8000", "SCMLE_ENV": "staging"},
            "secrets": (
                contract.Secret(
                    name="SCMLE_SIGNING_KEY",
                    source="env",
                    locator="SIGNING_KEY_SRC",
                ),
            ),
        }
        values.update(changes)
        return contract.Deployment(**values)

    def report(self, spec, **changes):
        values = {
            "spec": spec.digest(),
            "image": spec.image.digest,
            "digest": spec.bundle.digest,
            "version": spec.bundle.version,
            "ready": True,
            "secrets": tuple(s.name for s in spec.secrets),
        }
        values.update(changes)
        return contract.Runtime(**values)


class Plane(control.Platform):
    """A platform that replays a list of observations."""

    def __init__(self, views):
        self.views = list(views)

    def observe(self):
        return self.views.pop(0)

    def deploy(self, image_digest):
        raise control.Unsupported("replay only")

    def route(self, allocation):
        raise control.Unsupported("replay only")


class TestAttest:
    """In-toto statements, signed envelopes and their files."""

    def test_statement(self, golden):
        body = attest.statement("model", BUNDLE, "urn:p", {"a": 1})
        golden.check("deploy_attest_statement", body)

    def test_envelope(self, golden):
        body = attest.statement("model", BUNDLE, "urn:p", {"a": 1})
        signed = attest.envelope(body, KEY)
        unsigned = golden.attempt(attest.envelope, body, b"")
        tampered = dict(signed, statement=dict(body, subject=[{"name": "x"}]))
        golden.check(
            "deploy_attest_envelope",
            {
                "signed": signed,
                "unsigned": golden.attempt(attest.envelope, body, None),
                "empty": unsigned,
                "authentic": attest.authenticate(signed, KEY),
                "wrong": golden.attempt(attest.authenticate, signed, "other"),
                "tampered": golden.attempt(attest.authenticate, tampered, KEY),
            },
        )

    def test_files(self, golden, tmp_path):
        folder = Service(tmp_path / "svc").root
        stamped = attest.stamp(folder, BUNDLE, "builder-1", "python@x", KEY)
        lock = {"image": "python:3.12", "digest": IMAGE}
        bound = attest.bind(folder, "sha256:" + "c" * 64, lock, KEY)
        parsed = attest.parse(folder / attest.PROVENANCE_FILE)
        body, verified = attest.authenticate(parsed, KEY)
        clean = attest.discrepancies(folder, body)
        (folder / "serve.py").write_text("changed\n")
        (folder / "Dockerfile").unlink()
        dirty = attest.discrepancies(folder, body)
        golden.check(
            "deploy_attest_files",
            {
                "stamped": stamped,
                "bound": bound,
                "verified": verified,
                "clean": clean,
                "dirty": dirty,
                "missing": golden.attempt(attest.parse, folder / "none.json"),
            },
        )

    def test_vouch(self, golden, tmp_path):
        folder = Service(tmp_path / "svc").root
        image = "sha256:" + "c" * 64
        attest.stamp(folder, BUNDLE, "builder-1", "python@x", KEY)
        lock = {"image": "python:3.12", "digest": IMAGE}
        attest.bind(folder, image, lock, KEY)
        golden.check(
            "deploy_attest_vouch",
            {
                "good": golden.attempt(attest.vouch, folder, image, KEY),
                "other": golden.attempt(attest.vouch, folder, IMAGE, KEY),
                "key": golden.attempt(attest.vouch, folder, image, "bad"),
            },
        )


class TestBaseImage:
    """Image references, registries and the base image lock."""

    def test_decompose(self, golden):
        images = [
            "python:3.12-slim",
            "library/python:3.12",
            "ghcr.io/org/app:1.0",
            "localhost:5000/app:dev",
            "python",
            "python@" + IMAGE,
        ]
        golden.check(
            "deploy_baseimage_decompose",
            {
                image: [
                    golden.attempt(base_image.decompose, image),
                    golden.attempt(base_image.pinned, image),
                ]
                for image in images
            },
        )

    def test_origin(self, golden):
        names = ["registry-1.docker.io", "localhost:5000", "ghcr.io"]
        golden.check(
            "deploy_baseimage_origin",
            {n: golden.attempt(base_image.origin, n) for n in names},
        )

    def test_resolve(self, golden, tmp_path):
        good = base_image.resolve("python:3.12", fetch=lambda image: IMAGE)
        lock = tmp_path / "lock.json"
        lock.write_text(json.dumps(good))
        placeholder = tmp_path / "placeholder.json"
        placeholder.write_text(
            json.dumps(
                {"image": "python:3.12", "digest": base_image.PLACEHOLDER}
            )
        )
        golden.check(
            "deploy_baseimage_resolve",
            {
                "good": good,
                "placeholder": golden.attempt(
                    base_image.resolve,
                    "python:3.12",
                    fetch=lambda image: base_image.PLACEHOLDER,
                ),
                "garbage": golden.attempt(
                    base_image.resolve, "python:3.12", fetch=lambda i: "x"
                ),
                "peruse": base_image.peruse(lock),
                "unresolved": golden.attempt(base_image.peruse, placeholder),
                "absent": golden.attempt(base_image.peruse, tmp_path / "no"),
            },
            masks=("resolved_at",),
        )


class TestContext:
    """The build context: ignore patterns, inclusion and secret scanning."""

    def test_scan(self, golden, tmp_path, capsys):
        root = tmp_path / "ctx"
        (root / "src").mkdir(parents=True)
        (root / ".dockerignore").write_text("*.log\nbuild/\n")
        (root / "src" / "app.py").write_text("print(1)\n")
        (root / "debug.log").write_text("noise\n")
        (root / "build").mkdir()
        (root / "build" / "x.txt").write_text("x\n")
        (root / ".env").write_text("TOKEN=abc\n")
        (root / "Dockerfile").write_text(
            "FROM python\nENV API_TOKEN=hunter2\nARG PLAIN=1\n"
        )
        (root / "id_rsa").write_text("-----BEGIN RSA PRIVATE KEY-----\n")
        (root / "notes.txt").write_text("the value s3cr3t-value is here\n")
        golden.check(
            "deploy_context_scan",
            {
                "patterns": context.patterns(root),
                "excluded": {
                    p: context.excluded(p, ["*.log", "build/"])
                    for p in ["a.log", "build/x", "src/a.py", "deep/b.log"]
                },
                "include": sorted(str(p) for p in context.include(root)),
                "scan": context.scan(root, ["s3cr3t-value"]),
                "main": golden.attempt(context.main, ["check", str(root)]),
                "output": capsys.readouterr(),
            },
        )


class TestContract:
    """The typed deployment spec and the runtime comparison."""

    def test_spec(self, golden):
        spec = Spec().make()
        golden.check(
            "deploy_contract_spec",
            {
                "dict": spec.encode(),
                "digest": spec.digest(),
                "reference": spec.image.reference,
                "roundtrip": contract.Deployment.decode(spec.encode()) == spec,
                "probes": contract.Probes().encode(),
            },
        )

    def test_refusals(self, golden):
        spec = Spec()
        cases = {
            "port": {"port": 0},
            "environment": {"environment": "moon"},
            "version": {"version": ""},
            "secret_config": {"config": {"API_TOKEN": "x"}},
            "production_unsigned": {
                "environment": "production",
                "bundle": contract.Bundle(
                    model="churn", version="v3", digest=BUNDLE, signed=False
                ),
            },
        }
        golden.check(
            "deploy_contract_refusals",
            {k: golden.attempt(spec.make, **v) for k, v in cases.items()},
        )

    def test_references(self, golden):
        values = [IMAGE, "sha256:short", 7, "", "name-1", "a" * 129, 0.5, -1]
        golden.check(
            "deploy_contract_references",
            {
                "sources": [s.value for s in references.Source],
                "environments": [e.value for e in references.Environment],
                "require": [
                    golden.attempt(references.Field(value=v, name="f").digest)
                    for v in values
                ],
                "simple": [
                    golden.attempt(
                        references.Field(value=v, name="f").identifier
                    )
                    for v in values
                ],
                "enforce": [
                    golden.attempt(references.Field(value=v, name="f").positive)
                    for v in values
                ],
            },
        )

    def test_deployment(self, golden):
        golden.check(
            "deploy_contract_deployment",
            {
                "canonize": deployment.Deployment.canonize(
                    {"b": [1, 2], "a": "é"}
                ),
                "nonsecret": [
                    golden.attempt(
                        lambda c=c: Spec().make(config=c).nonsecret()
                    )
                    for c in [
                        {"PORT": "1"},
                        {"DB_PASSWORD": "x"},
                        {"URL": "postgres://u:p@h/db"},
                    ]
                ],
                "harden": golden.attempt(Spec().make().harden),
            },
        )

    def test_runtime(self, golden):
        maker = Spec()
        spec = maker.make()
        reports = {
            "same": maker.report(spec),
            "drift": maker.report(
                spec,
                image="sha256:" + "c" * 64,
                version="v9",
                ready=False,
                secrets=("OTHER",),
                immutable=False,
                unprivileged=False,
                memory=4096,
                limit=8.0,
            ),
        }
        golden.check(
            "deploy_contract_runtime",
            {
                name: {
                    "divergences": report.divergences(spec),
                    "mounts": report.mounts(spec),
                    "diff": report.diff(spec),
                    "audit": report.audit(spec),
                }
                for name, report in reports.items()
            },
        )


class TestControl:
    """Observations of a platform and the checks against them."""

    def test_observation(self, golden):
        seen = support_release.seen(
            traffic=(
                observation.Traffic("serve:12", 90),
                observation.Traffic("serve:11", 10),
            ),
            revisions=(("serve:11", "sha256:" + "d" * 64),),
        )
        check = control.expecting("serve:12", support_release.CONTAINER, 90)
        golden.check(
            "deploy_control_observation",
            {
                "dict": seen.encode(),
                "distill": [seen.distill("serve:12"), seen.distill("serve:11")],
                "portion": [seen.portion("serve:12"), seen.portion("x")],
                "expecting": check(seen),
                "wrong": control.expecting("serve:9", IMAGE, 100)(seen),
                "bad": golden.attempt(
                    observation.Observation,
                    provider="aws",
                    service="s",
                    revision="r",
                    image_digest=IMAGE,
                    ready=True,
                    traffic=(observation.Traffic("r", 50),),
                    observed=NOW,
                ),
            },
        )

    def test_confirm(self, golden):
        ready = support_release.seen()
        later = support_release.seen(ready=False)
        policy = control.Polling(attempts=2, delay=0.0, sleep=lambda s: None)
        check = control.expecting("serve:12", support_release.CONTAINER, 100)
        golden.check(
            "deploy_control_confirm",
            {
                "ready": control.confirm(Plane([later, ready]), check, policy),
                "never": golden.attempt(
                    control.confirm, Plane([later, later]), check, policy
                ),
            },
        )


class TestGate:
    """The release gate's decisions on a recorded candidate."""

    def test_admit(self, golden):
        good = support_release.candidate("staging")
        cases = {
            "good": good,
            "unsigned": support_release.candidate(
                "staging", model=support_release.version(signed=False)
            ),
            "noscan": support_release.candidate("staging", scan=None),
            "selfapproved": support_release.candidate(
                "staging", approver="author"
            ),
            "otherimage": support_release.candidate(
                "staging",
                observation=support_release.seen(
                    image_digest=support_release.OTHER_CONTAINER
                ),
            ),
        }
        key = support_release.KEY
        golden.check(
            "deploy_gate_admit",
            {
                name: {
                    "veto": gate.veto(c, key),
                    "objections": gate.objections(c, key),
                    "audit": gate.audit(c, key),
                    "vet": gate.vet(c),
                    "absences": gate.absences(c),
                    "admit": gate.admit(c, key).encode(),
                }
                for name, c in cases.items()
            },
        )

    def test_certify(self, golden):
        staging = gate.certify(
            support_release.candidate("staging"),
            support_release.KEY,
            support_release.NOW,
        )
        production = gate.certify(
            support_release.candidate("production"),
            support_release.KEY,
            support_release.NOW,
        )
        golden.check(
            "deploy_gate_certify",
            {
                "staging": staging.encode(),
                "production": production.encode(),
            },
        )

    def test_livetests(self, golden):
        checks = support_release.run_live()
        golden.check(
            "deploy_livetests_check",
            {
                "checks": [c.encode() for c in checks],
                "bearer": [livetests.bearer("t"), livetests.bearer(None)],
                "prepare": [livetests.prepare("t"), livetests.prepare(None)],
                "wrongmodel": [
                    c.encode()
                    for c in support_release.run_live(model_digest="sha256:0")
                ],
            },
        )


class TestLockfile:
    """Requirement names, markers and the transitive closure."""

    def test_names(self, golden):
        names = ["Scikit_Learn", "zope.interface", "a-b_c.d", "NumPy"]
        markers = [
            "",
            'python_version >= "3.8"',
            'sys_platform == "win32"',
            'extra == "test"',
            'platform_system == "Linux" and python_version < "3"',
        ]
        golden.check(
            "deploy_lockfile_names",
            {
                "canonical": {n: lockfile.canonical(n) for n in names},
                "applies": {
                    m: golden.attempt(lockfile.applies, m) for m in markers
                },
            },
        )

    def test_closure(self, golden):
        graph = {
            "app": ["numpy>=1", "pandas", 'pywin32; sys_platform == "win32"'],
            "pandas": ["numpy", "python-dateutil"],
            "numpy": [],
            "python-dateutil": ["six"],
            "six": [],
        }
        versions = {"numpy": "2.0.0", "pandas": "2.2.0", "six": "1.16.0"}
        installed = {"python-dateutil": "2.9.0", "app": "0.1"}
        missing = []
        closure = lockfile.transitive(
            ["app"],
            versions=versions,
            requires=lambda name: graph.get(name, []),
            installed=lambda name: installed[name],
            unresolved=missing,
        )
        golden.check(
            "deploy_lockfile_closure",
            {
                "closure": closure,
                "unresolved": missing,
                "render": lockfile.render(closure, ["# header"]),
            },
        )


class TestMocks:
    """The local object store's path sanitising."""

    def test_sanitize(self, golden):
        raws = ["a/b.json", "/a/b", "../x", "a/../../b", "", "a//b", "%2e%2e/x"]
        golden.check(
            "deploy_mocks_sanitize",
            {r: golden.attempt(mocks.sanitize, r) for r in raws},
        )


class TestPackaging:
    """Build arguments and recipes for the service image."""

    def test_recipe(self, golden, tmp_path):
        wheel = tmp_path / "scmle-1.2.3-py3-none-any.whl"
        wheel.write_bytes(b"wheel bytes")
        base = min(base_image.PINNED)
        golden.check(
            "deploy_packaging_recipe",
            {
                "arguments": packaging.arguments(wheel),
                "bad": golden.attempt(packaging.arguments, "dist/other.whl"),
                "absent": golden.attempt(
                    packaging.arguments, tmp_path / "scmle-9-py3-none-any.whl"
                ),
                "unpinned": golden.attempt(
                    packaging.recipe, wheel, "svc:1", base="nothing:1"
                ),
                "docker": packaging.recipe(wheel, "svc:1"),
                "podman": packaging.recipe(
                    wheel,
                    "svc:1",
                    context="ctx",
                    base=base,
                    platform="linux/amd64",
                    client="podman",
                ),
            },
        )


class TestParity:
    """Golden predictions and their comparison."""

    def test_compare(self, golden):
        loaded, expected = support_release.golden()
        predictions = expected["labels"]
        probabilities = [[1 - p, p] for p in expected["probability_of_class_1"]]
        shifted = [[p + 0.01 for p in row] for row in probabilities]
        golden.check(
            "deploy_parity_compare",
            {
                "spec": loaded.spec,
                "records": len(loaded.records),
                "process": loaded.process,
                "environment": loaded.environment,
                "same": parity.compare(
                    expected, predictions, probabilities, loaded.process
                ).encode(),
                "shifted": parity.compare(
                    expected, predictions, shifted, loaded.environment
                ).encode(),
                "expect": parity.expect(loaded.spec, loaded.records),
            },
        )


class TestProvenance:
    """Content digests of bytes, manifests, folders and files."""

    def test_digests(self, golden, tmp_path):
        folder = tmp_path / "bundle"
        folder.mkdir()
        (folder / "model.bin").write_bytes(b"weights")
        manifest = {"files": {"model.bin": provenance.checksum(b"weights")}}
        (folder / provenance.MANIFEST_FILE).write_text(json.dumps(manifest))
        golden.check(
            "deploy_provenance_digests",
            {
                "checksum": provenance.checksum(b"abc"),
                "identify": provenance.identify(manifest),
                "digest": golden.attempt(provenance.digest, folder),
                "fingerprint": provenance.fingerprint(folder / "model.bin"),
                "absent": golden.attempt(provenance.digest, tmp_path / "no"),
            },
        )


class TestRecord:
    """The signed deployment record and its file."""

    def test_roundtrip(self, golden, tmp_path):
        staged = support_release.staging_record()
        path = tmp_path / "record.json"
        record.write(path, staged)
        again = record.read(path)
        golden.check(
            "deploy_record_roundtrip",
            {
                "dict": staged.encode(),
                "digest": staged.digest(),
                "verify": staged.verify(support_release.KEY),
                "wrong": staged.verify("other"),
                "same": again == staged,
                "absent": golden.attempt(record.read, tmp_path / "no.json"),
            },
        )


class TestRelease:
    """Reading release inputs back into gate objects."""

    def test_revive(self, golden, tmp_path):
        sanction = support_release.approval().encode()
        seen = support_release.seen().encode()
        path = tmp_path / "doc.json"
        path.write_text(json.dumps({"a": 1}))
        golden.check(
            "deploy_release_revive",
            {
                "revive": release.revive(sanction),
                "rebuild": release.rebuild(seen),
                "read": release.read(path),
                "absent": golden.attempt(release.read, tmp_path / "no"),
                "locate": [
                    release.locate({"scan": "s.json"}, tmp_path, "scan"),
                    release.locate({}, tmp_path, "scan"),
                ],
            },
        )


class TestStatus:
    """Release state helpers."""

    def test_status(self, golden):
        golden.check(
            "deploy_status",
            {
                "states": [s.value for s in status.State],
                "halt": golden.attempt(status.halt, 50, ["slow", "errors"]),
                "predecessor": [
                    golden.attempt(status.predecessor, None),
                    golden.attempt(
                        status.predecessor, {"version": 2, "revision": "r2"}
                    ),
                ],
                "finding": status.Finding("drift", "x").encode(),
            },
        )


class TestReleaseState:
    """Approval, promotion, rollback and reconcile on an in-memory platform."""

    def test_lifecycle(self, golden, tmp_path):
        store = support_runtime.make_registry(tmp_path / "registry")
        book = deployment_ledger.Ledger.create(
            None, charter_hash="c" * 8, policy={}, alpha_promo="1/20"
        )
        release = release_state.Registry(store, book, support_runtime.NO_WAIT)
        key = support_release.KEY
        approvals = [
            golden.attempt(
                release.approve, "churn", n, support_runtime.sanction(n), key
            )
            for n in (1, 2, 3)
        ]
        plane = support_runtime.MemoryPlane(split=True)
        steps = {
            "first": release.promote(
                "churn",
                1,
                plane,
                "production",
                support_runtime.OLD,
                signing_key=key,
            ),
            "second": release.promote(
                "churn",
                2,
                plane,
                "production",
                support_runtime.NEW,
                signing_key=key,
            ),
            "staging": release.promote(
                "churn",
                3,
                plane,
                "staging",
                support_runtime.OTHER,
                signing_key=key,
            ),
        }
        seen = plane.observe()
        reconciled = release.reconcile("churn", "staging", seen)
        rolled = release.rollback("churn", "production", plane, key)
        golden.check(
            "deploy_releasestate_lifecycle",
            {
                "approvals": approvals,
                "steps": {k: v.encode() for k, v in steps.items()},
                "states": {n: release.lookup("churn", n) for n in (1, 2, 3)},
                "aliases": store.aliases("churn"),
                "reconciled": reconciled.encode(),
                "rolled": rolled.encode(),
                "production": release.environment("churn", "production"),
                "events": [
                    {"kind": r["kind"], "body": r["body"]} for r in book.rows
                ],
                "again": release.rollback(
                    "churn", "production", plane, key
                ).encode(),
            },
            masks=(
                "at",
                "observed",
                "recorded",
                "approved",
                "changed",
                "confirmed_at",
            ),
        )


class TestCommands:
    """The deploy modules' command lines on local files."""

    def test_baseimage(self, golden, tmp_path, capsys):
        lock = tmp_path / "lock.json"
        lock.write_text(json.dumps({"image": "python:3.12", "digest": IMAGE}))
        pin = min(base_image.PINNED)
        commands = {
            "pinned": ["pinned", "--image", pin],
            "unpinned": ["pinned", "--image", "x:1"],
            "argument": ["argument", "--lock", str(lock)],
            "check": ["check", "--lock", str(lock)],
        }
        codes = {
            name: golden.attempt(base_image.main, arguments)
            for name, arguments in commands.items()
        }
        golden.check(
            "deploy_command_baseimage",
            {"codes": codes, "output": capsys.readouterr()},
        )

    def test_attest(self, golden, tmp_path, capsys):
        folder = Service(tmp_path / "svc").root
        attest.stamp(folder, BUNDLE, "builder-1", "python@x", None)
        metadata = tmp_path / "metadata.json"
        metadata.write_text(json.dumps({"containerimage.digest": IMAGE}))
        lock = tmp_path / "lock.json"
        lock.write_text(json.dumps({"image": "python:3.12", "digest": IMAGE}))
        good = attest.main(
            [
                "image",
                "--folder",
                str(folder),
                "--metadata",
                str(metadata),
                "--lock",
                str(lock),
            ]
        )
        bad = attest.main(
            [
                "image",
                "--folder",
                str(folder),
                "--metadata",
                str(lock),
                "--lock",
                str(lock),
            ]
        )
        golden.check(
            "deploy_command_attest",
            {
                "codes": [good, bad],
                "output": capsys.readouterr(),
                "written": attest.parse(folder / attest.IMAGE_ATTESTATION_FILE),
            },
        )


class TestDepot:
    """The local object store and metrics sink over HTTP."""

    def test_roundtrip(self, golden, tmp_path):
        depot = mocks.Depot(tmp_path / "store")
        depot.start()
        try:
            base = depot.address
            etag = mocks.deposit(base, "/bucket/a/model.bin", b"weights")
            body = mocks.download(base, "/bucket/a/model.bin", etag)
            wrong = golden.attempt(
                mocks.download,
                base,
                "/bucket/a/model.bin",
                "sha256:" + "0" * 64,
            )
            absent = golden.attempt(mocks.download, base, "/bucket/none")
        finally:
            depot.stop()
        golden.check(
            "deploy_mocks_depot",
            {
                "etag": etag,
                "body": body,
                "wrong": wrong,
                "absent": absent,
                "files": sorted(
                    str(p.relative_to(tmp_path))
                    for p in (tmp_path / "store").rglob("*")
                    if p.is_file()
                ),
            },
        )


class TestVerify:
    """Bundle verification before a service starts."""

    def test_refuse(self, golden):
        published = min(verify.PUBLISHED_KEYS)
        cases = [
            (None, False, False),
            (None, True, False),
            ("k", True, False),
            (published, True, False),
            (published, False, False),
            (published, True, True),
        ]
        golden.check(
            "deploy_verify_refuse",
            [golden.attempt(verify.refuse, *c) for c in cases],
        )


class TestDeferredVulnGate:
    """The vulnerability gate, recorded once its file settles."""

    def test_evaluate(self, golden):
        from scmle.deploy import vuln_gate

        report = {
            "dependencies": [
                {
                    "name": "requests",
                    "version": "2.0.0",
                    "vulns": [
                        {"id": "GHSA-1", "fix_versions": ["2.31.0"]},
                    ],
                },
                {"name": "numpy", "version": "2.0.0", "vulns": []},
            ]
        }
        policy = {
            "allow": [
                {"id": "GHSA-2", "expires": "2027-01-01", "reason": "r"},
            ]
        }
        today = datetime.date(2026, 11, 5)
        golden.check(
            "deploy_vulngate",
            {
                "interpret": golden.attempt(vuln_gate.interpret, report),
                "enforce": golden.attempt(vuln_gate.enforce, policy, today),
                "evaluate": golden.attempt(
                    vuln_gate.evaluate, report, policy, None, today
                ),
            },
        )
