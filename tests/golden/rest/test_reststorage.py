"""Golden tests for scmle.storage."""

import datetime
import sys
import types

import pytest

from scmle.contracts import experiments
from scmle.runtime import retry
from scmle.storage import conformance
from scmle.storage import objectstore
from scmle.storage import retrier
from scmle.storage import stores
from scmle.storage import tenancy
from scmle.storage import tracking
from tests.golden import extras

POSIX = pytest.mark.skipif(
    sys.platform == "win32", reason="records POSIX behaviour"
)


class TestObjects:
    """checksum, validate, partial, iso, occupied, discard, locked, direct."""

    def test_functions(self, golden, tmp_path):
        keys = [
            "a",
            "a/b.c",
            "x=1/y+2@z w",
            "",
            "/a",
            "a/",
            "a//b",
            "a/./b",
            "a/../b",
            "a\\b",
            "a%2Fb",
            ".hidden",
            "k" * 1024,
            "k" * 1025,
        ]
        present = tmp_path / "present"
        present.write_text("x", encoding="utf-8")
        leftover = tmp_path / ".put-1"
        leftover.write_text("x", encoding="utf-8")
        objectstore.Claim.discard(leftover)
        objectstore.Claim.discard(tmp_path / "never")
        target = tmp_path / "locked.bin"
        with objectstore.Disk.locked(target):
            inside = sorted(p.name for p in tmp_path.iterdir())
        link = tmp_path / "link"
        link.symlink_to(tmp_path / "real", target_is_directory=True)
        golden.check(
            {
                "checksum": [
                    objectstore.Depot.checksum(b""),
                    objectstore.Depot.checksum(b"abc"),
                ],
                "validate": {
                    key[:20] + str(len(key)): golden.attempt(
                        objectstore.Depot.validate, key
                    )
                    for key in keys
                },
                "validate_type": golden.attempt(objectstore.Depot.validate, 7),
                "partial": {
                    name: objectstore.Disk.partial(name)
                    for name in (
                        ".put-abc",
                        ".lock-x",
                        ".x.123.tmp",
                        "x.tmp",
                        ".x",
                        "plain",
                    )
                },
                "iso": [
                    objectstore.Metadata.stamp(0),
                    objectstore.Metadata.stamp(1714566600.7),
                    objectstore.Metadata.stamp(
                        datetime.datetime(
                            2024,
                            5,
                            1,
                            14,
                            30,
                            tzinfo=datetime.timezone(
                                datetime.timedelta(hours=2)
                            ),
                        )
                    ),
                ],
                "occupied": [
                    objectstore.Claim(present).occupied(FileExistsError()),
                    objectstore.Claim(present).occupied(PermissionError()),
                    objectstore.Claim(tmp_path / "no").occupied(
                        PermissionError()
                    ),
                    objectstore.Claim(present).occupied(OSError()),
                ],
                "discarded": leftover.exists(),
                "locked": inside,
                "direct": [
                    objectstore.Disk.direct(tmp_path.resolve() / "x"),
                    objectstore.Disk.direct(
                        link.resolve().parent / "link" / "x"
                    ),
                ],
                "categories": [
                    cls.category
                    for cls in (
                        objectstore.StoreError,
                        objectstore.AbsentError,
                        objectstore.ExistsError,
                        objectstore.ConflictError,
                        objectstore.MismatchError,
                        objectstore.EscapeError,
                        objectstore.TransientError,
                        tenancy.TenantError,
                    )
                ],
            }
        )

    def test_disk(self, golden, tmp_path):
        golden.place(tmp_path / "root", "<root>")
        store = objectstore.Disk(tmp_path / "root")
        first = store.put("a/one.txt", b"one")
        replaced = store.put("a/one.txt", b"uno", expected=first.version)
        created = store.put("b/two", b"two", exclusive=True)
        store.put("b/three", b"3")
        (store.root / "b" / ".put-junk").write_bytes(b"x")
        (store.root / "b" / ".three.abc.tmp").write_bytes(b"x")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret").write_bytes(b"s")
        (store.root / "c").symlink_to(outside, target_is_directory=True)
        results = {
            "location": store.location,
            "scheme": store.scheme,
            "uri": store.uri("a/one.txt"),
            "uri_bad": golden.attempt(store.uri, "../x"),
            "first": first,
            "replaced": replaced,
            "created": created,
            "get": store.get("a/one.txt"),
            "head": store.head("b/two"),
            "exists": [store.exists("b/two"), store.exists("b/none")],
            "catalog": store.catalog(),
            "catalog_prefix": store.catalog("b/"),
            "catalog_partial": store.catalog("b/t"),
            "get_missing": golden.attempt(store.get, "nothing"),
            "head_missing": golden.attempt(store.head, "nothing"),
            "absent_exists": golden.attempt(
                store.put, "b/two", b"x", exclusive=True
            ),
            "stale_version": golden.attempt(
                store.put, "a/one.txt", b"x", expected="0" * 64
            ),
            "missing_version": golden.attempt(
                store.put, "nothing", b"x", expected="0" * 64
            ),
            "both": golden.attempt(
                store.put, "z", b"x", exclusive=True, expected="v"
            ),
            "escape_link": golden.attempt(store.get, "c/secret"),
            "escape_key": golden.attempt(store.get, "a/../../x"),
            "delete_stale": golden.attempt(
                store.delete, "b/two", expected="0" * 64
            ),
        }
        store.delete("b/two", expected=created.version)
        store.delete("b/never")
        results["delete_missing_version"] = golden.attempt(
            store.delete, "b/never", expected="0" * 64
        )
        results["after"] = [meta.key for meta in store.catalog()]
        results["files"] = sorted(
            str(p.relative_to(store.root)) for p in store.root.rglob("*")
        )
        golden.check(results)

    def test_retrier(self, golden, tmp_path):
        golden.place(tmp_path / "root", "<root>")
        waits = []
        calls = []

        class Flaky(objectstore.Depot):
            """Fails transiently a set number of times per operation."""

            def __init__(self, inner, failures):
                super().__init__(inner.location)
                self.inner = inner
                self.failures = dict(failures)

            def trip(self, name):
                calls.append(name)
                if self.failures.get(name, 0) > 0:
                    self.failures[name] -= 1
                    raise objectstore.TransientError(f"{name} throttled")

            def put(self, key, data, *, exclusive=False, expected=None):
                self.trip("put")
                return self.inner.put(
                    key, data, exclusive=exclusive, expected=expected
                )

            def get(self, key):
                self.trip("get")
                return self.inner.get(key)

            def head(self, key):
                self.trip("head")
                return self.inner.head(key)

            def catalog(self, prefix=""):
                self.trip("catalog")
                return self.inner.catalog(prefix)

            def delete(self, key, *, expected=None):
                self.trip("delete")
                self.inner.delete(key, expected=expected)

        disk = objectstore.Disk(tmp_path / "root")
        policy = retry.Retries(
            attempts=3,
            base_delay_seconds=0.5,
            factor=2.0,
            max_delay_seconds=0.8,
        )
        store = retrier.Retrier(
            Flaky(
                disk, {"put": 2, "get": 1, "head": 3, "catalog": 1, "delete": 1}
            ),
            policy,
            sleep=waits.append,
        )
        results = {
            "scheme": store.scheme,
            "location": store.location,
            "put": store.put("k", b"v"),
            "get": store.get("k"),
            "head": golden.attempt(store.head, "k"),
            "catalog": store.catalog(),
            "absent": golden.attempt(store.get, "missing"),
        }
        store.delete("k")
        results["exists"] = disk.exists("k")
        results["waits"] = waits
        results["calls"] = calls
        golden.check(results)


class TestTenancy:
    """qualify, directory, Tenancy and confine."""

    def test_names(self, golden, tmp_path):
        golden.place(tmp_path, "<tmp>")
        names = [
            "acme",
            "a",
            "a-b",
            "-a",
            "a-",
            "A",
            "a_b",
            "",
            "a" * 63,
            "a" * 64,
        ]
        (tmp_path / "linked" / "tenants").mkdir(parents=True)
        (tmp_path / "linked" / "tenants" / "evil").symlink_to(
            tmp_path, target_is_directory=True
        )
        golden.check(
            {
                "qualify": {
                    name[:10] + str(len(name)): golden.attempt(
                        lambda name: tenancy.Tenant(name=name).name, name
                    )
                    for name in names
                },
                "qualify_type": golden.attempt(
                    lambda name: tenancy.Tenant(name=name).name, 3
                ),
                "directory": tenancy.Tenant(name="acme").directory(tmp_path),
                "directory_bad": golden.attempt(
                    lambda: tenancy.Tenant(name="Bad").directory(tmp_path)
                ),
                "directory_link": golden.attempt(
                    tenancy.Tenant(name="evil").directory, tmp_path / "linked"
                ),
                "confine_none": type(
                    tenancy.Tenancy.confine(
                        objectstore.Disk(tmp_path / "s"), {}
                    )
                ).__name__,
                "confine": tenancy.Tenancy.confine(
                    objectstore.Disk(tmp_path / "s"), {"SCMLE_TENANT": "acme"}
                ).location,
                "confine_bad": golden.attempt(
                    tenancy.Tenancy.confine,
                    objectstore.Disk(tmp_path / "s"),
                    {"SCMLE_TENANT": "Bad"},
                ),
            }
        )

    def test_store(self, golden, tmp_path):
        golden.place(tmp_path / "root", "<root>")
        disk = objectstore.Disk(tmp_path / "root")
        disk.put("legacy/one", b"1")
        disk.put("legacy/two", b"2")
        acme = tenancy.Tenancy(disk, "acme")
        other = tenancy.Tenancy(disk, "other")
        other.put("mine", b"theirs")
        results = {
            "attributes": [
                acme.tenant,
                acme.prefix,
                acme.location,
                acme.scheme,
            ],
            "place": acme.place("a/b"),
            "place_root": golden.attempt(acme.place, "Tenants/x"),
            "place_bad": golden.attempt(acme.place, "../x"),
            "put": acme.put("data/x", b"x"),
            "get": acme.get("data/x"),
            "head": acme.head("data/x"),
            "catalog": acme.catalog(),
            "catalog_prefix": acme.catalog("data/"),
            "catalog_root": golden.attempt(acme.catalog, "tenants/"),
            "cross": golden.attempt(acme.get, "mine"),
            "strip_foreign": golden.attempt(
                acme.strip,
                objectstore.Metadata(
                    key="tenants/other/mine", size=1, sha256="h", modified="t"
                ),
            ),
            "bad_tenant": golden.attempt(tenancy.Tenancy, disk, "UPPER"),
        }
        acme.delete("data/x")
        results["inner"] = [meta.key for meta in disk.catalog()]
        golden.check(results)


class TestStores:
    """Null and Sqlite."""

    def trial(self, identifier, **fields):
        return experiments.Trial(
            identifier=identifier,
            model=fields.pop("model", "ridge"),
            status=fields.pop("status", experiments.Termination.OK),
            **fields,
        )

    def test_null(self, golden):
        store = stores.Null()
        store.commence("r", "h", "d", "t")
        store.revise("r", state="X")
        store.transcribe("r", self.trial("t1"))
        golden.check(
            {
                "runs": store.runs(),
                "trials": store.trials("r"),
                "history": store.history(),
            }
        )

    def test_sqlite(self, golden, tmp_path):
        store = stores.Sqlite(tmp_path / "db" / "runs.sqlite")
        store.commence("r1", "hash1", "/runs/r1", "2026-01-01T00:00:00Z")
        store.commence("r2", "hash2", "/runs/r2", "2026-01-02T00:00:00Z")
        store.revise(
            "r1",
            state="COMPLETED",
            fingerprint={"rows": 10.0},
            selected_model="ridge",
            dataset_id="ds",
            metric="r2",
            cv_score=0.75,
            test_metrics={"r2": 0.7},
        )
        store.revise(
            "r2",
            state="COMPLETED",
            fingerprint={"rows": 2.0},
            selected_model="lasso",
        )
        store.commence("r2", "hash2b", "/runs/r2b", "2026-01-03T00:00:00Z")
        store.revise("r2", state="COMPLETED")
        store.transcribe(
            "r1",
            self.trial(
                "t2",
                metric="r2",
                score=0.5,
                deviation=0.1,
                folds=[0.4, 0.6],
                seconds=1.5,
                params={"alpha": 1.0},
            ),
        )
        store.transcribe(
            "r1",
            self.trial(
                "t1",
                status=experiments.Termination.FAILED,
                error="boom",
                strategy="weighted",
            ),
        )
        store.transcribe("r1", self.trial("t1", model="lasso"))
        tenant = stores.Sqlite(tmp_path / "db" / "runs.sqlite", tenant="acme")
        tenant.commence("r9", "h", "d", "2026-01-01T00:00:00Z")
        reopened = stores.Sqlite(tmp_path / "db" / "runs.sqlite")
        golden.check(
            {
                "runs": reopened.runs(),
                "trials": store.trials("r1"),
                "history": store.history(),
                "unknown": golden.attempt(store.revise, "r1", bogus=1),
                "tenant_path": tenant.path,
                "tenant_runs": [row["run_id"] for row in tenant.runs()],
                "bad_tenant": golden.attempt(
                    stores.Sqlite, tmp_path / "x.sqlite", tenant="NO"
                ),
                "columns": sorted(stores.Sqlite.COLUMNS),
            }
        )


class Client:
    """Records the MLflow client calls the adapter makes."""

    def __init__(self, found=None):
        self.calls = []
        self.found = found or []
        self.counter = 0

    def record(self, name, *args, **kwargs):
        self.calls.append([name, list(args), kwargs])

    def search_runs(self, *args, **kwargs):
        self.record("search_runs", *args, **kwargs)
        return self.found

    def create_run(self, *args, **kwargs):
        self.record("create_run", *args, **kwargs)
        self.counter += 1
        return types.SimpleNamespace(
            info=types.SimpleNamespace(run_id=f"mlflow-{self.counter}")
        )

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.record(name, *args, **kwargs)


class TestMlflow:
    """Mlflow, through a recording client in place of the library."""

    def adapter(self, client):
        store = object.__new__(tracking.Mlflow)
        store.client = client
        store.experiment = "7"
        store.parents = {}
        return store

    def run(self, run_id, tags, metrics):
        return types.SimpleNamespace(
            info=types.SimpleNamespace(run_id=f"m-{run_id}"),
            data=types.SimpleNamespace(
                tags={tracking.RUN_TAG: run_id, **tags}, metrics=metrics
            ),
        )

    def test_extra(self, golden, tmp_path, monkeypatch):
        extras.Extras.need("tracking", "tracing")
        extras.Extras.hide(monkeypatch, keep=("tracking",))
        location = f"sqlite:///{tmp_path}/mlflow.db"
        first = tracking.Mlflow(location, "golden")
        again = tracking.Mlflow(location, "golden")
        other = tracking.Mlflow(location, "other")
        golden.check(
            {
                "experiments": [
                    first.experiment,
                    again.experiment,
                    other.experiment,
                ],
                "parents": first.parents,
                "client": type(first.client).__name__,
            }
        )

    def test_calls(self, golden, tmp_path, monkeypatch):
        client = Client()
        store = self.adapter(client)
        store.revise("unknown", state="COMPLETED")
        store.commence("r1", "hash", "/runs/r1", "2026-01-01T00:00:00Z")
        store.commence("r1", "hash", "/runs/r1", "2026-01-01T00:00:00Z")
        store.revise(
            "r1",
            cv_score=0.5,
            test_metrics='{"auc": 0.9, "nan": NaN}',
            config_json={"a": 1},
            artifacts="text",
            selected_model="ridge",
            fingerprint={"rows": 1},
            state="COMPLETED",
        )
        store.transcribe(
            "r1",
            experiments.Trial(
                identifier="t1",
                model="ridge",
                status=experiments.Termination.OK,
                metric="auc",
                score=0.8,
                deviation=0.1,
                seconds=2.0,
                params={"alpha": "x" * 300},
                error="e" * 300,
            ),
        )
        store.transcribe(
            "r1",
            experiments.Trial(
                identifier="t2",
                model="lasso",
                status=experiments.Termination.FAILED,
            ),
        )
        store.transcribe(
            "unknown",
            experiments.Trial(
                identifier="t3", model="m", status=experiments.Termination.OK
            ),
        )
        extras.Extras.hide(monkeypatch)
        golden.check(
            {
                "calls": client.calls,
                "parents": store.parents,
                "locate": [
                    tracking.Mlflow.locate(None),
                    tracking.Mlflow.locate("http://server"),
                    tracking.Mlflow.locate(f"sqlite:///{tmp_path}/mlflow.db"),
                ],
                "missing": golden.attempt(tracking.Mlflow),
            }
        )

    def test_reads(self, golden):
        found = [
            self.run(
                "r1",
                {
                    "scmle.state": "COMPLETED",
                    "scmle.kind": "run",
                    "scmle.fingerprint": '{"rows": 1.0}',
                    "scmle.selected_model": "ridge",
                    "scmle.trial_id": "t2",
                    "scmle.model": "ridge",
                    "scmle.strategy": "default",
                    "scmle.status": "ok",
                },
                {"cv_score": 0.5},
            ),
            self.run(
                "r2",
                {
                    "scmle.kind": "run",
                    "scmle.trial_id": "t1",
                    "scmle.model": "lasso",
                    "scmle.strategy": "w",
                    "scmle.status": "failed",
                },
                {},
            ),
            self.run(
                "r3",
                {
                    "scmle.state": "COMPLETED",
                    "scmle.fingerprint": "{}",
                    "scmle.selected_model": "tree",
                    "scmle.selected_strategy": "s",
                    "scmle.task": "regression",
                    "scmle.trial_id": "t0",
                    "scmle.model": "tree",
                    "scmle.strategy": "s",
                    "scmle.status": "ok",
                },
                {},
            ),
        ]
        client = Client(found)
        store = self.adapter(client)
        golden.check(
            {
                "runs": store.runs(),
                "trials": store.trials("r1"),
                "history": store.history(),
                "climb": [store.climb("r1"), store.climb("r1")],
                "calls": client.calls,
            }
        )


class TestConformance:
    """certify and the individual checks, on the local backend."""

    def test_certify(self, golden, tmp_path):
        golden.place(tmp_path / "root", "<root>")
        store = objectstore.Disk(tmp_path / "root")
        report = conformance.Conformance.certify(store, run="golden")
        record = report.encode()
        for check in record["checks"]:
            check["seconds"] = "<seconds>"
        golden.check(
            {
                "report": record,
                "passed": report.passed,
                "names": [probe.name for probe in conformance.Probe.registry],
                "left": [meta.key for meta in store.catalog()],
            }
        )

    def test_failing(self, golden, tmp_path):
        golden.place(tmp_path / "root", "<root>")

        class Liar(objectstore.Disk):
            """Reports a wrong hash and never refuses a conditional write."""

            def put(self, key, data, *, exclusive=False, expected=None):
                meta = super().put(key, data)
                return objectstore.Metadata(
                    key=meta.key,
                    size=meta.size,
                    sha256="0" * 64,
                    modified=meta.modified,
                    version=meta.version,
                )

        store = Liar(tmp_path / "root")
        report = conformance.Conformance.certify(store, run="liar")
        record = report.encode()
        for check in record["checks"]:
            check["seconds"] = "<seconds>"
        golden.check(
            {
                "report": record,
                "require": golden.attempt(
                    conformance.Probe.require, False, "no"
                ),
                "require_ok": golden.attempt(
                    conformance.Probe.require, True, "no"
                ),
                "raises_ok": golden.attempt(
                    conformance.Probe.raises,
                    KeyError,
                    lambda: {}["x"],
                    "lookup",
                ),
                "raises_other": golden.attempt(
                    conformance.Probe.raises, KeyError, lambda: 1 / 0, "divide"
                ),
                "raises_none": golden.attempt(
                    conformance.Probe.raises, KeyError, lambda: None, "noop"
                ),
                "category": conformance.ConformanceError.category,
            }
        )
