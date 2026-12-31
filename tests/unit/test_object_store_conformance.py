"""The conformance suite against the local backend, and what is specific to it."""

import pytest

from scmle.contracts import errors
from scmle.runtime import retry
from scmle.storage import conformance
from scmle.storage import objectstore
from scmle.storage import retrier


class Flaky(objectstore.Disk):
    """A local store whose first writes fail transiently, or permanently."""

    def __init__(self, root, failures):
        super().__init__(root)
        self.failures = list(failures)
        self.puts = 0

    def put(self, key, data, *, exclusive=False, expected=None):
        self.puts += 1
        if self.failures:
            raise self.failures.pop(0)
        return super().put(key, data, exclusive=exclusive, expected=expected)


class TestObjectStoreConformance:
    """The object store conformance tests."""

    @staticmethod
    def make_local(tmp_path):
        return objectstore.Disk(tmp_path / "root")

    @pytest.fixture
    def store(self, tmp_path):
        return self.make_local(tmp_path)

    def test_the_conformance_suite_passes_on_the_local_backend(self, store):
        report = conformance.Conformance.certify(store, run="unit")
        failed = [(r.name, r.detail) for r in report.results if not r.passed]
        assert failed == []
        assert report.passed
        assert len(report.results) == len(conformance.Probe.registry)

    def test_the_suite_leaves_nothing_behind(self, store):
        conformance.Conformance.certify(store, run="clean")
        assert store.catalog("") == []

    def test_the_suite_catches_a_backend_that_breaks_a_promise(self, tmp_path):
        class Overwriting(objectstore.Disk):
            def put(self, key, data, *, exclusive=False, expected=None):
                return super().put(key, data, expected=expected)

        report = conformance.Conformance.certify(Overwriting(tmp_path / "bad"))
        failed = {r.name for r in report.results if not r.passed}
        assert failed == {"create", "stampede"}
        assert not report.passed

    def test_the_suite_catches_a_backend_without_compare_and_swap(
        self, tmp_path
    ):
        # CON-1: leases need a swap that refuses a stale version.
        class Blind(objectstore.Disk):
            def put(self, key, data, *, exclusive=False, expected=None):
                return super().put(key, data, exclusive=exclusive)

        report = conformance.Conformance.certify(Blind(tmp_path / "blind"))
        failed = {r.name for r in report.results if not r.passed}
        assert failed == {"swap", "contend"}

    @pytest.mark.parametrize(
        ("returned", "path", "expected"),
        [
            ("\\\\?\\C:\\root\\race", "C:\\root\\race", True),
            ("\\\\?\\UNC\\host\\share\\race", "\\\\host\\share\\race", True),
            ("\\\\?\\C:\\elsewhere\\race", "C:\\root\\race", False),
        ],
    )
    def test_a_kept_extended_prefix_is_the_same_path(
        self, monkeypatch, returned, path, expected
    ):
        # Under racing writers Windows' realpath can keep the `\\?\` prefix it
        # normally strips; that was read as a link and refused the key.
        monkeypatch.setattr(objectstore.os.path, "realpath", lambda p: returned)
        assert objectstore.Disk.direct(path) is expected

    def test_the_uri_names_the_backend_and_prefix(self, tmp_path):
        assert self.make_local(tmp_path).uri("a/b").startswith("file://")

    def test_a_local_key_cannot_leave_the_root(self, tmp_path):
        store = self.make_local(tmp_path)
        for key in ("../outside", "a/../../b", "/etc/passwd"):
            with pytest.raises(objectstore.StoreError):
                store.put(key, b"x")
        assert not (tmp_path / "outside").exists()

    def test_transient_failures_are_retried_with_the_declared_backoff(
        self, tmp_path
    ):
        waits = []
        inner = Flaky(
            tmp_path / "r",
            [
                objectstore.TransientError("a"),
                objectstore.TransientError("b"),
            ],
        )
        store = retrier.Retrier(
            inner,
            retry.Retries(attempts=4, base_delay_seconds=1, factor=2),
            sleep=waits.append,
        )
        store.put("k", b"x")
        assert store.get("k")[0] == b"x"
        assert waits == [1, 2]

    def test_retries_stop_at_the_budget_and_never_retry_a_permanent_error(
        self,
        tmp_path,
    ):
        waits = []
        transient = objectstore.TransientError("slow")
        inner = Flaky(tmp_path / "r", [transient] * 3)
        store = retrier.Retrier(
            inner,
            retry.Retries(attempts=3, base_delay_seconds=0.1),
            sleep=waits.append,
        )
        with pytest.raises(retry.RetryError) as raised:
            store.put("k", b"x")
        assert raised.value.attempts == 3 and len(waits) == 2
        inner.puts = 0
        inner.failures = [objectstore.StoreError("denied")]
        with pytest.raises(objectstore.StoreError):
            store.put("k", b"x")
        assert inner.puts == 1

    def test_retry_policy_is_validated_and_deterministic(self):
        policy = retry.Retries(
            attempts=5,
            base_delay_seconds=0.5,
            factor=2.0,
            max_delay_seconds=3.0,
        )
        assert policy.delays() == [0.5, 1.0, 2.0, 3.0]
        for bad in (
            {"attempts": 0},
            {"factor": 0.5},
            {"base_delay_seconds": -1},
            {"max_delay_seconds": float("inf")},
        ):
            with pytest.raises(errors.ConfigError):
                retry.Retries(**bad)

    def test_a_denied_link_onto_a_taken_path_means_already_exists(
        self, tmp_path
    ):
        taken = tmp_path / "taken"
        taken.write_bytes(b"x")
        denied = PermissionError(13, "Access is denied")
        assert objectstore.Claim(taken).occupied(denied)
        assert objectstore.Claim(taken).occupied(FileExistsError())

    def test_a_denied_link_onto_a_missing_path_is_a_real_error(self, tmp_path):
        denied = PermissionError(13, "Access is denied")
        assert not objectstore.Claim(tmp_path / "absent").occupied(denied)
        assert not objectstore.Claim(tmp_path / "absent").occupied(
            OSError(28, "No space left")
        )

    def test_a_racer_that_dies_is_reported_with_its_error(self, tmp_path):
        class Broken(objectstore.Disk):
            def put(self, key, data, *, exclusive=False):
                raise OSError("disk on fire")

        with pytest.raises(conformance.ConformanceError, match="disk on fire"):
            conformance.Stampede(Broken(tmp_path / "r"), "base").run()

    def test_path_of_is_lexical_and_never_leaves_the_root(self, tmp_path):
        local = objectstore.Disk(tmp_path / "root")
        deep = local.locate("a/b/c.json")
        assert deep == local.root / "a" / "b" / "c.json"
        assert not deep.parent.exists()
        for bad in ("../x", "a/../../x", "/abs"):
            with pytest.raises(objectstore.StoreError):
                local.locate(bad)

    def test_a_temp_file_that_cannot_be_removed_is_logged(
        self, tmp_path, monkeypatch, caplog
    ):
        # ERR-18: giving up on a held temp file used to be silent.
        held = tmp_path / ".put-held"
        held.write_bytes(b"x")

        def refuse(self, missing_ok=False):
            raise PermissionError("in use")

        monkeypatch.setattr(type(held), "unlink", refuse)
        monkeypatch.setattr(objectstore.time, "sleep", lambda seconds: None)
        with caplog.at_level("WARNING", logger=objectstore.__name__):
            objectstore.Claim.discard(held)
        assert any("left behind" in r.getMessage() for r in caplog.records)
