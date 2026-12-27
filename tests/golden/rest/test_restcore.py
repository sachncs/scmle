"""Golden tests for scmle.durability, scmle.envelope, scmle.certificates and
the `python -m scmle` entry point."""

import hashlib
import json
import os
import subprocess
import sys
import threading

import pytest

import scmle
from scmle import durability
from scmle import envelope
from scmle.assurance.detectors import certificates
import scmle.certificates
from scmle.contracts import qualification
from scmle.contracts import signing

KEY = "golden-signing-key"
OTHER = "another-signing-key"
CORPUS = "b" * 64


class TestDurability:
    """latch, append, sync, flush, swap and write."""

    def test_files(self, golden, tmp_path):
        target = tmp_path / "deep" / "journal.txt"
        durability.disk.append(target, "one\n")
        durability.disk.append(target, "two\n")
        durability.disk.sync(target)
        durability.disk.flush(target.parent)
        first = durability.disk.latch(target)
        again = durability.disk.latch(str(target))
        other = durability.disk.latch(tmp_path / "elsewhere")
        written = tmp_path / "nested" / "blob.bin"
        durability.disk.write(written, b"payload-1")
        durability.disk.write(written, b"payload-2")
        source = tmp_path / "source.txt"
        source.write_text("swapped", encoding="utf-8")
        destination = tmp_path / "destination.txt"
        destination.write_text("old", encoding="utf-8")
        durability.disk.swap(source, destination)
        golden.check(
            {
                "journal": target.read_text(encoding="utf-8"),
                "same_lock": first is again,
                "distinct_lock": first is not other,
                "lock_type": type(first).__name__,
                "written": written.read_bytes(),
                "leftovers": sorted(p.name for p in written.parent.iterdir()),
                "swapped": destination.read_text(encoding="utf-8"),
                "source_exists": source.exists(),
                "missing_sync": golden.attempt(
                    durability.disk.sync, tmp_path / "absent"
                ),
                "missing_swap": golden.attempt(
                    durability.disk.swap, tmp_path / "absent", destination
                ),
                "constants": [
                    durability.REPLACE_ATTEMPTS,
                    durability.REPLACE_DELAY_SECONDS,
                ],
            }
        )

    def test_concurrent(self, golden, tmp_path):
        target = tmp_path / "lines.txt"
        threads = [
            threading.Thread(
                target=durability.disk.append, args=(target, f"{n:02d}\n" * 50)
            )
            for n in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        lines = target.read_text(encoding="utf-8").splitlines()
        golden.check({"count": len(lines), "values": sorted(set(lines))})


class TestEnvelope:
    """Trust, Envelope and Manifest."""

    def open(self, *args, **kwargs):
        """Reads an envelope as the `(meta, payload)` pair the goldens hold."""
        return tuple(envelope.Envelope.read(*args, **kwargs))

    @pytest.fixture(autouse=True)
    def unkeyed(self, monkeypatch):
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(envelope.ENVIRONMENT, raising=False)

    def test_seal(self, golden, tmp_path):
        signed = envelope.Envelope(
            meta={"kind": "model", "n": 3}, payload=b"abc"
        ).seal(
            tmp_path / "a" / "signed.env",
            signing_key=KEY,
        )
        unsigned = envelope.Envelope(meta={"k": 1}, payload=b"xyz").seal(
            tmp_path / "unsigned.env"
        )
        golden.check(
            {
                "path": signed,
                "signed": signed.read_bytes(),
                "unsigned": unsigned.read_bytes(),
                "read_signed": golden.attempt(
                    self.open, signed, signing_key=KEY
                ),
                "read_wrong_key": golden.attempt(
                    self.open, signed, signing_key=OTHER
                ),
                "read_signed_no_key": golden.attempt(self.open, signed),
                "read_signed_trusted_no_key": golden.attempt(
                    self.open, signed, trusted=True
                ),
                "read_unsigned": golden.attempt(self.open, unsigned),
                "read_unsigned_trusted": golden.attempt(
                    self.open, unsigned, trusted=True
                ),
                "read_unsigned_keyed": golden.attempt(
                    self.open, unsigned, signing_key=KEY
                ),
                "empty_key": golden.attempt(
                    envelope.Envelope(meta={}, payload=b"").seal,
                    tmp_path / "e.env",
                    signing_key="",
                ),
            }
        )

    def test_corrupt(self, golden, tmp_path):
        cases = {
            "not_envelope": b"hello",
            "no_header": envelope.MAGIC + b"{}",
            "bad_json": envelope.MAGIC + b"{nope\npayload",
            "not_object": envelope.MAGIC + b"[1]\npayload",
            "meta_missing": envelope.MAGIC + b'{"sha256": "x"}\npayload',
            "digest_wrong": envelope.MAGIC
            + b'{"meta": {}, "sha256": "00", "mac": null}\npayload',
        }
        outcomes = {}
        for name, content in cases.items():
            path = tmp_path / f"{name}.env"
            path.write_bytes(content)
            outcomes[name] = golden.attempt(self.open, path, trusted=True)
        sealed = envelope.Envelope(meta={}, payload=b"data").seal(
            tmp_path / "t.env", signing_key=KEY
        )
        raw = sealed.read_bytes()
        tampered = tmp_path / "tampered.env"
        tampered.write_bytes(raw[:-1] + b"X")
        outcomes["tampered"] = golden.attempt(
            self.open, tampered, signing_key=KEY
        )
        golden.check(outcomes)

    def test_policy(self, golden, monkeypatch):
        results = {
            "vouch_false": golden.attempt(envelope.Trust(trusted=False).vouch),
            "vouch_true": golden.attempt(envelope.Trust(trusted=True).vouch),
            "admit_signed": golden.attempt(
                envelope.Trust(trusted=True).admit, "f", True
            ),
            "admit_unsigned": golden.attempt(
                envelope.Trust(trusted=False).admit, "f", False
            ),
            "admit_trusted": golden.attempt(
                envelope.Trust(trusted=True).admit, "f", False
            ),
            "mac": envelope.Trust(key=b"k").mac({"a": 1, "mac": "ignored"}),
            "mac_same": envelope.Trust(key=b"k").mac({"a": 1}),
        }
        monkeypatch.setenv(envelope.ENVIRONMENT, " Production ")
        results["vouch_production"] = golden.attempt(
            envelope.Trust(trusted=True).vouch
        )
        results["vouch_production_false"] = golden.attempt(
            envelope.Trust(trusted=False).vouch
        )
        golden.check(results)

    def test_manifest(self, golden, tmp_path, monkeypatch):
        payload = tmp_path / "payload.bin"
        payload.write_bytes(b"model-bytes")
        digest = hashlib.sha256(b"model-bytes").hexdigest()
        manifest = {"payload": digest, "name": "m", "signature": "old"}
        signed = envelope.Manifest(content=manifest).sign(signing_key=KEY)
        unsigned = envelope.Manifest(content=manifest).sign()
        results = {
            "signed": signed,
            "unsigned": unsigned,
            "fetch": golden.attempt(envelope.Manifest.fetch, payload, digest),
            "fetch_wrong": golden.attempt(
                envelope.Manifest.fetch, payload, "00"
            ),
            "fetch_nonstring": golden.attempt(
                envelope.Manifest.fetch, payload, 7
            ),
            "check_signed": golden.attempt(
                envelope.Manifest(content=signed).check, "pkg", signing_key=KEY
            ),
            "check_wrong": golden.attempt(
                envelope.Manifest(content=signed).check,
                "pkg",
                signing_key=OTHER,
            ),
            "check_no_key": golden.attempt(
                envelope.Manifest(content=signed).check, "pkg", trusted=True
            ),
            "check_unsigned": golden.attempt(
                envelope.Manifest(content=unsigned).check, "pkg"
            ),
            "check_unsigned_trusted": golden.attempt(
                envelope.Manifest(content=unsigned).check, "pkg", trusted=True
            ),
        }
        monkeypatch.setenv(signing.SIGNING_KEY_ENV, KEY)
        results["sign_env"] = envelope.Manifest(content=manifest).sign()
        results["check_env"] = golden.attempt(
            envelope.Manifest(content=signed).check, "pkg"
        )
        golden.check(results)


class TestCertificates:
    """Warrant, descriptive, locate, read, inputs, examine and review."""

    def gates(self, folder, name, document):
        (folder / name).write_text(json.dumps(document), encoding="utf-8")

    def test_gates(self, golden, tmp_path):
        self.gates(
            tmp_path,
            "g.json",
            {
                "gates": {
                    "ok": {"passed": True, "method_hash": "h1"},
                    "failed": {"passed": False, "method_hash": "h2"},
                    "nohash": {"passed": True},
                    "stale": {"passed": True, "method_hash": "old"},
                    "weird": 3,
                },
                "charter_inputs": {
                    "alpha": 0.05,
                    "count": 3,
                    "flag": True,
                    "label": "x",
                },
            },
        )
        self.gates(tmp_path, "nogates.json", {"gates": []})
        self.gates(tmp_path, "noinputs.json", {"gates": {}})
        (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
        (tmp_path / "list.json").write_text("[]", encoding="utf-8")

        def examine(gates, name="g.json"):
            return golden.attempt(
                scmle.certificates.examine, name, gates, tmp_path
            )

        warrant = scmle.certificates.descriptive("because")
        golden.check(
            {
                "descriptive": warrant,
                "descriptive_gating": warrant.gating,
                "locate": scmle.certificates.locate("x.json", tmp_path),
                "locate_shipped": scmle.certificates.locate("x.json", None)
                == scmle.certificates.DIRECTORY / "x.json",
                "read": scmle.certificates.read(tmp_path / "g.json"),
                "read_bad": golden.attempt(
                    scmle.certificates.read, tmp_path / "bad.json"
                ),
                "read_list": golden.attempt(
                    scmle.certificates.read, tmp_path / "list.json"
                ),
                "inputs": scmle.certificates.inputs("g.json", tmp_path),
                "inputs_missing": scmle.certificates.inputs(
                    "no.json", tmp_path
                ),
                "inputs_none": scmle.certificates.inputs(
                    "noinputs.json", tmp_path
                ),
                "ok": examine({"ok": "h1"}),
                "ok_gating": scmle.certificates.examine(
                    "g.json", {"ok": "h1"}, tmp_path
                ).gating,
                "failed": examine({"ok": "h1", "failed": "h2"}),
                "nohash": examine({"nohash": "h"}),
                "stale": examine({"stale": "new"}),
                "weird": examine({"weird": "h"}),
                "absent": examine({"absent": "h"}),
                "missing": examine({"ok": "h1"}, "none.json"),
                "nogates": examine({"ok": "h1"}, "nogates.json"),
                "empty": examine({}),
            }
        )

    def test_review(self, golden, tmp_path):
        items = []
        for detector, digest, defects in (
            ("alpha", "a" * 64, ("drift",)),
            ("beta", "d" * 64, ("drift", "leak")),
        ):
            results = [
                qualification.Certificate(
                    detector=detector,
                    defect=defect,
                    planted=200,
                    detected=200,
                    clean=1000,
                    alarms=0,
                    seeds=(0, "t", 0),
                )
                for defect in defects
            ]
            items.append(
                certificates.certify(
                    detector,
                    digest,
                    CORPUS,
                    [0],
                    results,
                    certificates.Standard(0.9, 0.05, 0.95),
                )
            )
        certificates.Store(items).save(tmp_path / "d.json")
        (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")

        def review(detectors, name="d.json"):
            return golden.attempt(
                scmle.certificates.review, name, detectors, tmp_path
            )

        golden.check(
            {
                "current": review(
                    {"alpha": ("a" * 64, ["drift"]), "beta": ("d" * 64, [])}
                ),
                "stale": review({"alpha": ("e" * 64, ["drift"])}),
                "unknown": review({"gamma": ("a" * 64, ["drift"])}),
                "undefect": review({"alpha": ("a" * 64, ["leak"])}),
                "missing": review({"alpha": ("a" * 64, [])}, "none.json"),
                "broken": review({"alpha": ("a" * 64, [])}, "broken.json"),
            }
        )


class TestMain:
    """`python -m scmle` runs the command line."""

    def test_help(self, golden):
        done = subprocess.run(
            [sys.executable, "-m", "scmle", "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env={**os.environ, "COLUMNS": "80"},
        )
        golden.check(
            {
                "code": done.returncode,
                "usage": done.stdout.splitlines()[0].split()[:2],
                "version": scmle.__version__,
            }
        )
