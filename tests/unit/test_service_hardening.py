"""The generated service is hardened: pinned, locked, verified, secret-free."""

import datetime
import json
import pathlib
import shutil
import subprocess
import sys

import joblib
import pytest

import scmle
from scmle.artifacts import bundle
from scmle.contracts import errors
from scmle.deploy import attest
from scmle.deploy import base_image
from scmle.deploy import context
from scmle.deploy import lockfile
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import provenance
from scmle.deploy import verify
from scmle.deploy import vuln_gate
from scmle.governance import sbom

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "hardening-test-signing-key-8f3a"
PLACEHOLDER = "sha256:" + "0" * 64


POLICY = {"fail_at_or_above": "HIGH", "exceptions": []}
TODAY = datetime.date(2026, 11, 5)


class TestServiceHardening:
    """The service hardening tests."""

    @pytest.fixture(scope="module")
    def reference(self):
        golden = parity.Goldens.load(ROOT / "deploy" / "local" / "golden")
        return parity.Model(spec=golden.spec).handwrite()

    @pytest.fixture(scope="module")
    def signed_service(self, reference, tmp_path_factory):
        folder = tmp_path_factory.mktemp("hardening") / "service"
        packaging.Service.scaffold(reference, folder, key=KEY)
        return folder

    @staticmethod
    def copy_of(service, tmp_path):
        target = tmp_path / "copy"
        shutil.copytree(service, target)
        return target

    @staticmethod
    def production(**extra):
        return {"SCMLE_ENV": "production", "SCMLE_SIGNING_KEY": KEY, **extra}

    def test_the_folder_has_every_hardening_file(self, signed_service):
        names = {path.name for path in signed_service.iterdir()}
        assert {
            "Dockerfile",
            ".dockerignore",
            "build.sh",
            "requirements.txt",
            "requirements.lock",
            "environment.lock",
            "sbom.cdx.json",
            "provenance.json",
            "vuln-policy.json",
            "serve.py",
            "README.md",
            "model",
        } <= names

    def test_the_dockerfile_pins_locks_and_drops_privileges(
        self, signed_service
    ):
        # Enforces docs/ARTIFACTS.md:141.
        # Enforces website/src/pages/docs/artifacts.astro:82.
        text = (signed_service / "Dockerfile").read_text(encoding="utf-8")
        assert f"@{PLACEHOLDER}" in text and "-slim@sha256:" in text
        assert (
            "pip install --no-cache-dir --no-deps -r requirements.lock" in text
        )
        assert "pip check" in text
        assert "useradd --system --uid 10001" in text
        assert "USER 10001:10001" in text
        assert "SCMLE_ENV=production" in text
        assert "SCMLE_TRUSTED" not in text
        assert "HEALTHCHECK" in text and "healthcheck" in text
        assert "latest" not in text

    def test_no_generated_text_documents_the_trusted_escape_hatch(
        self, signed_service
    ):
        for name in ("README.md", "Dockerfile", "build.sh", "serve.py"):
            assert "SCMLE_TRUSTED" not in (signed_service / name).read_text()

    def test_the_placeholder_digest_stops_the_build(self, signed_service):
        # Enforces docs/ARTIFACTS.md:141.
        # Enforces website/src/pages/docs/artifacts.astro:82.
        text = (signed_service / "Dockerfile").read_text(encoding="utf-8")
        block = text[text.index("RUN case") : text.index("ENV PYTHON")]
        script = block.removeprefix("RUN ").replace("\\\n", " ")

        def run(image):
            return subprocess.run(
                ["sh", "-c", script],
                env={"BASE_IMAGE": image},
                capture_output=True,
                text=True,
                check=False,
            )

        assert block.index(PLACEHOLDER) < block.index("*@sha256:*)")
        assert "exit 1" in block
        if shutil.which("sh") is None:
            return
        stopped = run(f"python:3.12-slim@{PLACEHOLDER}")
        assert stopped.returncode == 1 and "placeholder" in stopped.stderr
        assert run("python:3.12-slim").returncode == 1
        assert run("python:3.12-slim@sha256:" + "a" * 64).returncode == 0

    def test_the_lock_is_the_runtime_closure_not_the_dev_environment(
        self,
        signed_service,
    ):
        lines = (signed_service / "requirements.lock").read_text().splitlines()
        pins = {
            line.split("==")[0]: line.split("==")[1]
            for line in lines
            if "==" in line
        }
        for name in ("numpy", "pandas", "scikit-learn", "scipy", "scmle"):
            assert name in pins
        for name in ("pytest", "ruff", "mypy", "bandit"):
            assert name not in pins
        assert all(
            "==" in line or line.startswith("#") for line in lines if line
        )
        environment = (signed_service / "environment.lock").read_text()
        assert len(environment.splitlines()) > len(lines)

    def test_the_lock_follows_requirements_through_fake_metadata(self):
        graph = {
            "app": ["lib>=1", "extra-only; extra == 'x'"],
            "lib": ["leaf", "py-only; python_version < '2'"],
            "leaf": [],
        }
        versions = {"app": "1", "lib": "2", "leaf": "3"}
        closure = lockfile.Closure.resolve(
            ["app"],
            requires=lambda name: graph[name],
            installed=lambda name: versions[name],
        )
        assert closure.versions == {"app": "1", "leaf": "3", "lib": "2"}
        unresolved = []
        closure = lockfile.Closure.resolve(
            ["app"],
            versions={"lib": "9"},
            requires=lambda name: graph[name],
            installed=lambda name: versions[name],
            unresolved=unresolved,
        )
        assert closure.versions["lib"] == "9"

    def test_a_missing_distribution_is_an_error(self):
        def absent(name):
            raise lockfile.metadata.PackageNotFoundError(name)

        with pytest.raises(errors.ArtifactError, match="neither installed"):
            lockfile.Closure.resolve(["ghost"], installed=absent)

    def test_the_sbom_lists_libraries_the_model_and_the_base_image(
        self, signed_service
    ):
        document = json.loads((signed_service / "sbom.cdx.json").read_text())
        kinds = {item["type"] for item in document["components"]}
        assert {"library", "machine-learning-model", "container"} <= kinds
        model = next(
            item
            for item in document["components"]
            if item["type"] == "machine-learning-model"
        )
        digest = provenance.Digest.directory(signed_service / "model")
        assert model["hashes"][0]["content"] == digest.removeprefix("sha256:")
        names = {item["name"] for item in document["components"]}
        assert "numpy" in names and "pytest" not in names
        assert document["bomFormat"] == "CycloneDX"

    def test_the_service_sbom_is_deterministic_for_one_timestamp(self):
        pins = {"numpy": "2.0.0", "pandas": "3.0.0"}
        inventory = sbom.Sbom(
            distributions=pins,
            software="1",
            observed="2026-01-01T00:00:00+00:00",
        )
        arguments = {
            "model": "m",
            "version": "v1",
            "digest": "sha256:" + "a" * 64,
            "image": "python:3.12-slim",
        }
        assert inventory.catalogue(**arguments) == inventory.catalogue(
            **arguments
        )
        with pytest.raises(ValueError, match="sha256"):
            inventory.catalogue(**{**arguments, "digest": "abc"})

    def test_source_date_epoch_fixes_the_sbom_time(self, monkeypatch):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", "86400")
        assert sbom.Sbom.timestamp().startswith("1970-01-02T00:00:00")
        monkeypatch.delenv("SOURCE_DATE_EPOCH")
        assert datetime.datetime.fromisoformat(sbom.Sbom.timestamp())

    def test_the_provenance_verifies_and_names_the_bundle(self, signed_service):
        document = attest.Statement.read(signed_service / "provenance.json")
        statement, verified = attest.Statement.authenticate(document, KEY)
        body = statement.body
        assert verified is True
        digest = provenance.Digest.directory(signed_service / "model")
        assert body["subject"][0]["digest"]["sha256"] == digest.removeprefix(
            "sha256:"
        )
        names = {item["name"] for item in body["predicate"]["materials"]}
        assert {"Dockerfile", "requirements.lock", "sbom.cdx.json"} <= names
        assert attest.Folder(path=signed_service).discrepancies(statement) == []
        with pytest.raises(errors.ArtifactError, match="signature is invalid"):
            attest.Statement.authenticate(document, "another-key")
        forged = json.loads(json.dumps(document))
        forged["statement"]["predicate"]["builder"] = "someone else"
        with pytest.raises(errors.ArtifactError, match="signature is invalid"):
            attest.Statement.authenticate(forged, KEY)
        unsigned = {**document, "signature": None}
        assert attest.Statement.authenticate(unsigned, KEY)[1] is False

    def test_production_verification_accepts_a_signed_service(
        self, signed_service
    ):
        verified = verify.Verified.inspect(signed_service, self.production())
        assert verified.signed and verified.verified
        assert verified.production and not verified.trusted
        assert verified.digest == provenance.Digest.directory(
            signed_service / "model"
        )

    def test_trusted_is_refused_in_production_everywhere(
        self, signed_service, reference, tmp_path, monkeypatch
    ):
        # Enforces docs/CLI.md:268.
        # Enforces docs/GLOSSARY.md:613.
        # Enforces docs/WHEN_THINGS_GO_WRONG.md:464.
        # Enforces website/src/learn/glossary.html:306.
        # Enforces website/src/learn/when-things-go-wrong.html:198.
        # Enforces website/src/pages/docs/cli.astro:144.
        # Enforces website/src/pages/docs/quickstart.astro:122.
        # Enforces website/src/pages/docs/threat-model.astro:15.
        with pytest.raises(
            errors.ArtifactError, match="SCMLE_TRUSTED=1 is refused"
        ):
            verify.Verified.inspect(
                signed_service, self.production(SCMLE_TRUSTED="1")
            )
        folder = reference.save(tmp_path / "unsigned-bundle")
        monkeypatch.setenv("SCMLE_ENV", "production")
        with pytest.raises(
            errors.ArtifactError, match="trusted loading is refused"
        ):
            bundle.Bundle.load(folder, trusted=True)
        monkeypatch.setenv("SCMLE_ENV", "staging")
        assert bundle.Bundle.load(folder, trusted=True)

    def test_verification_happens_before_anything_is_deserialized(
        self, signed_service, tmp_path, monkeypatch
    ):
        # Enforces docs/SECURITY.md:35.
        # Enforces website/src/pages/docs/threat-model.astro:16.
        def forbidden(*arguments, **keywords):
            raise AssertionError("deserialization before verification")

        monkeypatch.setattr(joblib, "load", forbidden)
        corrupted = self.copy_of(signed_service, tmp_path)
        with (corrupted / "model" / "pipeline.joblib").open("ab") as handle:
            handle.write(b"x")
        with pytest.raises(errors.ArtifactError, match="checksum mismatch"):
            verify.Verified.inspect(corrupted, self.production())
        assert verify.Verified.inspect(signed_service, self.production())

    def test_an_unsigned_bundle_never_verifies_in_production(
        self, signed_service, tmp_path
    ):
        # Enforces docs/SECURITY.md:35.
        # Enforces website/src/pages/docs/threat-model.astro:15.
        unsigned = self.copy_of(signed_service, tmp_path)
        (unsigned / "model" / "signature.json").unlink()
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            verify.Verified.inspect(unsigned, self.production())
        with pytest.raises(errors.ArtifactError, match="unauthenticated"):
            verify.Verified.inspect(unsigned, {"SCMLE_ENV": "staging"})
        accepted = verify.Verified.inspect(
            unsigned, {"SCMLE_ENV": "staging", "SCMLE_TRUSTED": "1"}
        )
        assert accepted.trusted and not accepted.signed

    def test_a_wrong_key_is_refused(self, signed_service):
        # Enforces docs/SECURITY.md:35.
        with pytest.raises(errors.ArtifactError, match="signature is invalid"):
            verify.Verified.inspect(
                signed_service,
                {"SCMLE_ENV": "production", "SCMLE_SIGNING_KEY": "wrong"},
            )

    def test_production_needs_verifiable_provenance(
        self, signed_service, tmp_path
    ):
        # Enforces docs/SECURITY.md:35.
        # Enforces docs/GLOSSARY.md:630.
        # Enforces website/src/learn/glossary.html:314.
        # Enforces website/src/pages/docs/threat-model.astro:15.
        missing = self.copy_of(signed_service, tmp_path)
        (missing / "provenance.json").unlink()
        with pytest.raises(errors.ArtifactError, match="provenance"):
            verify.Verified.inspect(missing, self.production())
        assert verify.Verified.inspect(
            missing, {"SCMLE_ENV": "staging", "SCMLE_SIGNING_KEY": KEY}
        )

    def test_changed_build_materials_are_refused(
        self, signed_service, tmp_path
    ):
        # Enforces docs/SECURITY.md:35.
        changed = self.copy_of(signed_service, tmp_path)
        with (changed / "requirements.lock").open("a") as handle:
            handle.write("evil-package==1.0\n")
        with pytest.raises(errors.ArtifactError, match="materials changed"):
            verify.Verified.inspect(changed, self.production())

    def test_provenance_for_another_bundle_is_refused(
        self, signed_service, tmp_path
    ):
        # Enforces docs/SECURITY.md:35.
        # Enforces docs/GLOSSARY.md:630.
        # Enforces website/src/learn/glossary.html:314.
        swapped = self.copy_of(signed_service, tmp_path)
        attest.Folder(path=swapped, key=KEY).stamp(
            "sha256:" + "9" * 64, "someone", "python:3.12-slim"
        )
        with pytest.raises(
            errors.ArtifactError, match="different bundle digest"
        ):
            verify.Verified.inspect(swapped, self.production())

    def test_an_image_attestation_binds_image_to_provenance(
        self, signed_service, tmp_path
    ):
        folder = self.copy_of(signed_service, tmp_path)
        image = "sha256:" + "d" * 64
        lock = {"image": "python:3.12-slim", "digest": "sha256:" + "a" * 64}
        signed = attest.Folder(path=folder, key=KEY)
        signed.bind(image, lock)
        body = signed.vouch(image).body
        assert body["predicate"]["base_image"] == lock
        with pytest.raises(errors.ArtifactError, match="different image"):
            signed.vouch("sha256:" + "e" * 64)
        with pytest.raises(errors.ArtifactError, match="signature is invalid"):
            attest.Folder(path=folder, key="other-key").vouch(image)
        attest.Folder(path=folder).bind(image, lock)
        with pytest.raises(errors.ArtifactError, match="not verified"):
            signed.vouch(image)
        signed.bind(image, lock)
        (folder / "provenance.json").write_text("{}")
        with pytest.raises(
            errors.ArtifactError, match="provenance file differs"
        ):
            signed.vouch(image)

    def test_the_build_context_holds_no_secret(self, signed_service):
        assert context.Context.read(signed_service).scan([KEY]) == []
        everything = b"".join(
            path.read_bytes()
            for path in signed_service.rglob("*")
            if path.is_file()
        )
        assert KEY.encode() not in everything

    def test_the_context_scan_finds_planted_secrets(
        self, signed_service, tmp_path
    ):
        # Enforces docs/ARTIFACTS.md:141.
        # Enforces website/src/pages/docs/artifacts.astro:82.
        folder = self.copy_of(signed_service, tmp_path)
        (folder / ".env").write_text("TOKEN=abc")
        (folder / "id_rsa").write_text("x")
        assert ".env" not in {
            p.name for p in context.Context.read(folder).include()
        }
        assert context.Context.read(folder).scan([KEY]) == []
        (folder / "notes.txt").write_text(f"the key is {KEY}")
        (folder / "deploy.pem.txt").write_text(
            "-----BEGIN RSA PRIVATE KEY-----\nabc"
        )
        findings = context.Context.read(folder).scan([KEY])
        assert any(
            "notes.txt" in item and "secret value" in item for item in findings
        )
        assert any("private key" in item for item in findings)
        (folder / ".dockerignore").unlink()
        assert any(
            ".dockerignore is missing" in item
            for item in context.Context.read(folder).scan()
        )
        assert any(
            "credential file" in item
            for item in context.Context.read(folder).scan()
        )

    def test_a_dockerfile_cannot_bake_in_a_secret(
        self, signed_service, tmp_path
    ):
        folder = self.copy_of(signed_service, tmp_path)
        with (folder / "Dockerfile").open("a") as handle:
            handle.write("ENV API_TOKEN=hunter2\n")
        assert any(
            "API_TOKEN" in item for item in context.Context.read(folder).scan()
        )

    def test_the_context_check_command(self, signed_service, tmp_path):
        assert context.Command.main(["check", str(signed_service)]) == 0
        folder = self.copy_of(signed_service, tmp_path)
        (folder / "leak.txt").write_text("-----BEGIN PRIVATE KEY-----")
        assert context.Command.main(["check", str(folder)]) == 1

    def test_base_image_references_are_split_and_validated(self):
        official = base_image.Image.parse("python:3.12-slim")
        assert (official.registry, official.repository, official.tag) == (
            "registry-1.docker.io",
            "library/python",
            "3.12-slim",
        )
        hosted = base_image.Image.parse("ghcr.io/org/app:1.0")
        assert (hosted.registry, hosted.repository, hosted.tag) == (
            "ghcr.io",
            "org/app",
            "1.0",
        )
        assert base_image.Image.parse("org/app:1.0").repository == "org/app"
        for bad in ("python", "python@" + PLACEHOLDER, "python:3.12@sha256:ab"):
            with pytest.raises(errors.ConfigError):
                base_image.Image.parse(bad)

    def test_resolving_uses_the_registry_digest_and_refuses_the_placeholder(
        self,
    ):
        digest = "sha256:" + "b" * 64
        record = base_image.Lock.resolve(
            "python:3.12-slim", fetch=lambda image: digest
        )
        assert record.digest == digest and record.image == "python:3.12-slim"
        with pytest.raises(errors.ConfigError, match="placeholder"):
            base_image.Lock.resolve(
                "python:3.12-slim", fetch=lambda image: PLACEHOLDER
            )
        with pytest.raises(errors.ConfigError, match="digest"):
            base_image.Lock.resolve(
                "python:3.12-slim", fetch=lambda image: "latest"
            )

    def test_the_lock_commands(self, tmp_path, capsys):
        lock = tmp_path / "base.lock.json"
        assert base_image.Command.main(["check", "--lock", str(lock)]) == 1
        lock.write_text(
            json.dumps({"image": "python:3.12-slim", "digest": PLACEHOLDER})
        )
        assert base_image.Command.main(["check", "--lock", str(lock)]) == 1
        digest = "sha256:" + "c" * 64
        lock.write_text(
            json.dumps({"image": "python:3.12-slim", "digest": digest})
        )
        assert base_image.Command.main(["check", "--lock", str(lock)]) == 0
        capsys.readouterr()
        assert base_image.Command.main(["argument", "--lock", str(lock)]) == 0
        assert capsys.readouterr().out.strip() == f"python@{digest}"

    @staticmethod
    def audit(*vulnerabilities):
        return {
            "dependencies": [
                {
                    "name": "numpy",
                    "version": "2.0.0",
                    "vulns": list(vulnerabilities),
                },
                {"name": "pandas", "version": "3.0.0", "vulns": []},
            ]
        }

    def test_the_gate_passes_a_clean_report_and_fails_any_pip_audit_finding(
        self,
    ):
        clean = vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
            self.audit()
        )
        assert clean["passed"] and clean["packages_scanned"] == 2
        found = vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
            self.audit({"id": "PYSEC-1", "fix_versions": ["2.0.1"]})
        )
        assert not found["passed"] and found["blocking"][0]["id"] == "PYSEC-1"

    def test_the_gate_applies_severity_and_expiring_exceptions(self):
        # Enforces website/src/pages/docs/threat-model.astro:18.
        trivy = {
            "Results": [
                {
                    "Packages": [{"Name": "openssl", "Version": "3.0"}],
                    "Vulnerabilities": [
                        {
                            "VulnerabilityID": "CVE-1",
                            "PkgName": "openssl",
                            "InstalledVersion": "3.0",
                            "Severity": "MEDIUM",
                        },
                        {
                            "VulnerabilityID": "CVE-2",
                            "PkgName": "openssl",
                            "InstalledVersion": "3.0",
                            "Severity": "CRITICAL",
                        },
                    ],
                }
            ]
        }
        verdict = vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(trivy)
        assert [item["id"] for item in verdict["blocking"]] == ["CVE-2"]
        allowed = {
            **POLICY,
            "exceptions": [
                {
                    "id": "CVE-2",
                    "reason": "not reachable",
                    "expires": "2026-12-01",
                }
            ],
        }
        assert vuln_gate.Policy(document=allowed, today=TODAY).evaluate(trivy)[
            "passed"
        ]
        expired = vuln_gate.Policy(
            document=allowed, today=datetime.date(2027, 1, 1)
        ).evaluate(trivy)
        assert not expired["passed"]

    def test_the_gate_fails_closed(self):
        # Enforces website/src/pages/docs/threat-model.astro:18.
        with pytest.raises(vuln_gate.GateError, match="no packages"):
            vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
                {"dependencies": []}
            )
        with pytest.raises(vuln_gate.GateError, match="unrecognised"):
            vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
                {"something": 1}
            )
        with pytest.raises(vuln_gate.GateError, match="fail_at_or_above"):
            vuln_gate.Policy(
                document={"fail_at_or_above": "NEVER"}, today=TODAY
            ).evaluate(self.audit())
        with pytest.raises(vuln_gate.GateError, match="lacks 'reason'"):
            vuln_gate.Policy(
                document={
                    **POLICY,
                    "exceptions": [{"id": "x", "expires": "2030-01-01"}],
                },
                today=TODAY,
            ).evaluate(self.audit())

    def test_the_gate_checks_that_the_scan_covered_the_sbom(
        self, signed_service
    ):
        # Enforces website/src/pages/docs/threat-model.astro:18.
        document = json.loads((signed_service / "sbom.cdx.json").read_text())
        covered = {
            "dependencies": [
                {"name": item["name"], "version": item["version"], "vulns": []}
                for item in document["components"]
                if item["type"] == "library"
            ]
        }
        assert vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
            covered, document
        )["passed"]
        covered["dependencies"] = [
            item for item in covered["dependencies"] if item["name"] != "numpy"
        ]
        verdict = vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
            covered, document
        )
        assert not verdict["passed"] and verdict["sbom_components_not_scanned"]

    def test_the_gate_script_exit_codes(self, tmp_path):
        report = tmp_path / "scan.json"
        command = [sys.executable, str(ROOT / "scripts" / "vuln_gate.py")]
        report.write_text(json.dumps(self.audit()))
        assert (
            subprocess.run(
                [*command, str(report)], check=False, capture_output=True
            ).returncode
            == 0
        )
        report.write_text(json.dumps(self.audit({"id": "X-1"})))
        assert (
            subprocess.run(
                [*command, str(report)], check=False, capture_output=True
            ).returncode
            == 1
        )
        report.write_text("not json")
        assert (
            subprocess.run(
                [*command, str(report)], check=False, capture_output=True
            ).returncode
            == 2
        )

    def test_the_shipped_policy_is_valid(self):
        policy = json.loads((ROOT / "deploy" / "vuln-policy.json").read_text())
        vuln_gate.Policy(document=policy, today=TODAY).enforce()
        assert policy["fail_at_or_above"] == "HIGH"

    def test_the_framework_may_be_unscanned_only_while_its_exception_lives(
        self,
        signed_service,
    ):
        # Enforces docs/SERVICE_SLO.md:148.
        # Enforces docs/ARTIFACTS.md:145.
        # Enforces website/src/pages/docs/service.astro:86.
        # Enforces website/src/pages/docs/artifacts.astro:86.
        document = json.loads((signed_service / "sbom.cdx.json").read_text())
        scanned = {
            "dependencies": [
                {"name": item["name"], "version": item["version"], "vulns": []}
                for item in document["components"]
                if item["type"] == "library" and item["name"] != "scmle"
            ]
        }
        assert "scmle" in {item["name"] for item in document["components"]}
        waived = vuln_gate.Policy(
            document=vuln_gate.DEFAULT_POLICY, today=TODAY
        ).evaluate(scanned, document)
        assert waived["passed"] and not waived["sbom_components_not_scanned"]
        expired = vuln_gate.Policy(
            document=vuln_gate.DEFAULT_POLICY, today=datetime.date(2028, 1, 1)
        ).evaluate(scanned, document)
        assert not expired["passed"]
        assert expired["sbom_components_not_scanned"] == [
            f"scmle=={scmle.__version__}"
        ]
        no_waiver = vuln_gate.Policy(document=POLICY, today=TODAY).evaluate(
            scanned, document
        )
        assert not no_waiver["passed"]

    def test_a_lock_is_refused_rather_than_cut_short(self, monkeypatch):
        # ERR-12: a missing `packaging` made every marker false and an unreadable
        # distribution's requirements were skipped, both without a word.
        from importlib import metadata

        def unreadable(name):
            raise metadata.PackageNotFoundError(name)

        with pytest.raises(errors.ArtifactError, match="cannot be read"):
            lockfile.Closure.resolve(
                ["root"], versions={"root": "1.0"}, requires=unreadable
            )
        missed = []
        closure = lockfile.Closure.resolve(
            ["root"],
            versions={"root": "1.0"},
            requires=unreadable,
            unresolved=missed,
        )
        assert closure.versions == {"root": "1.0"} and missed == ["root"]
        monkeypatch.setitem(sys.modules, "packaging", None)
        with pytest.raises(errors.ArtifactError, match="install 'packaging'"):
            lockfile.Closure.applies('python_version >= "3.8"')

    def test_a_core_install_can_build_a_runtime_lock(self):
        # `scmle package` evaluates requirement markers with `packaging`; a core
        # `pip install` must bring it, or the first package of a fresh install
        # is refused (docs/START_HERE.md, step 9).
        import tomllib

        root = pathlib.Path(__file__).resolve().parents[2]
        project = tomllib.loads((root / "pyproject.toml").read_text())
        names = [
            lockfile.Closure.canonical(
                lockfile.NAME_PATTERN.match(item).group(0)
            )
            for item in project["project"]["dependencies"]
        ]
        assert "packaging" in names
