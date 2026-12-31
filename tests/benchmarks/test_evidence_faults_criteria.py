"""Claim C1's other two clauses: registration enforced, certificates read."""

from pathlib import Path

import pytest

from benchmarks import registry
from benchmarks.evidence import faults
from benchmarks.evidence.faults import criteria
from scmle.contracts import errors


class TestEvidenceFaultsCriteria:
    """The evidence faults criteria tests."""

    @staticmethod
    def plant(folder: Path, text: str) -> Path:
        """A one-module package named `scmle` holding `text`."""
        package = folder / "scmle"
        package.mkdir()
        (package / "__init__.py").write_text('"""Planted."""\n')
        (package / "gate.py").write_text(text)
        return package

    def test_a_gate_that_registers_nothing_fails_the_registry_check(
        self,
    ) -> None:
        # Enforces docs/preregistration/c1.md:9.
        found = criteria.registration()
        assert found["site"] == f"scmle.{criteria.PLANT}:refuse"
        assert found["flagged"] == [
            f"unregistered gate: scmle.{criteria.PLANT}:refuse raises BlockedError"
        ]
        assert found["steps"], "no CI step runs the registry check"
        assert all(s["enforced"] for s in found["steps"]), found["steps"]

    def test_registration_fails_while_the_code_has_unregistered_gates(
        self,
    ) -> None:
        found = {
            "flagged": ["x"],
            "steps": [{"enforced": True}],
            "baseline": [],
        }
        assert (
            faults.clause("registration", {"registration": found})[1] == "pass"
        )
        stale = {**found, "baseline": ["unregistered gate: a:b raises X"]}
        assert (
            faults.clause("registration", {"registration": stale})[1] == "fail"
        )
        silent = {**found, "flagged": []}
        assert (
            faults.clause("registration", {"registration": silent})[1] == "fail"
        )
        loose = {**found, "steps": [{"enforced": False}]}
        assert (
            faults.clause("registration", {"registration": loose})[1] == "fail"
        )

    def test_a_ci_step_allowed_to_fail_is_not_enforced(
        self, tmp_path: Path
    ) -> None:
        workflow = tmp_path / "ci.yml"
        workflow.write_text(
            "jobs:\n"
            "  a:\n"
            "    steps:\n"
            "      - run: uv run python -m benchmarks.registry\n"
            "        continue-on-error: true\n"
            "      - run: uv run python -m benchmarks.registry || true\n"
            "  b:\n"
            "    steps:\n"
            "      - run: uv run python -m benchmarks.registry > /dev/null\n"
        )
        found = criteria.steps(workflow)
        assert [s["enforced"] for s in found] == [False, False, True]

    def test_a_store_named_only_in_a_docstring_has_no_reader(
        self,
        tmp_path: Path,
    ) -> None:
        stores = tmp_path / "stores"
        stores.mkdir()
        (stores / "read.json").write_text("{}")
        (stores / "unread.json").write_text("{}")
        package = self.plant(
            tmp_path,
            '"""Mentions unread.json."""\n'
            'PATH = "read.json"\n'
            "def f():\n"
            '    """Also unread.json."""\n',
        )
        assert criteria.readers(stores, package) == {
            "read.json": ["scmle.gate"],
            "unread.json": [],
        }

    def test_every_certificate_store_is_read_by_product_code(self) -> None:
        # Enforces docs/preregistration/c1.md:10.
        unread = [s for s, found in criteria.readers().items() if not found]
        assert not unread, f"certificate stores no product code reads: {unread}"

    def test_an_unread_store_fails_the_certificate_clause(self) -> None:
        read = {"a.json": ["scmle.x"]}
        assert (
            faults.clause("certificates", {"certificates": read})[1] == "pass"
        )
        unread = {**read, "b.json": []}
        text, verdict = faults.clause("certificates", {"certificates": unread})
        assert verdict == "fail"
        assert text.startswith("1 of 2 certificate stores read by no product")
        assert "b.json" in text

    def test_a_document_without_the_clauses_is_not_measured(self) -> None:
        for name in ("registration", "certificates"):
            assert faults.clause(name, {})[1] == "not measured"
        with pytest.raises(errors.InputError):
            faults.clause("other", {})

    def test_the_planted_site_is_the_registry_scan_format(
        self, tmp_path: Path
    ) -> None:
        package = self.plant(tmp_path, criteria.PLANTED)
        assert registry.scan(package) == {"scmle.gate:refuse": "BlockedError"}
