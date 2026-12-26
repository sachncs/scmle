"""The locked dependencies clear the known vulnerabilities pip-audit found
(plan/claims/c9.md, cause 3), and the lock honours every declared floor."""

import pathlib
import tomllib

from packaging import requirements
from packaging import version

ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestDependencyFloors:
    """Security floors in pyproject.toml and the versions uv.lock holds."""

    # The first release pip-audit names as fixing every finding in the
    # version locked before it (plan/claims/c9.md, cause 3).
    FIXED = {
        "filelock": "4.3.0",
        "docutils": "0.23.1",
        "mlflow": "3.18.0",
        "mlflow-skinny": "3.18.0",
        "pypdf": "7.2.0",
        "sqlparse": "0.6.1",
        "transformers": "5.25.0",
    }

    def project(self):
        """The parsed pyproject.toml."""
        return tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))

    def locked(self):
        """Package name to every version uv.lock holds for it."""
        lock = tomllib.loads((ROOT / "uv.lock").read_text("utf-8"))
        held: dict[str, list[version.Version]] = {}
        for package in lock["package"]:
            held.setdefault(package["name"], []).append(
                version.Version(package["version"])
            )
        return held

    def declared(self):
        """Every requirement in the extras and the uv constraints."""
        project = self.project()
        listed = [
            requirements.Requirement(text)
            for extra in project["project"]["optional-dependencies"].values()
            for text in extra
            if not text.startswith("scmle[")
        ]
        listed += [
            requirements.Requirement(text)
            for text in project["tool"]["uv"]["constraint-dependencies"]
        ]
        return listed

    def test_every_vulnerable_package_has_its_fixed_floor(self):
        floors: dict[str, set[str]] = {}
        for requirement in self.declared():
            for each in requirement.specifier:
                if each.operator == ">=":
                    floors.setdefault(requirement.name, set()).add(each.version)
        for name, fixed in self.FIXED.items():
            assert floors.get(name), f"{name} has no floor"
            assert all(
                version.Version(f) >= version.Version(fixed)
                for f in floors[name]
            ), f"{name} floors {floors[name]} below {fixed}"

    def test_the_lock_meets_every_floor(self):
        held = self.locked()
        for name, fixed in self.FIXED.items():
            assert held.get(name), f"{name} is not locked"
            assert min(held[name]) >= version.Version(fixed), name
        for requirement in self.declared():
            for each in held.get(requirement.name, []):
                assert requirement.specifier.contains(each, prereleases=True), (
                    f"{requirement.name} {each} breaks {requirement}"
                )
