"""Guarantees of docs/API_STABILITY.md that no other test enforced."""

import json
import pathlib
import shutil
import sys
import types

import numpy
import pandas
import pytest

import scmle.artifacts.bundle
from scmle.assurance.admissibility.screen import vetting
from scmle.assurance.detectors import certificates
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import tasks
import scmle.models.registry
from scmle.preparation import preprocessing
from scripts import check_api_compatibility

SNAPSHOT = (
    pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "public_api.json"
)
CONTRACT = (
    "Bundle",
    "Deployment",
    "Image",
    "Probes",
    "Provider",
    "Resources",
    "Runtime",
    "Secret",
)
SECURITY = {
    "scmle.security.tokens": ("Key", "Keystore", "Revocations"),
    "scmle.security.jwt": ("Principal", "Verifier"),
    "scmle.security.access": ("DeniedError", "Gateway", "Limiter"),
    "scmle.security.audit": ("Log",),
}
GOVERNED = (
    "scmle.runtime.retry",
    "scmle.storage.objectstore",
    "scmle.data.store.processing",
    "scmle.data.store.quality",
    "scmle.data.store.snapshot",
)


class TestDocApiStability:
    """The doc api stability tests."""

    @staticmethod
    def surfaces():
        """The `surfaces` block of the checked-in snapshot.

        Returns:
            A mapping from module name to its pinned names and signatures.
        """
        return json.loads(SNAPSHOT.read_text(encoding="utf-8"))["surfaces"]

    def test_the_deployment_contract_is_pinned_and_every_change_is_reported(
        self,
    ):
        """Enforces docs/API_STABILITY.md:202.

        Also enforces website/src/pages/docs/api-stability.astro:33.
        """
        pinned = self.surfaces()["scmle.deploy.contract"]
        for name in CONTRACT:
            assert pinned[name]["signature_sha256"], name
        expected = check_api_compatibility.current_snapshot()
        changed = json.loads(json.dumps(expected))
        block = changed["surfaces"]["scmle.deploy.contract"]
        block["Extra"] = dict(block["Runtime"])
        block.pop("Provider")
        block["Deployment"]["signature_sha256"] = "changed"
        found = check_api_compatibility.differences(expected, changed)
        assert "surface added: scmle.deploy.contract.Extra" in found
        assert "surface removed: scmle.deploy.contract.Provider" in found
        assert (
            "surface contract changed: scmle.deploy.contract.Deployment"
            in found
        )

    @pytest.mark.parametrize("module", sorted(SECURITY))
    def test_the_security_names_are_pinned_in_the_snapshot(self, module):
        """Enforces docs/API_STABILITY.md:209."""
        pinned = self.surfaces()[module]
        for name in SECURITY[module]:
            assert pinned[name]["signature_sha256"], name

    @pytest.mark.parametrize("module", GOVERNED)
    def test_the_governed_data_modules_are_pinned_in_the_snapshot(self, module):
        """Enforces docs/API_STABILITY.md:222."""
        pinned = self.surfaces()[module]
        assert pinned
        assert all(entry["signature_sha256"] for entry in pinned.values())

    def test_a_portrait_has_an_empty_leakage_field_and_writes_its_key(self):
        """Enforces docs/API_STABILITY.md:54.

        Also enforces website/src/pages/docs/api-stability.astro:61.
        """
        portrait = data.Portrait(
            manifest=data.Manifest(
                identifier="ds",
                digests={"schema": "schema", "data": "data"},
                rows=3,
                columns=1,
                target="y",
            ),
            statistics={},
            quality=(),
            risks=(),
            summary={},
            plan=data.Blueprint(numeric=("x",), categorical=()),
        )
        assert portrait.leakage == {}
        assert portrait.blockers == ()
        assert portrait.encode()["leakage"] == {}

    def test_a_multiclass_copy_of_the_target_blocks_in_a_run_screen(self):
        """Enforces docs/API_STABILITY.md:54 and docs/ARTIFACTS.md:37.

        The screen a run uses lets every mechanism gate, so a suspect blocks for
        a three-class target too, not only for a binary one.

        Also enforces website/src/pages/docs/api-stability.astro:63.
        Also enforces website/src/pages/docs/artifacts.astro:15.
        """
        rng = numpy.random.default_rng(0)
        frame = pandas.DataFrame(
            {f"x{i}": rng.normal(size=300) for i in range(3)}
        )
        frame["y"] = rng.choice(["a", "b", "c"], 300)
        frame["leak"] = frame["y"].map({"a": 0.0, "b": 1.0, "c": 2.0})
        found = vetting.Vetting.certified("y", "classification", 7).vet(
            frame, ["x0", "x1", "x2", "leak"]
        )
        assert set(found.gates.values()) == {certificates.Authority.GATING}
        assert [f.feature for f in found.blocking] == ["leak"]
        assert found.encode()["blocking"] == ["leak"]

    @pytest.fixture(scope="module")
    def saved(self, tmp_path_factory):
        """A small trained bundle saved by this build.

        Returns:
            The bundle and the directory it was saved to.
        """
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"num": rng.normal(size=120), "cat": rng.choice(["a", "b"], 120)}
        )
        target = pandas.Series((features.num > 0).astype(int))
        plan = data.Blueprint(numeric=("num",), categorical=("cat",))
        registry = scmle.models.registry.Catalog.stock()
        pipe = (
            preprocessing.Candidate(plan=plan)
            .instantiate(
                registry.get("logistic_regression"), tasks.Task.BINARY, 0
            )
            .fit(features, target)
        )
        bundle = scmle.artifacts.bundle.Bundle.create(
            pipe, plan, features, "y", "binary_classification", "roc_auc", "lr"
        )
        return bundle, bundle.save(tmp_path_factory.mktemp("bundle") / "m")

    @pytest.mark.parametrize("earlier", [1, 2, 3, 4, 5, 6, 7, 8, 9])
    def test_a_bundle_of_every_earlier_format_is_refused_with_retrain(
        self, saved, tmp_path, earlier
    ):
        """Enforces docs/API_STABILITY.md:485-491."""
        assert scmle.artifacts.bundle.BUNDLE_FORMAT == 10
        directory = tmp_path / "earlier"
        shutil.copytree(saved[1], directory)
        path = directory / scmle.artifacts.bundle.MANIFEST_FILE
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["format"] = earlier
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(errors.ArtifactError) as raised:
            scmle.artifacts.bundle.Bundle.load(directory, trusted=True)
        message = str(raised.value)
        assert f"unsupported bundle format {earlier}" in message
        assert "retrain and save it again" in message

    def test_a_member_naming_a_missing_class_is_refused_as_an_artifact_error(
        self, saved, tmp_path, monkeypatch
    ):
        """Enforces docs/API_STABILITY.md:491-493."""
        bundle = saved[0]
        home = types.ModuleType("scmlehome")
        home.Thing = type("Thing", (), {"__module__": "scmlehome"})
        monkeypatch.setitem(sys.modules, "scmlehome", home)
        kept = bundle.calibrator
        try:
            bundle.calibrator = home.Thing()
            directory = bundle.save(tmp_path / "moved")
        finally:
            bundle.calibrator = kept
        # The module stays, but the class it named is gone.
        del home.Thing
        with pytest.raises(errors.ArtifactError, match="retrain") as raised:
            scmle.artifacts.bundle.Bundle.load(directory, trusted=True)
        assert isinstance(raised.value.__cause__, AttributeError)
