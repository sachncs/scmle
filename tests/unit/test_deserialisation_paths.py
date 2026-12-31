"""One attack per deserialisation path: unauthenticated bytes never run (C9).

`scmle.security.deserialisation` lists every call site that unpickles. For
each, an attack below writes a tripwire pickle (one that records it ran when
loaded) into the file that path reads, unsigned and then signed with the
wrong key, and calls the public entry point with the right key. The path
must refuse, and the tripwire must never fire. A site the scanner finds with
no attack here fails `test_every_site_has_an_attack`.

The positive control, `test_attack_reaches_the_sink`, signs the same
tripwire with the right key and requires it to fire: a site that refuses
for another reason before it reaches its deserialiser proves nothing. A
round trip reads no input, so it has one attack, that it opens no file, and
no control.
"""

import builtins
from collections.abc import Callable
import contextlib
import dataclasses
import hashlib
import io
import json
import pathlib

import joblib
import numpy
import pandas
import pytest

from scmle import envelope
from scmle.artifacts.bundle import layout
from scmle.artifacts.bundle import model
from scmle.artifacts.bundle import seal
from scmle.contracts import data
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.contracts import tasks
from scmle.evaluation.holistic import probe
from scmle.models import conformance
from scmle.models import documents
from scmle.models import images
from scmle.models.deeplearning import jepa
from scmle.models.deeplearning import torch
import scmle.models.registry
from scmle.pipeline.stages import training
from scmle.preparation import preprocessing
from scmle.security import deserialisation

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = "the right key, long enough for hmac"
WRONG = "the wrong key, also long enough"
TRIPPED: list[str] = []


class DeserialisationPaths:
    """Fixtures and helpers the deserialisation paths tests share."""

    @staticmethod
    def trip() -> None:
        """Records that a tripwire pickle was unpickled."""
        TRIPPED.append("tripwire ran")

    @staticmethod
    def tripwire() -> bytes:
        buffer = io.BytesIO()
        joblib.dump(Tripwire(), buffer)
        return buffer.getvalue()

    @staticmethod
    def bundle(folder: pathlib.Path, key: str | None) -> None:
        rng = numpy.random.default_rng(0)
        features = pandas.DataFrame(
            {"num": rng.normal(size=60), "cat": rng.choice(["a", "b"], 60)}
        )
        target = pandas.Series((features.num > 0).astype(int))
        plan = data.Blueprint(numeric=("num",), categorical=("cat",))
        adapter = scmle.models.registry.Catalog.stock().get(
            "logistic_regression"
        )
        pipe = (
            preprocessing.Candidate(plan=plan)
            .instantiate(adapter, tasks.Task.BINARY, 0)
            .fit(features, target)
        )
        made = model.Bundle.create(
            pipe, plan, features, "y", "binary_classification", "roc_auc", "lr"
        )
        made.save(folder, signing_key=key)
        payload = DeserialisationPaths.tripwire()
        (folder / layout.MODEL_FILE).write_bytes(payload)
        manifest = json.loads(
            (folder / layout.MANIFEST_FILE).read_text("utf-8")
        )
        manifest["files"][layout.MODEL_FILE] = hashlib.sha256(
            payload
        ).hexdigest()
        text = json.dumps(manifest, indent=2)
        (folder / layout.MANIFEST_FILE).write_text(text, encoding="utf-8")
        if key is not None:
            (folder / seal.SIGNATURE_FILE).write_text(
                json.dumps(
                    seal.Signature(key=key.encode()).encode(text.encode())
                ),
                encoding="utf-8",
            )

    @staticmethod
    def bundled(
        tmp_path: pathlib.Path, key: str | None
    ) -> Callable[[], object]:
        DeserialisationPaths.bundle(tmp_path / "b", key)
        return lambda: model.Bundle.load(tmp_path / "b", signing_key=KEY)

    @staticmethod
    def checkpointed(kind):
        def plant(
            tmp_path: pathlib.Path, key: str | None
        ) -> Callable[[], object]:
            path = tmp_path / "checkpoint.envelope"
            meta = {"schema_version": kind.VERSION}
            if hasattr(kind, "CHECKPOINT_FORMAT"):
                meta["format"] = kind.CHECKPOINT_FORMAT
            envelope.Envelope(
                meta=meta, payload=DeserialisationPaths.tripwire()
            ).seal(path, key)
            return lambda: kind.restore(path, signing_key=KEY)

        return plant

    @staticmethod
    def packaged(module):
        def plant(
            tmp_path: pathlib.Path, key: str | None
        ) -> Callable[[], object]:
            payload = tmp_path / "model.joblib"
            payload.write_bytes(DeserialisationPaths.tripwire())
            manifest = {
                "schema_version": module.archive.MANIFEST,
                "model_path": "model.joblib",
                "artifact_digest": module.Classifier.checksum(payload),
            }
            if key is not None:
                manifest = envelope.Manifest(content=manifest).sign(key)
            (tmp_path / "manifest.json").write_text(json.dumps(manifest))
            return lambda: module.Classifier.load(tmp_path, signing_key=KEY)

        return plant

    @staticmethod
    def kept(tmp_path: pathlib.Path, key: str | None) -> Callable[[], object]:
        """Plants a tripwire as a kept product, in the envelope `Kept.save` writes.

        The header names the product and the digest the stage record names, as
        `Kept.load` requires before it unpickles, so only the key decides.
        """
        return DeserialisationPaths.sealed(
            tmp_path,
            key,
            hashlib.sha256(DeserialisationPaths.tripwire()).hexdigest(),
        )

    @staticmethod
    def sealed(
        tmp_path: pathlib.Path, key: str | None, named: str
    ) -> Callable[[], object]:
        """Seals a kept tripwire whose header names `named` as its digest."""
        path = tmp_path / "04-trainstage.product"
        payload = DeserialisationPaths.tripwire()
        meta = {"product": "Search", "digest": named}
        envelope.Envelope(meta=meta, payload=payload).seal(path, key)
        expected = hashlib.sha256(payload).hexdigest()

        def load() -> object:
            patch = pytest.MonkeyPatch()
            patch.setenv(signing.SIGNING_KEY_ENV, KEY)
            try:
                return training.Search.load(path, expected)
            finally:
                patch.undo()

        return load

    @staticmethod
    def roundtrip(
        tmp_path: pathlib.Path, key: str | None
    ) -> Callable[[], object]:
        """The round trip loads only what it dumped: it opens no file at all.

        It reads no input, so there is nothing to sign or plant; the call
        returns None when it ran without opening a file.
        """
        adapter = scmle.models.registry.Catalog.stock().get(
            "logistic_regression"
        )
        features, target = conformance.Toy.draw(tasks.Task.BINARY)

        def load() -> None:
            real = builtins.open

            def refuse(*args, **kwargs):
                raise AssertionError(f"the round trip opened {args[:1]}")

            builtins.open = refuse
            try:
                conformance.Audit(adapter).smoke(
                    tasks.Task.BINARY, features, target
                )
            finally:
                builtins.open = real

        return load

    @staticmethod
    def reloaded(
        tmp_path: pathlib.Path, key: str | None
    ) -> Callable[[], object]:
        """The holistic probes' round trip also opens no file at all.

        `probe.Stored.reload` reads a model back from bytes it dumped into an
        empty in-process buffer (A7's stored path, H23's deployed copy).
        """
        adapter = scmle.models.registry.Catalog.stock().get(
            "logistic_regression"
        )
        features, target = conformance.Toy.draw(tasks.Task.BINARY)
        fitted = adapter.build(tasks.Task.BINARY, 0, adapter.params).fit(
            features, target
        )

        def load() -> None:
            real = builtins.open

            def refuse(*args, **kwargs):
                raise AssertionError(f"the round trip opened {args[:1]}")

            builtins.open = refuse
            try:
                probe.Stored(estimator=fitted).reload()
            finally:
                builtins.open = real

        return load


class Tripwire:
    """A pickle that calls `trip` when it is loaded."""

    def __reduce__(self):
        return (DeserialisationPaths.trip, ())


@dataclasses.dataclass(frozen=True)
class Attack:
    """How to plant a tripwire for one site, and how that site refuses it.

    Attributes:
        plant: Writes the tripwire, signed with a key or unsigned (None),
            and returns the call that loads it through the site.
        refusal: The error the site raises on unauthenticated bytes; None
            when it refuses by returning None.
    """

    plant: Callable[[pathlib.Path, str | None], Callable[[], object]]
    refusal: type[Exception] | None = errors.ArtifactError


ATTACKS = {
    "scmle.artifacts.bundle.archive:Members.unpickle": Attack(
        DeserialisationPaths.bundled
    ),
    "scmle.evaluation.holistic.probe:Stored.reload": Attack(
        DeserialisationPaths.reloaded, None
    ),
    "scmle.models.conformance:Audit.smoke": Attack(
        DeserialisationPaths.roundtrip, None
    ),
    "scmle.models.deeplearning.estimators:Estimator.restore": Attack(
        DeserialisationPaths.checkpointed(torch.Classifier)
    ),
    "scmle.models.deeplearning.jepa:Embedder.restore": Attack(
        DeserialisationPaths.checkpointed(jepa.Embedder)
    ),
    "scmle.models.packaging:Archive.load": Attack(
        DeserialisationPaths.packaged(documents)
    ),
    "scmle.pipeline.products:Kept.load": Attack(
        DeserialisationPaths.kept, None
    ),
}
# Sites that read no input: one attack each, and no positive control.
ROUNDTRIP = {
    "scmle.evaluation.holistic.probe:Stored.reload",
    "scmle.models.conformance:Audit.smoke",
}
CASES = [
    pytest.param(site, key, id=f"{site}-{label}")
    for site in sorted(ATTACKS)
    for key, label in (
        [(None, "no-input")]
        if site in ROUNDTRIP
        else [(None, "unsigned"), (WRONG, "wrong-key")]
    )
]


class TestDeserialisationPaths:
    """The deserialisation paths tests."""

    @pytest.fixture(autouse=True)
    def clean(self, monkeypatch):
        TRIPPED.clear()
        monkeypatch.delenv(signing.SIGNING_KEY_ENV, raising=False)
        monkeypatch.delenv(signing.SIGNING_KEY_FILE_ENV, raising=False)
        monkeypatch.delenv(envelope.ENVIRONMENT, raising=False)
        yield
        assert not TRIPPED, "a tripwire pickle was unpickled"

    def test_every_site_has_an_attack(self):
        sites = deserialisation.Package(ROOT / "scmle").sites()
        assert {s.key for s in sites} == set(ATTACKS)
        assert {s.key for s in sites if s.verdict == "roundtrip"} == ROUNDTRIP

    @pytest.mark.parametrize(("site", "key"), CASES)
    def test_unauthenticated_bytes_never_run(self, site, key, tmp_path):
        attack = ATTACKS[site]
        load = attack.plant(tmp_path, key)
        if attack.refusal is None:
            assert load() is None
        else:
            with pytest.raises(attack.refusal):
                load()
        assert not TRIPPED

    @pytest.mark.parametrize("site", sorted(set(ATTACKS) - ROUNDTRIP))
    def test_attack_reaches_the_sink(self, site, tmp_path):
        load = ATTACKS[site].plant(tmp_path, KEY)
        with contextlib.suppress(Exception):
            # what the site does with the tripwire's None is not the question
            load()
        assert TRIPPED, f"{site} refused correctly signed bytes before its sink"
        TRIPPED.clear()

    @pytest.mark.parametrize(
        "key", [None, WRONG], ids=["unsigned", "wrong-key"]
    )
    def test_the_image_archive_shares_the_package_refusal(self, key, tmp_path):
        """The image model loads through the same `packaging.Archive.load`."""
        with pytest.raises(
            ATTACKS["scmle.models.packaging:Archive.load"].refusal
        ):
            DeserialisationPaths.packaged(images)(tmp_path, key)()
        assert not TRIPPED

    def test_kept_refuses_a_signed_product_the_record_does_not_name(
        self, tmp_path
    ):
        """A right-key envelope of another digest (or of none) is not unpickled.

        The authenticated header digest must be the one the stage record names,
        so a signed product of another run or stage never reaches the sink.
        """
        assert DeserialisationPaths.sealed(tmp_path, KEY, "0" * 64)() is None
        path = tmp_path / "04-trainstage.product"
        envelope.Envelope(
            meta={"product": "Search"}, payload=DeserialisationPaths.tripwire()
        ).seal(path, KEY)
        expected = hashlib.sha256(DeserialisationPaths.tripwire()).hexdigest()
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv(signing.SIGNING_KEY_ENV, KEY)
            assert training.Search.load(path, expected) is None
        assert not TRIPPED
