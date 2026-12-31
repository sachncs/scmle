"""The bounded modality lifecycle is gone; the kinds path replaces it.

Plan item 1.J, final step: the in-memory preparers live in
`kinds.preparers`, and `project.Modality` and `non_tabular.Modeler` train on
the shared engine and package through `kinds.package`.
"""

import importlib.util
import pathlib

import pytest

import scmle
from scmle.contracts import capabilities
from scmle.contracts import errors
from scmle.data.modalities import geospatial
from scmle.pipeline.kinds import prepared
from scmle.pipeline.kinds.preparers import audio
from scmle.pipeline.kinds.preparers import document
from scmle.pipeline.kinds.preparers import graph
from scmle.pipeline.kinds.preparers import image
from scmle.pipeline.kinds.preparers import raster
from scmle.pipeline.kinds.preparers import video
import scmle.pipeline.kinds.preparers.geospatial

PREPARERS = (
    audio.Audio,
    document.Document,
    document.Plaintext,
    graph.Graph,
    image.Image,
    raster.Imagery,
    video.Footage,
    scmle.pipeline.kinds.preparers.geospatial.Geospatial,
)


class TestLifecycleDeletion:
    """The lifecycle deletion tests."""

    def test_the_modality_lifecycle_package_is_deleted(self):
        """No module of the bounded lifecycle is importable any more."""
        assert (
            importlib.util.find_spec("scmle.pipeline.modality_lifecycle")
            is None
        )
        folder = pathlib.Path(scmle.__file__).parent / "pipeline"
        assert not (folder / "modality_lifecycle").exists()

    @pytest.mark.parametrize("kind", PREPARERS, ids=lambda kind: kind.__name__)
    def test_every_built_in_preparer_is_a_kinds_preparer(self, kind):
        """The seven preparers (and the text one) are on the kinds path."""
        assert issubclass(kind, prepared.Preparer)
        assert kind.__module__.startswith("scmle.pipeline.kinds.preparers.")

    def test_a_blocked_curation_is_refused_before_any_row_is_made(self):
        """`screen` stops a preparer whose curation has a blocking finding."""
        features = tuple(
            geospatial.Placemark(
                identifier=f"feature-{index}",
                geometry={"type": "Point", "coordinates": [float(index), 0.0]},
                label="alpha" if index % 2 else "beta",
            )
            for index in range(8)
        )
        dataset = geospatial.Dataset(features=features, crs="")
        with pytest.raises(errors.InputError, match="blocking"):
            scmle.pipeline.kinds.preparers.geospatial.Geospatial(
                dataset, block_size=1.0
            ).screen()

    def test_the_opt_in_is_refused_by_capability(self):
        """Without the opt-in a modality run is refused by name."""
        with pytest.raises(capabilities.UnsupportedError) as caught:
            prepared.Preparer.consent(False, "document")
        assert caught.value.details["modality"] == "document"
        with pytest.raises(errors.KindError, match="experimental_opt_in"):
            prepared.Preparer.consent(1, "document")  # type: ignore[arg-type]
        with pytest.raises(errors.InputError, match="signing key"):
            prepared.Preparer.vet("", 1)
        with pytest.raises(errors.KindError, match="seed"):
            prepared.Preparer.vet("key", True)
