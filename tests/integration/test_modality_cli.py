"""`scmle run --modality <kind>` on a tiny real example of every kind.

Each kind reads its source through `kinds.KINDS`, and every kind but
tabular is experimental, so the run's `--config` file opts the task's
automatic candidates in (`models.experimental`). A kind whose
optional library or program is missing skips, naming it.
"""

import json
import pathlib
import shutil

import numpy
import pandas
import pytest

from scmle import cli
from scmle.contracts import tasks
from scmle.pipeline import kinds
from tests import support
from tests.integration import test_geospatial_run
from tests.integration import test_image_kind
from tests.integration import test_video_kind
from tests.unit import test_kind_audio
from tests.unit import test_kind_document
from tests.unit import test_kind_graph
from tests.unit import test_kind_raster


class ModalityCli:
    """Fixtures and helpers the modality cli tests share."""

    @staticmethod
    def tabular(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """A table whose label follows its first column."""
        generator = numpy.random.default_rng(0)
        signal = generator.normal(size=120)
        path = root / "rows.csv"
        pandas.DataFrame(
            {
                "a": signal + generator.normal(0, 0.3, 120),
                "b": generator.normal(size=120),
                "label": (signal > 0).astype(int),
            }
        ).to_csv(path, index=False)
        return path, "label"

    @staticmethod
    def document(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """Class folders of documents."""
        return test_kind_document.KindDocument.folders(root / "corpus"), "label"

    @staticmethod
    def text(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """Class folders of plain-text and Markdown files."""
        return test_kind_document.KindDocument.folders(root / "notes"), "label"

    @staticmethod
    def graph(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """An untimed graph whose node label follows its feature."""
        folder = root / "graph"
        test_kind_graph.KindGraph.network(folder, timed=False)
        return folder, "label"

    @staticmethod
    def image(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """Class folders of PNG textures; needs Pillow."""
        pytest.importorskip(
            "PIL.Image",
            reason="the optional Pillow extra (multimodal) is missing",
        )
        test_image_kind.ImageKind.collection(root / "pictures")
        return root / "pictures", "animal"

    @staticmethod
    def video(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """A listing of moving and still clips; needs ffmpeg and ffprobe."""
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            pytest.skip("the optional ffmpeg and ffprobe programs are missing")
        table = test_video_kind.VideoKind.listing(root)[0]
        table.drop(columns=["when"]).to_csv(root / "clips.csv", index=False)
        return root / "clips.csv", "label"

    @staticmethod
    def audio(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """A manifest of WAV clips (WAV needs no optional library)."""
        return test_kind_audio.KindAudio.collection(root), "label"

    @staticmethod
    def raster(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """A manifest of `.npy` tiles with bounds (no optional library)."""
        return test_kind_raster.KindRaster.grid(root), "label"

    @staticmethod
    def geospatial(root: pathlib.Path) -> tuple[pathlib.Path, str]:
        """A GeoJSON file of labelled points."""
        path = root / "fields.geojson"
        path.write_text(
            json.dumps(
                test_geospatial_run.GeospatialRun.document(0, regression=False)
            ),
            "utf-8",
        )
        return path, "y"


SOURCES = {
    "tabular": ModalityCli.tabular,
    "document": ModalityCli.document,
    "text": ModalityCli.text,
    "graph": ModalityCli.graph,
    "image": ModalityCli.image,
    "video": ModalityCli.video,
    "audio": ModalityCli.audio,
    "raster": ModalityCli.raster,
    "geospatial": ModalityCli.geospatial,
}
"""A tiny binary or multiclass source of each kind."""

TASKS = {"audio": tasks.Task.MULTICLASS}
"""Kinds whose example is not binary."""


class TestModalityCli:
    """The modality cli tests."""

    def test_every_registered_kind_has_an_example(self):
        assert set(SOURCES) == set(kinds.KINDS)

    @pytest.mark.parametrize("modality", sorted(SOURCES))
    def test_the_command_line_runs_every_kind(self, modality, tmp_path):
        source, target = SOURCES[modality](tmp_path)
        task = TASKS.get(modality, tasks.Task.BINARY)
        models = support.Support.optin(
            task, families=["bagging", "deep_learning", "foundation"]
        )
        config = tmp_path / "config.json"
        config.write_text(
            json.dumps(
                {
                    "models": models.model_dump(mode="json"),
                    "search": {"leaders": 0},
                    "strategies": {"leaders": 0},
                    "ensemble": {"size": 0},
                }
            ),
            encoding="utf-8",
        )
        code = cli.Registry.main(
            [
                "run",
                str(source),
                "--target",
                target,
                "--modality",
                modality,
                "--budget",
                "120",
                "--folds",
                "3",
                "--enforcement",
                "cooperative",
                "--config",
                str(config),
                "--output-dir",
                str(tmp_path / "runs"),
            ]
        )
        assert code == cli.EXIT_OK
        [folder] = [
            path.parent for path in (tmp_path / "runs").rglob("evaluation.json")
        ]
        manifest = json.loads(
            (folder / "dataset_manifest.json").read_text("utf-8")
        )
        assert manifest["modality"] == modality
        evaluation = json.loads((folder / "evaluation.json").read_text("utf-8"))
        assert evaluation["task"] == task.value
        assert evaluation["opened"]
        assert (folder / "model").is_dir()

    def test_an_experimental_kind_without_the_opt_in_is_refused(
        self, tmp_path, caplog
    ):
        source, target = ModalityCli.audio(tmp_path)
        code = cli.Registry.main(
            [
                "run",
                str(source),
                "--target",
                target,
                "--modality",
                "audio",
                "--budget",
                "120",
                "--output-dir",
                str(tmp_path / "runs"),
            ]
        )
        assert code != cli.EXIT_OK
        assert "experimental" in caplog.text
