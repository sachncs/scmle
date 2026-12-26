"""The ONNX export without its extra refuses and names the extra.

Enforces docs/TUTORIAL.md:493-495: where skl2onnx or onnxruntime cannot be
imported (the free-threaded Python 3.14 build has no onnxruntime wheel), the
export raises an `ArtifactError` that names the missing `onnx` extra.
"""

import importlib

import pytest

from scmle.contracts import errors
from scmle.inference import onnx_export


class TestOnnxExtra:
    """`onnx_export.export` when a module of the extra is missing."""

    @pytest.mark.parametrize("missing", ["skl2onnx", "onnxruntime"])
    def test_the_export_refuses_naming_the_extra(
        self, monkeypatch, tmp_path, missing
    ):
        """Enforces docs/TUTORIAL.md:493-495."""
        real = importlib.import_module

        def absent(name, *args, **kwargs):
            if name == missing:
                raise ModuleNotFoundError(f"No module named {name!r}")
            return real(name, *args, **kwargs)

        monkeypatch.setattr(onnx_export.importlib, "import_module", absent)
        # The extra is checked before the bundle is read, so any object
        # stands in for one.
        with pytest.raises(errors.ArtifactError, match="'onnx' extra"):
            onnx_export.export(object(), tmp_path / "model.onnx")
        assert not (tmp_path / "model.onnx").exists()
