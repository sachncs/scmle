"""The Pillow guard of the image package, case by case."""

import pytest

from scmle.data.modalities import image


class TestMutationImage:
    """The mutation image tests."""

    def test_the_default_operation_is_image_data(self, monkeypatch) -> None:
        monkeypatch.setattr(image.pillow, "module", None)
        with pytest.raises(image.DependencyError) as raised:
            image.pillow.require()
        assert raised.value.details["operation"] == "image data"

    def test_a_missing_module_refuses_the_named_operation(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(image.pillow, "module", None)
        with pytest.raises(image.DependencyError) as raised:
            image.pillow.require("decode")
        assert raised.value.details["operation"] == "decode"

    def test_availability_follows_the_module(self, monkeypatch) -> None:
        monkeypatch.setattr(image.pillow, "module", None)
        assert not image.pillow.available
        monkeypatch.setattr(image.pillow, "module", object())
        assert image.pillow.available

    def test_an_available_module_is_returned(self, monkeypatch) -> None:
        module = object()
        monkeypatch.setattr(image.pillow, "module", module)
        assert image.pillow.require("decode") is module
