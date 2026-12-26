"""Golden tests of the image modality: the parts that need no Pillow, its absence, and what it adds."""

import hashlib
import io

import numpy
import pandas

from scmle.data.modalities import image
from scmle.data.modalities.image import dataset
from scmle.data.modalities.image import descriptor
from scmle.data.modalities.image import duplicates
from scmle.data.modalities.image import evidence
from scmle.data.modalities.image import linkage
from scmle.data.modalities.image import pixels
from scmle.data.modalities.image import sample
from scmle.data.modalities.image import survey
from tests.golden import extras


class Pictures:
    """Seeded pixel blocks and samples."""

    @staticmethod
    def blocks():
        """Four 32x32 RGB blocks: noise, a copy, a gradient and a flat one."""
        rng = numpy.random.default_rng(4)
        noise = rng.integers(0, 256, size=(32, 32, 3)).astype("uint8")
        gradient = numpy.repeat(numpy.linspace(0, 255, 32, dtype="uint8")[None, :, None], 32, axis=0).repeat(3, axis=2)
        return [noise, noise.copy(), gradient, numpy.full((32, 32, 3), 128, dtype="uint8")]

    @staticmethod
    def frame():
        """Descriptor rows of the blocks."""
        rows = [descriptor.describe(block, 64, 48) for block in Pictures.blocks()]
        return pandas.DataFrame(rows, columns=descriptor.names())

    @staticmethod
    def sample(index, label="a", augmentation=None):
        """A sample built directly from declared metadata."""
        payload = f"image-{index}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        return sample.Sample(
            source=f"mem://img{index}", encoded=payload, file_hash=digest, content_hash=digest, width=4, height=3,
            channels=3, mode="RGB", format="PNG", size=len(payload), label=label, augmentation=augmentation,
        )


class TestImage:
    """`descriptor`, `linkage`, `duplicates`, `pixels`, `sample`, `survey`."""

    def testdescriptor(self, golden):
        frame = Pictures.frame()
        thumbs = linkage.thumbnails(frame)
        codes = linkage.signatures(thumbs)
        observed = {
            "names": [len(descriptor.names()), descriptor.names()[:3], descriptor.names()[-4:]],
            "describe": [row[-4:] for row in frame.to_numpy()],
            "summary": [frame.to_numpy().sum(axis=1)],
            "baddescribe": [golden.capture(descriptor.describe, numpy.zeros((8, 8, 3)), 1, 1),
                            golden.capture(descriptor.describe, Pictures.blocks()[0], 0, 1)],
            "tail": [linkage.tail(distance) for distance in (0, 4, 8, 32, 64)],
            "thumbnails": thumbs.shape,
            "signatures": codes,
            "flat": linkage.flat(codes),
            "edges": linkage.edges(frame),
            "islands": duplicates.islands({0: {1}, 1: {0, 2}, 2: {1}, 3: set(), 4: {5}, 5: {4}}),
        }
        golden.check("descriptor", observed)

    def testsample(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        # The package looks for Pillow once, at import: hide what it found.
        monkeypatch.setattr(image, "PillowModule", None)
        monkeypatch.setattr(image, "PILLOW_AVAILABLE", False)
        augmented = sample.Augmentation("mem://img0", "flip", {"axis": 1}, "tool/1")
        samples = (Pictures.sample(0), Pictures.sample(1, "b"), Pictures.sample(2, None, augmented))
        profile = evidence.Profile(
            samples=3, profiled=3, truncated=False, size=30, unique=3, duplicates=0, modes=(("RGB", 3),),
            channels=((3, 3),), width_min=4, width_max=4, width_mean=4.0, height_min=3, height_max=3, height_mean=3.0,
            mean_pixel=(0.5, 0.5, 0.5), pixel_std=(0.1, 0.1, 0.1),
        ) if "mean_pixel" in evidence.Profile.__dataclass_fields__ else None
        observed = {
            "pillow": golden.capture(lambda: type(image.pillow("golden test")).__name__),
            "configure": [golden.capture(pixels.configure, size, mode) for size, mode in
                          (((32, 32), "RGB"), ((0, 32), "RGB"), ((32, 32), "CMYK"), ((32,), "RGB"))],
            "bounds": [golden.capture(sample.bounds, *case) for case in ((4, 3, 100, "s"), (0, 3, 100, "s"), (40, 30, 100, "s"), (4, 3, None, "s"))],
            "identify": [sample.identify(value) for value in (" ", "mem://x", "S3://Bucket/a.png")],
            "examine": golden.capture(sample.examine, b"not an image", None, "mem://x"),
            "augmentation": [augmented.to_dict(), augmented.identity, golden.capture(sample.Augmentation, "", "flip")],
            "sample": golden.capture(lambda: samples[0].to_dict()),
            "parse": golden.capture(sample.Sample.parse, b"\x89PNG", source="mem://p"),
            "summary": survey.augmentation(samples),
            "palette": golden.capture(survey.palette, samples, (8, 8)),
            "imprint": golden.capture(sample.imprint, None, 4, 3),
            "defects": golden.capture(survey.defects, 3, profile, (("mem://img0", "mem://img1"),), 2),
            "hazards": [survey.hazards((), [], {"str:a": 2}), survey.hazards(({"identity": "x", "labels": ["a", "b"]},), ["mem://img0"], {"str:a": 1, "unlabeled": 1})],
            "dataset": golden.capture(lambda: dataset.Dataset(samples).digest),
            "split": golden.capture(lambda: dataset.Dataset(samples).split(0.3, 0.3, seed=0)),
            "curate": golden.capture(lambda: dataset.Dataset(samples).curate().to_dict()),
            "empty": golden.capture(dataset.Dataset, ()),
        }
        golden.check("sample", observed)

    def testpillow(self, golden, monkeypatch):
        extras.Extras.need("multimodal")
        extras.Extras.hide(monkeypatch, keep=("multimodal",))
        samples = (Pictures.sample(0), Pictures.sample(1, "b"))
        output = io.BytesIO()
        image.pillow().fromarray(Pictures.blocks()[2]).save(output, format="PNG")
        observed = {
            "decoded": golden.capture(lambda: sample.Sample.parse(output.getvalue(), source="mem://png").to_dict()),
            "pillow": golden.capture(lambda: type(image.pillow("golden test")).__name__),
            "examine": golden.capture(sample.examine, b"not an image", None, "mem://x"),
            "parse": golden.capture(sample.Sample.parse, b"\x89PNG", source="mem://p"),
            "palette": golden.capture(survey.palette, samples, (8, 8)),
            "curate": golden.capture(lambda: dataset.Dataset(samples).curate().to_dict()),
        }
        golden.check("pillow", observed)
