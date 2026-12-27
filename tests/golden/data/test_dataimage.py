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
        gradient = numpy.repeat(
            numpy.linspace(0, 255, 32, dtype="uint8")[None, :, None], 32, axis=0
        ).repeat(3, axis=2)
        return [
            noise,
            noise.copy(),
            gradient,
            numpy.full((32, 32, 3), 128, dtype="uint8"),
        ]

    @staticmethod
    def frame():
        """Descriptor rows of the blocks."""
        rows = [
            descriptor.Descriptor(pixels=block, width=64, height=48).describe()
            for block in Pictures.blocks()
        ]
        return pandas.DataFrame(rows, columns=descriptor.Descriptor.names())

    @staticmethod
    def sample(index, label="a", augmentation=None):
        """A sample built directly from declared metadata."""
        payload = f"image-{index}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        return sample.Sample(
            source=f"mem://img{index}",
            encoded=payload,
            file_hash=digest,
            content_hash=digest,
            width=4,
            height=3,
            channels=3,
            mode="RGB",
            format="PNG",
            size=len(payload),
            label=label,
            augmentation=augmentation,
        )


class TestImage:
    """`descriptor`, `linkage`, `duplicates`, `pixels`, `sample`, `survey`."""

    def testdescriptor(self, golden):
        frame = Pictures.frame()
        thumbs = linkage.Linkage(frame=frame).thumbnails()
        codes = linkage.Linkage.signatures(thumbs)
        observed = {
            "names": [
                len(descriptor.Descriptor.names()),
                descriptor.Descriptor.names()[:3],
                descriptor.Descriptor.names()[-4:],
            ],
            "describe": [row[-4:] for row in frame.to_numpy()],
            "summary": [frame.to_numpy().sum(axis=1)],
            "baddescribe": [
                golden.capture(
                    descriptor.Descriptor(
                        pixels=numpy.zeros((8, 8, 3)), width=1, height=1
                    ).describe
                ),
                golden.capture(
                    descriptor.Descriptor(
                        pixels=Pictures.blocks()[0], width=0, height=1
                    ).describe
                ),
            ],
            "tail": [
                linkage.Linkage.tail(distance) for distance in (0, 4, 8, 32, 64)
            ],
            "thumbnails": thumbs.shape,
            "signatures": codes,
            "flat": linkage.Linkage.flat(codes),
            "edges": linkage.Linkage(frame=frame).edges(),
            "islands": duplicates.Duplicates.islands(
                {0: {1}, 1: {0, 2}, 2: {1}, 3: set(), 4: {5}, 5: {4}}
            ),
        }
        golden.check("descriptor", observed)

    def testsample(self, golden, monkeypatch):
        extras.Extras.hide(monkeypatch)
        # The package looks for Pillow once, at import: hide what it found.
        monkeypatch.setattr(image.pillow, "module", None)
        augmented = sample.Augmentation(
            source="mem://img0",
            operation="flip",
            parameters={"axis": 1},
            tool="tool/1",
        )
        samples = (
            Pictures.sample(0),
            Pictures.sample(1, "b"),
            Pictures.sample(2, None, augmented),
        )
        profile = (
            evidence.Profile(
                samples=3,
                profiled=3,
                truncated=False,
                size=30,
                unique=3,
                duplicates=0,
                modes=(("RGB", 3),),
                channels=((3, 3),),
                width_min=4,
                width_max=4,
                width_mean=4.0,
                height_min=3,
                height_max=3,
                height_mean=3.0,
                mean_pixel=(0.5, 0.5, 0.5),
                pixel_std=(0.1, 0.1, 0.1),
            )
            if "mean_pixel" in evidence.Profile.__dataclass_fields__
            else None
        )
        observed = {
            "pillow": golden.capture(
                lambda: type(image.pillow.require("golden test")).__name__
            ),
            "configure": [
                golden.capture(pixels.Pixels.configure, size, mode)
                for size, mode in (
                    ((32, 32), "RGB"),
                    ((0, 32), "RGB"),
                    ((32, 32), "CMYK"),
                    ((32,), "RGB"),
                )
            ],
            "bounds": [
                golden.capture(sample.Sample.bounds, *case)
                for case in (
                    (4, 3, 100, "s"),
                    (0, 3, 100, "s"),
                    (40, 30, 100, "s"),
                    (4, 3, None, "s"),
                )
            ],
            "identify": [
                sample.Sample.identify(value)
                for value in (" ", "mem://x", "S3://Bucket/a.png")
            ],
            "examine": golden.capture(
                sample.Sample.examine, b"not an image", None, "mem://x"
            ),
            "augmentation": [
                augmented.encode(),
                augmented.identity,
                golden.capture(
                    lambda: sample.Augmentation(source="", operation="flip")
                ),
            ],
            "sample": golden.capture(samples[0].encode),
            "parse": golden.capture(
                sample.Sample.parse, b"\x89PNG", source="mem://p"
            ),
            "summary": dataset.Dataset(samples=samples).augmentation(),
            "palette": golden.capture(
                lambda: dataset.Dataset(samples=samples).palette(
                    len(samples), (8, 8)
                )
            ),
            "imprint": golden.capture(sample.Sample.imprint, None, 4, 3),
            "defects": golden.capture(
                dataset.Dataset(samples=samples).defects,
                profile,
                (("mem://img0", "mem://img1"),),
                2,
            ),
            "hazards": [
                survey.Survey.hazards((), [], {"str:a": 2}),
                survey.Survey.hazards(
                    ({"identity": "x", "labels": ["a", "b"]},),
                    ["mem://img0"],
                    {"str:a": 1, "unlabeled": 1},
                ),
            ],
            "dataset": golden.capture(
                lambda: dataset.Dataset(samples=samples).digest
            ),
            "split": golden.capture(
                lambda: dataset.Dataset(samples=samples).split(0.3, 0.3, seed=0)
            ),
            "curate": golden.capture(
                lambda: dataset.Dataset(samples=samples).curate().encode()
            ),
            "empty": golden.capture(dataset.Dataset, samples=()),
        }
        golden.check("sample", observed)

    def testpillow(self, golden, monkeypatch):
        extras.Extras.need("multimodal")
        extras.Extras.hide(monkeypatch, keep=("multimodal",))
        samples = (Pictures.sample(0), Pictures.sample(1, "b"))
        output = io.BytesIO()
        image.pillow.require().fromarray(Pictures.blocks()[2]).save(
            output, format="PNG"
        )
        observed = {
            "decoded": golden.capture(
                lambda: sample.Sample.parse(
                    output.getvalue(), source="mem://png"
                ).encode()
            ),
            "pillow": golden.capture(
                lambda: type(image.pillow.require("golden test")).__name__
            ),
            "examine": golden.capture(
                sample.Sample.examine, b"not an image", None, "mem://x"
            ),
            "parse": golden.capture(
                sample.Sample.parse, b"\x89PNG", source="mem://p"
            ),
            "palette": golden.capture(
                lambda: dataset.Dataset(samples=samples).palette(
                    len(samples), (8, 8)
                )
            ),
            "curate": golden.capture(
                lambda: dataset.Dataset(samples=samples).curate().encode()
            ),
        }
        golden.check("pillow", observed)
