"""Golden tests of the document modality."""

import dataclasses

import pandas

from scmle.contracts import data
from scmle.data.modalities import curation
from scmle.data.modalities.document import dataset
from scmle.data.modalities.document import elements
from scmle.data.modalities.document import likeness
from scmle.data.modalities.document import reader
from scmle.data.modalities.document import review
from scmle.data.modalities.document import sample
from scmle.data.modalities.document import text
from scmle.data.modalities.document.elements import Element
from scmle.data.modalities.document.elements import Layout

DIGEST = "a" * 64
CONTENTS = [
    "# Intro\nThe quick brown fox jumps over the lazy dog.\f## Next\nMore text about foxes and dogs.",
    "Contact jane@example.com or call 555-123-4567 for the quick brown fox report.",
    "The quick brown fox jumps over the lazy dog.",
    "The quick brown fox jumps over the lazy dog!",
    "नमस्ते दुनिया यह एक परीक्षण है",
    "Entirely different content regarding tables and figures in reports.",
]


class Corpus:
    """Document samples and layouts."""

    @staticmethod
    def layout(confidence=None, digest=None, end=2, kind="text", provider="p"):
        """A one-element layout."""
        element = Element(
            kind=kind,
            start=0,
            end=end,
            page_number=1,
            table_rows=1 if kind == "table" else None,
            table_columns=1 if kind == "table" else None,
        )
        return Layout(
            source="s",
            provider=provider,
            version="1",
            elements=(element,),
            confidence=confidence,
            source_digest=digest,
        )

    @staticmethod
    def samples():
        """Labelled samples, one with a layout and one repeated."""
        built = [
            sample.Sample(
                identifier=f"d{index}", content=content, label="ab"[index % 2]
            )
            for index, content in enumerate(CONTENTS)
        ]
        built.append(
            sample.Sample(identifier="d2", content=CONTENTS[2], label="b")
        )
        built.append(
            sample.Sample(
                identifier="d9",
                content="Scanned page",
                layout=Corpus.layout(0.4, kind="table"),
                uri="s3://b/d9.pdf",
            )
        )
        return tuple(built)


class TestText:
    """`text`, `elements`, `likeness`: language, spans, PII and resemblance."""

    def testtext(self, golden):
        kin = likeness.Resemblance()
        shingles = [kin.shingle(content) for content in CONTENTS]
        forest = likeness.Forest(4)
        forest.join(0, 1)
        forest.join(2, 3)
        forest.join(1, 3)
        observed = {
            "detect": {
                content: text.Text(content=content).language()
                for content in (
                    "",
                    "123 !!",
                    "hello",
                    "नमस्ते abc",
                    "abcéé",
                    "abéé",
                )
            },
            "segment": [
                text.Text(content=content).spans()
                for content in (
                    "# One\nbody\f\n## Two\nmore",
                    "# One\f## Two",
                    "a\f\f####### no\n   ###### six",
                    "    # indented",
                )
            ],
            "pii": [
                text.Text(content=content).pii() for content in CONTENTS[:2]
            ]
            + [
                text.Text(
                    content="ssn 123-45-6789, card 4111 1111 1111 1111, ip 10.0.0.1"
                ).pii()
            ],
            "shingle": [sorted(item)[:5] for item in shingles],
            "resemblance": [
                kin.jaccard(shingles[2], shingles[3]),
                kin.jaccard(shingles[2], shingles[5]),
                kin.jaccard(frozenset(), frozenset()),
            ],
            "merge": likeness.Forest.merge(
                pandas.Series(["a", "b", "c", "a"]),
                pandas.Series(["x", "y", "y", "z"]),
            ),
            "forest": [forest.find(3), forest.roots()],
            "cluster": kin.cluster(list(CONTENTS)),
            "candidates": golden.capture(
                lambda: kin.candidates(list(CONTENTS))
            ),
            "permutations": [item[:4] for item in kin.permutations()],
            "elements": [
                Corpus.layout(0.9, DIGEST, kind="table").encode(),
                Corpus.layout().tables,
                golden.capture(
                    Element, kind="text", start=3, end=1, page_number=1
                ),
                golden.capture(
                    Layout, source="", provider="p", version="1", elements=()
                ),
            ],
            "citation": golden.capture(
                lambda: [
                    c.encode()
                    for c in sample.Sample(
                        identifier="c", content=CONTENTS[0]
                    ).citations
                ]
            ),
            "formats": [item.value for item in elements.Format],
            "bucketize": [
                curation.Curation.bucket(value)
                for value in ("a", 1.0, True, None, 2)
            ],
        }
        golden.check("text", observed)


class TestDocuments:
    """`sample`, `reader`, `review` and `dataset`."""

    def testsample(self, golden, tmp_path):
        bad = {
            "identifier": " ",
            "content": " \n",
            "encoding": "latin-1",
            "digest": DIGEST.upper(),
            "layout": Corpus.layout(end=99),
        }
        (tmp_path / "doc.md").write_text(
            "# Heading\nBody text.", encoding="utf-8"
        )
        (tmp_path / "doc.txt").write_bytes("caf\xe9".encode("cp1252"))
        (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4 binary")
        (tmp_path / "big.txt").write_text("x" * 100)
        loader = reader.Reader()
        observed = {
            "sample": sample.Sample(identifier="d", content="# Title\nbody"),
            "profile": sample.Sample(
                identifier="d", content=CONTENTS[0]
            ).profile(characters=40, tokens=5),
            "bad": {
                name: golden.capture(
                    lambda n, v: sample.Sample(
                        **{"identifier": "d", "content": "x", n: v}
                    ),
                    name,
                    value,
                )
                for name, value in bad.items()
            },
            "slurp": [
                golden.capture(
                    reader.Reader(limit=1000).slurp, tmp_path / "doc.md"
                ),
                golden.capture(
                    reader.Reader(limit=10).slurp, tmp_path / "big.txt"
                ),
            ],
            "loadpath": golden.capture(loader.load, tmp_path / "doc.md"),
            "loadbytes": golden.capture(loader.load, b"plain bytes text"),
            "loadcp1252": golden.capture(loader.load, tmp_path / "doc.txt"),
            "loadpdf": golden.capture(loader.load, tmp_path / "doc.pdf"),
            "loadlimit": golden.capture(
                reader.Reader(limit=10).load, tmp_path / "big.txt"
            ),
            "sniff": golden.capture(loader.sniff, tmp_path / "doc.md"),
            "unicode": [
                golden.capture(loader.unicode, value, "d")
                for value in (b"ok", "caf\xe9".encode("cp1252"), b"\xff\xfe")
            ],
            "fingerprint": loader.fingerprint(b"abc", None),
        }
        golden.check("sample", observed)

    def testdataset(self, golden):
        samples = Corpus.samples()
        corpus = dataset.Dataset(samples=samples)
        observed = {
            "digest": corpus.digest,
            "group": corpus.group(),
            "profile": corpus.profile(characters=200, tokens=50),
            "curate": corpus.curate().encode(),
            "split": corpus.split(0.25, 0.25, seed=2),
            "splitindex": corpus.split(0.25, 0.25, seed=2).index(),
            "badsplit": golden.capture(corpus.split, 0.7, 0.5),
            "empty": golden.capture(dataset.Dataset, samples=()),
            "flaw": review.Review.flaw(
                "x", next(iter(data.Severity)), {"a": 1}, {"b": 2}, "fix", True
            ),
            "legibility": corpus.legibility(),
            "traceability": dataset.Dataset(
                samples=(
                    *samples,
                    sample.Sample(identifier="t", content="x", uri="s3://b/t"),
                    sample.Sample(identifier="u", content="y", digest=DIGEST),
                )
            ).traceability(),
            "layering": dataclasses.asdict(corpus.layering()),
            "sensitivity": corpus.sensitivity(),
            "assess": corpus.assess(
                {"str:a": 3, "unlabeled": 1}, {"email": 1}, ["d1"]
            ),
            "inspect": corpus.inspect(
                corpus.profile(), (("d2", "d2"),), 100, 10
            ),
        }
        golden.check("dataset", observed)
