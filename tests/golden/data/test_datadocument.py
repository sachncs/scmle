"""Golden tests of the document modality."""

import pandas

from scmle.contracts import data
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
        element = Element(kind, 0, end, 1, table_rows=1 if kind == "table" else None,
                          table_columns=1 if kind == "table" else None)
        return Layout("s", provider, "1", (element,), confidence, digest)

    @staticmethod
    def samples():
        """Labelled samples, one with a layout and one repeated."""
        built = [sample.Sample(f"d{index}", content, label="ab"[index % 2]) for index, content in enumerate(CONTENTS)]
        built.append(sample.Sample("d2", CONTENTS[2], label="b"))
        built.append(sample.Sample("d9", "Scanned page", layout=Corpus.layout(0.4, kind="table"), uri="s3://b/d9.pdf"))
        return tuple(built)


class TestText:
    """`text`, `elements`, `likeness`: language, spans, PII and resemblance."""

    def testtext(self, golden):
        shingles = [likeness.shingle(content) for content in CONTENTS]
        kin = likeness.Resemblance()
        forest = likeness.Forest(4)
        forest.join(0, 1)
        forest.join(2, 3)
        forest.join(1, 3)
        observed = {
            "detect": {content: text.detect(content) for content in ("", "123 !!", "hello", "नमस्ते abc", "abcéé", "abéé")},
            "segment": [text.segment(content) for content in ("# One\nbody\f\n## Two\nmore", "# One\f## Two",
                                                              "a\f\f####### no\n   ###### six", "    # indented")],
            "pii": [elements.pii(content) for content in CONTENTS[:2]]
            + [elements.pii("ssn 123-45-6789, card 4111 1111 1111 1111, ip 10.0.0.1")],
            "shingle": [sorted(item)[:5] for item in shingles],
            "resemblance": [likeness.resemblance(shingles[2], shingles[3]), likeness.resemblance(shingles[2], shingles[5]),
                            likeness.resemblance(frozenset(), frozenset())],
            "merge": likeness.merge(pandas.Series(["a", "b", "c", "a"]), pandas.Series(["x", "y", "y", "z"])),
            "forest": [forest.find(3), forest.roots()],
            "cluster": kin.cluster(list(CONTENTS)),
            "candidates": golden.capture(lambda: kin.candidates(list(CONTENTS))),
            "permutations": [item[:4] for item in kin.permutations()],
            "elements": [Corpus.layout(0.9, DIGEST, kind="table").to_dict(), Corpus.layout().tables,
                         golden.capture(Element, "text", 3, 1, 1), golden.capture(Layout, "", "p", "1", ())],
            "citation": golden.capture(lambda: [c.to_dict() for c in sample.Sample("c", CONTENTS[0]).citations]),
            "formats": [item.value for item in elements.Format],
            "bucketize": [sample.bucketize(value) for value in ("a", 1.0, True, None, 2)],
        }
        golden.check("text", observed)


class TestDocuments:
    """`sample`, `reader`, `review` and `dataset`."""

    def testsample(self, golden, tmp_path):
        bad = {"identifier": " ", "content": " \n", "encoding": "latin-1", "digest": DIGEST.upper(),
               "layout": Corpus.layout(end=99)}
        (tmp_path / "doc.md").write_text("# Heading\nBody text.", encoding="utf-8")
        (tmp_path / "doc.txt").write_bytes("caf\xe9".encode("cp1252"))
        (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4 binary")
        (tmp_path / "big.txt").write_text("x" * 100)
        loader = reader.Reader()
        observed = {
            "sample": sample.Sample("d", "# Title\nbody"),
            "profile": sample.Sample("d", CONTENTS[0]).profile(max_characters=40, max_tokens=5),
            "bad": {name: golden.capture(lambda n, v: sample.Sample(**{"identifier": "d", "content": "x", n: v}), name, value)
                    for name, value in bad.items()},
            "slurp": [golden.capture(reader.slurp, tmp_path / "doc.md", 1000), golden.capture(reader.slurp, tmp_path / "big.txt", 10)],
            "loadpath": golden.capture(loader.load, tmp_path / "doc.md"),
            "loadbytes": golden.capture(loader.load, b"plain bytes text"),
            "loadcp1252": golden.capture(loader.load, tmp_path / "doc.txt"),
            "loadpdf": golden.capture(loader.load, tmp_path / "doc.pdf"),
            "loadlimit": golden.capture(reader.Reader(limit=10).load, tmp_path / "big.txt"),
            "sniff": golden.capture(loader.sniff, tmp_path / "doc.md"),
            "unicode": [golden.capture(loader.unicode, value, "d") for value in (b"ok", "caf\xe9".encode("cp1252"), b"\xff\xfe")],
            "fingerprint": loader.fingerprint(b"abc", None),
        }
        golden.check("sample", observed)

    def testdataset(self, golden):
        samples = Corpus.samples()
        corpus = dataset.Dataset(samples)
        layouts = [item.layout for item in samples if item.layout]
        observed = {
            "digest": corpus.digest,
            "group": corpus.group(),
            "profile": corpus.profile(max_characters=200, max_tokens=50),
            "curate": corpus.curate().to_dict(),
            "split": corpus.split(0.25, 0.25, seed=2),
            "splitindex": corpus.split(0.25, 0.25, seed=2).index(),
            "badsplit": golden.capture(corpus.split, 0.7, 0.5),
            "empty": golden.capture(dataset.Dataset, ()),
            "flaw": review.flaw("x", list(data.Severity)[0], {"a": 1}, {"b": 2}, "fix", True),
            "legibility": review.legibility(samples, layouts),
            "traceability": review.traceability(samples + (sample.Sample("t", "x", uri="s3://b/t"),
                                                           sample.Sample("u", "y", digest=DIGEST))),
            "layering": review.layering(layouts),
            "sensitivity": corpus.sensitivity(),
            "assess": corpus.assess({"str:a": 3, "unlabeled": 1}, {"email": 1}, ["d1"]),
            "inspect": corpus.inspect(corpus.profile(), (("d2", "d2"),), layouts, 100, 10),
        }
        golden.check("dataset", observed)
