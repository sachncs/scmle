"""Golden behaviour of the data-defect detectors and their certificates."""

import ast

import numpy
import pandas

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import duplicates
from scmle.assurance.detectors import hashing
from scmle.assurance.detectors import imputation
from scmle.assurance.detectors import intervals
from scmle.assurance.detectors import labels
from scmle.assurance.detectors import minhash
from scmle.assurance.detectors import missingness
from scmle.assurance.detectors import outliers
from scmle.assurance.detectors import pipeline
from scmle.assurance.detectors import registry
from scmle.assurance.detectors import sentinels
from scmle.assurance.detectors import trace
from scmle.contracts import qualification

CODE = "a" * 64
CORPUS = "b" * 64
CREATED = "2026-01-01T00:00:00+00:00"


class Sample:
    """Code whose source the hashing tests read."""

    LIMIT = 3

    @staticmethod
    def helper(value):
        return value + Sample.LIMIT

    @staticmethod
    def entry(value):
        return Sample.helper(value) * 2


class World:
    """Small tables with planted defects."""

    @staticmethod
    def table(rows=120, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.choice(["x", "y", "z"], rows),
            }
        )
        frame.loc[rng.choice(rows, 12, replace=False), "a"] = -999.0
        frame.loc[frame["b"] > 1.0, "b"] = numpy.nan
        frame.loc[::17, "c"] = "n/a"
        frame.loc[5] = frame.loc[4]
        frame.loc[7, "a"] = 1e6
        frame["y"] = (frame["b"].fillna(0) + rng.normal(size=rows) > 0).astype(
            int
        )
        return frame

    @staticmethod
    def certification(passed=True, defects=("d1", "d2")):
        results = [
            qualification.Certificate(
                "det", d, 200, 200 if passed else 100, 1000, 0, (0, "t", 0)
            )
            for d in defects
        ]
        return certificates.certify(
            "det",
            CODE,
            CORPUS,
            [0, 1],
            results,
            certificates.Standard(0.9, 0.05, 0.95),
            created=CREATED,
        )


class TestCertificates:
    def test_store(self, golden, tmp_path):
        good = World.certification()
        bad = World.certification(passed=False, defects=("d3",))
        store = certificates.Store([good])
        store.add(bad)
        path = tmp_path / "store.json"
        store.save(path)
        layout = good.encode()
        golden.check(
            "detectors_certificates",
            {
                "certification": layout,
                "key": good.key,
                "certified": [good.certified, bad.certified],
                "roundtrip": certificates.Certification.decode(layout) == good,
                "stamp": certificates.stamp(dict(layout)),
                "unstamp": certificates.unstamp(dict(layout)),
                "nest": certificates.nest(dict(layout)),
                "flatten": certificates.flatten(
                    certificates.nest(dict(layout))
                ),
                "outcome_measure": [
                    certificates.Outcome.measure(
                        o.certificate, certificates.Standard(0.95, 0.01, 0.9)
                    )
                    for o in good.outcomes
                ],
                "demote": {
                    f"{d.value}_{a.value}": certificates.demote(d, a)
                    for d in qualification.Decision
                    for a in certificates.Authority
                },
                "store": store.encode(),
                "certificates": store.certificates,
                "current": [
                    store.current("det", CODE),
                    store.current("det", "c" * 64),
                ],
                "state": [
                    store.state("det", CODE),
                    store.state("det", "c" * 64),
                    store.state("other", CODE),
                ],
                "status": [
                    store.status("det", CODE, d) for d in ("d1", "d3", "d9")
                ],
                "authorise": [
                    golden.outcome(store.authorise, "det", CODE, d)
                    for d in ("d1", "d3")
                ],
                "load": certificates.Store.load(path).encode(),
                "from_dict": certificates.Store.decode(store.encode()).encode(),
                "audit": certificates.audit(
                    store,
                    {
                        "det": (CODE, "d1"),
                        "other": (CODE, "d1"),
                    },
                ),
                "only_good": [
                    certificates.Store([good]).status("det", CODE, "d1"),
                    certificates.Store([good]).authorise("det", CODE, "d2"),
                    certificates.audit(
                        certificates.Store([good]), {"det": (CODE, "d1")}
                    ),
                    certificates.audit(
                        certificates.Store([good]), {"det": ("c" * 64, "d1")}
                    ),
                ],
                "bad_standard": golden.outcome(
                    certificates.Standard, 1.5, 0.05
                ),
                "constants": [
                    certificates.SCHEMA_VERSION,
                    certificates.METHODS,
                    certificates.INTERVAL_TOLERANCE,
                ],
            },
        )


class TestHashing:
    def test_digests(self, golden):
        tree = ast.parse(
            '"""Doc."""\n\ndef f():\n    """Doc."""\n    return 1\n'
        )
        refs = trace.references(
            ast.parse(
                "def f(x):\n    return numpy.mean(x) + LIMIT + g.h.i(x)\n"
            )
        )
        scope = {"Sample": Sample, "numpy": numpy}
        golden.check(
            "detectors_hashing",
            {
                "documentation": hashing.documentation(tree),
                "digest": [
                    hashing.digest("x = 1\n"),
                    hashing.digest("x = 1  # comment\n"),
                    hashing.digest('def f():\n    """Doc."""\n    return 1\n'),
                ],
                "fingerprint": hashing.fingerprint(Sample.helper, Sample.entry),
                "fingerprint_empty": golden.outcome(hashing.fingerprint),
                "checksum": [
                    hashing.checksum(["a" * 64, "b" * 64]),
                    golden.outcome(hashing.checksum, ["a"]),
                ],
                "require": [
                    hashing.require("a" * 64, "x"),
                    golden.outcome(hashing.require, "xyz", "x"),
                ],
                "steady": [
                    trace.steady(v)
                    for v in (
                        1,
                        "s",
                        None,
                        (1, 2),
                        [1],
                        {"a": 1},
                        Sample,
                        len,
                        certificates.Standard(0.9, 0.05),
                    )
                ],
                "owned": [
                    trace.owned(v)
                    for v in (
                        certificates.audit,
                        numpy.mean,
                        len,
                        certificates,
                    )
                ],
                "references": refs,
                "resolve": [
                    trace.resolve(scope, ("Sample", "LIMIT")),
                    trace.resolve(scope, ("missing",)),
                ],
                "trace_digest": [
                    golden.outcome(trace.digest, Sample.entry),
                    len(trace.digest(certificates.demote)),
                ],
                "intervals": {
                    method: intervals.interval(3, 40, 0.95, method)
                    for method in certificates.METHODS
                },
                "bound": [
                    intervals.bound(0, 30),
                    intervals.bound(30, 30),
                    intervals.bound(7, 50, 0.9),
                ],
                "registry": {
                    key: {
                        "types": spec.types,
                        "digest_length": len(spec.digest()),
                    }
                    for key, spec in registry.SPECS.items()
                },
            },
        )


class TestDuplicates:
    def test_detect(self, golden):
        frame = World.table()
        frame.loc[9, ["a", "b", "c"]] = [
            frame.loc[8, "a"] + 1e-6,
            frame.loc[8, "b"],
            frame.loc[8, "c"],
        ]
        columns = ["a", "b", "c"]
        golden.check(
            "detectors_duplicates",
            {
                "verbatim": duplicates.verbatim(frame, columns),
                "approximate": duplicates.approximate(frame, columns),
                "resemble": duplicates.resemble(frame, columns),
                "standardize": duplicates.standardize(
                    frame.iloc[:6], ["a", "b"]
                ),
                "flag": duplicates.flag(frame[columns]),
                "clopper_pearson": [
                    duplicates.clopper_pearson(0, 10),
                    duplicates.clopper_pearson(3, 10, 0.9),
                ],
                "assess": duplicates.assess(frame, target="y"),
                "assess_columns": duplicates.assess(
                    frame, columns=["c"]
                ).encode(),
            },
        )


class TestLabels:
    def test_noise(self, golden):
        rng = numpy.random.default_rng(1)
        rows = 160
        features = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        truth = (features["a"] > 0).astype(int)
        flipped = truth.copy()
        flipped.iloc[rng.choice(rows, 12, replace=False)] ^= 1
        classes, codes = labels.encode(flipped)
        probabilities = labels.heldout(features, codes, 0)
        audit = pandas.Series(
            numpy.where(
                numpy.arange(rows) < 40,
                (flipped != truth).astype(float),
                numpy.nan,
            )
        )
        golden.check(
            "detectors_labels",
            {
                "encode": [classes, codes],
                "encode_text": labels.encode(["b", "a", "b"]),
                "model": labels.model(0),
                "heldout": probabilities,
                "cutoffs": labels.cutoffs(probabilities, codes),
                "assign": labels.assign(
                    probabilities, labels.cutoffs(probabilities, codes)
                ),
                "mislabeled": labels.mislabeled(probabilities, codes),
                "integrate": labels.integrate(features, codes, 0),
                "margins": labels.margins(features, codes, 0),
                "ppi": labels.ppi(
                    numpy.full(100, 0.1),
                    numpy.full(20, 0.12),
                    (numpy.arange(20) < 3).astype(float),
                ),
                "noisiness": [
                    labels.noisiness(numpy.arange(rows) % 9 == 0),
                    labels.noisiness(numpy.arange(rows) % 9 == 0, audit),
                ],
                "hoeffding": [
                    labels.hoeffding(100),
                    labels.hoeffding(1000, 0.9),
                ],
                "sample": labels.sample(features, flipped, 0, audit),
                "detect": labels.detect(features, flipped, 0),
                "detect_audited": labels.detect(
                    features, flipped, 0, audit
                ).encode(),
            },
        )


class TestMinhash:
    def test_pairs(self, golden):
        texts = [
            "the quick brown fox",
            "the quick brown fax",
            "lorem ipsum dolor",
            "lorem ipsum dolor",
            "unrelated text",
        ]
        frame = pandas.DataFrame({"t": texts, "n": [1, 1, 2, 2, 3]})
        sets = minhash.tokens(frame)
        bands = minhash.Bands(0.5)
        table = minhash.signatures(sets, 64, seed=1)
        golden.check(
            "detectors_minhash",
            {
                "similarity": [
                    minhash.similarity(),
                    minhash.similarity(0.1, 3),
                ],
                "shingles": minhash.shingles("abcdefg", 3),
                "tokens": sets,
                "jaccard": minhash.jaccard(sets[0], sets[1]),
                "bands": [
                    bands.shape,
                    bands.rows,
                    bands.count,
                    bands.layout(),
                    bands.chance(0.5),
                    bands.chance(0.9),
                ],
                "hashes": minhash.hashes(["a", "b"], {}),
                "signatures": table,
                "candidates": minhash.candidates(table, bands),
                "links": minhash.links(sets, bands, seed=1),
                "group": minhash.group(sets),
                "pairs": minhash.pairs(sets, 0.5),
                "pairs_default": minhash.pairs(sets),
                "flags": minhash.flags(sets, 0.5),
            },
        )


class TestMissingness:
    def test_mechanisms(self, golden):
        rng = numpy.random.default_rng(2)
        rows = 150
        frame = pandas.DataFrame(
            {
                "a": rng.normal(size=rows),
                "b": rng.normal(size=rows),
                "c": rng.normal(size=rows),
            }
        )
        frame.loc[frame["a"] > 0.8, "b"] = numpy.nan
        frame.loc[rng.choice(rows, 15, replace=False), "c"] = numpy.nan
        values = frame[["a", "b", "c"]].to_numpy()
        fit = missingness.em(values)
        seen = ~numpy.isnan(values)
        golden.check(
            "detectors_missingness",
            {
                "numerics": missingness.numerics(frame.assign(t="x")),
                "em": fit,
                "group": missingness.group(seen[:10]),
                "expect": missingness.expect(
                    values[:5], seen[0], fit.mean, fit.covariance, 3
                ),
                "measure": missingness.measure(values, fit),
                "normalize": missingness.normalize(values[:8]),
                "little": missingness.little_mcar_test(frame),
                "little_raw": missingness.little_mcar_test(
                    frame, ["a", "c"], transform="none"
                ),
                "ranksum": missingness.ranksum(
                    numpy.arange(10.0), numpy.arange(10) % 2 == 0
                ),
                "crossfit": golden.outcome(
                    missingness.crossfit,
                    values[:, :1],
                    seen[:, 1].astype(float),
                    [
                        numpy.flatnonzero(numpy.arange(rows) % 3 == k)
                        for k in range(3)
                    ],
                ),
                "predict": missingness.predict(frame, "b", permutations=19),
                "investigate": missingness.investigate(frame, permutations=19),
                "tipover": missingness.tipover(
                    frame["c"].dropna().to_numpy(),
                    15,
                    lambda v: float(numpy.mean(v)) > 0.0,
                    -3.0,
                    3.0,
                    61,
                ),
                "provision": [
                    imputation.Imputer(s).build() for s in ("mean", "median")
                ],
                "imputers": golden.outcome(
                    imputation.Imputer("mean").folds, values, 0, 3
                ),
                "fit": golden.outcome(
                    imputation.Imputer("median").fit,
                    values,
                    numpy.arange(100),
                ),
                "benchmark": imputation.Benchmark(folds=3).measure(values),
            },
        )


class TestOutliers:
    def test_triage(self, golden):
        frame = World.table()
        provenance = {
            "a": outliers.Pedigree(
                instrument=(-10.0, 10.0), population=(-5.0, 5.0)
            ),
            "b": outliers.Pedigree(possible=True),
        }
        contracts = {"a": lambda f: f["a"] > -500}
        result = outliers.triage(frame[["a", "b"]], provenance, contracts)
        golden.check(
            "detectors_outliers",
            {
                "standardize": outliers.standardize(frame["a"].iloc[:10]),
                "outside": outliers.outside(frame["a"].iloc[:10], (-1.0, 1.0)),
                "triage": result,
                "triage_plain": outliers.triage(frame[["a", "b"]]),
                "counts": result.counts()
                if callable(result.counts)
                else result.counts,
                "misrecorded": outliers.misrecorded(
                    frame[["a", "b"]], provenance, contracts
                ),
                "summary": outliers.summary(result),
            },
        )


class TestSentinels:
    def test_hunt(self, golden):
        frame = World.table()
        report = sentinels.hunt(frame, numeric_codes=(-999.0,))
        golden.check(
            "detectors_sentinels",
            {
                "pitch": sentinels.pitch(numpy.array([1.0, 2.0, 4.0, 8.0])),
                "expect": sentinels.expect(numpy.arange(50.0), 25.0, 1.0),
                "spot": sentinels.spot("a", frame["a"]),
                "scour": sentinels.scour("c", frame["c"], ("n/a",)),
                "hunt": report,
                "to_dict": report.encode(),
                "coded": sentinels.coded(frame, report),
                "nullify": sentinels.nullify(frame, report),
                "placeholders": sentinels.placeholders(frame),
            },
        )


class TestPipeline:
    def test_run(self, golden):
        frame = World.table()
        store = certificates.Store()
        findings = pipeline.run(frame, target="y", store=store, seed=0)
        golden.check(
            "detectors_pipeline",
            {
                "adjudication": [
                    pipeline.adjudication(None, "f5-sentinel"),
                    pipeline.adjudication(store, "f5-sentinel"),
                ],
                "order": findings.order,
                "status": findings.status,
                "skipped": findings.skipped,
                "log": findings.log,
                "results": findings.results,
                "untargeted": pipeline.run(
                    frame[["a", "b", "c"]], store=store
                ).status,
            },
        )
