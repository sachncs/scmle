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
                detector="det",
                defect=d,
                planted=200,
                detected=200 if passed else 100,
                clean=1000,
                alarms=0,
                seeds=(0, "t", 0),
            )
            for d in defects
        ]
        return certificates.Certification.certify(
            "det",
            CODE,
            CORPUS,
            [0, 1],
            results,
            certificates.Standard(recall=0.9, alarms=0.05, confidence=0.95),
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
                "outcome_measure": [
                    certificates.Outcome.measure(
                        o.certificate,
                        certificates.Standard(
                            recall=0.95, alarms=0.01, confidence=0.9
                        ),
                    )
                    for o in good.outcomes
                ],
                "demote": {
                    f"{d.value}_{a.value}": a.demote(d)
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
                "audit": store.audit(
                    {
                        "det": (CODE, "d1"),
                        "other": (CODE, "d1"),
                    }
                ),
                "only_good": [
                    certificates.Store([good]).status("det", CODE, "d1"),
                    certificates.Store([good]).authorise("det", CODE, "d2"),
                    certificates.Store([good]).audit({"det": (CODE, "d1")}),
                    certificates.Store([good]).audit({"det": ("c" * 64, "d1")}),
                ],
                "bad_standard": golden.outcome(
                    certificates.Standard, recall=1.5, alarms=0.05
                ),
                "constants": [
                    certificates.SCHEMA_VERSION,
                    intervals.METHODS,
                    certificates.INTERVAL_TOLERANCE,
                ],
            },
        )


class TestHashing:
    def test_digests(self, golden):
        refs = trace.Trace.references(
            ast.parse(
                "def f(x):\n    return numpy.mean(x) + LIMIT + g.h.i(x)\n"
            )
        )
        scope = {"Sample": Sample, "numpy": numpy}
        golden.check(
            "detectors_hashing",
            {
                "documentation": hashing.Source(
                    text='"""Doc."""\n\ndef f():\n    """Doc."""\n    return 1\n'
                ).documentation(),
                "digest": [
                    hashing.Source(text="x = 1\n").digest(),
                    hashing.Source(text="x = 1  # comment\n").digest(),
                    hashing.Source(
                        text='def f():\n    """Doc."""\n    return 1\n'
                    ).digest(),
                ],
                "fingerprint": hashing.Code(
                    objects=(Sample.helper, Sample.entry)
                ).digest(),
                "fingerprint_empty": golden.outcome(
                    hashing.Code(objects=()).digest
                ),
                "checksum": [
                    hashing.Corpus(parts=("a" * 64, "b" * 64)).digest(),
                    golden.outcome(hashing.Corpus(parts=("a",)).digest),
                ],
                "require": [
                    hashing.Sha(name="x").require("a" * 64),
                    golden.outcome(hashing.Sha(name="x").require, "xyz"),
                ],
                "steady": [
                    trace.Trace().steady(v)
                    for v in (
                        1,
                        "s",
                        None,
                        (1, 2),
                        [1],
                        {"a": 1},
                        Sample,
                        len,
                        certificates.Standard(recall=0.9, alarms=0.05),
                    )
                ],
                "owned": [
                    trace.Trace().owned(v)
                    for v in (
                        certificates.Store.audit,
                        numpy.mean,
                        len,
                        certificates,
                    )
                ],
                "references": refs,
                "resolve": [
                    trace.Trace().resolve(scope, ("Sample", "LIMIT")),
                    trace.Trace().resolve(scope, ("missing",)),
                ],
                "trace_digest": [
                    golden.outcome(trace.Trace().digest, Sample.entry),
                    len(trace.Trace().digest(certificates.Authority.demote)),
                ],
                "intervals": {
                    method: intervals.Proportion(
                        successes=3, trials=40
                    ).interval(0.95, method)
                    for method in intervals.METHODS
                },
                "bound": [
                    intervals.Proportion(successes=0, trials=30).wilson(),
                    intervals.Proportion(successes=30, trials=30).wilson(),
                    intervals.Proportion(successes=7, trials=50).wilson(0.9),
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
                "verbatim": duplicates.Detector().verbatim(frame, columns),
                "approximate": duplicates.Detector().approximate(
                    frame, columns
                ),
                "resemble": duplicates.Detector().resemble(frame, columns),
                "standardize": duplicates.Detector.standardize(
                    frame.iloc[:6], ["a", "b"]
                ),
                "flag": duplicates.Detector().flag(frame[columns]),
                "clopper_pearson": [
                    duplicates.Detector.bracket(0, 10),
                    duplicates.Detector.bracket(3, 10, 0.9),
                ],
                "assess": duplicates.Detector().assess(frame, target="y"),
                "assess_columns": duplicates.Detector()
                .assess(frame, columns=["c"])
                .encode(),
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
        classes, codes = labels.Detector.factorize(flipped)
        probabilities = labels.Detector(seed=0).heldout(features, codes)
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
                "encode_text": labels.Detector.factorize(["b", "a", "b"]),
                "model": labels.Detector(seed=0).model(),
                "heldout": probabilities,
                "cutoffs": labels.Confident(
                    probabilities=probabilities
                ).cutoffs(codes),
                "assign": labels.Confident(probabilities=probabilities).assign(
                    labels.Confident(probabilities=probabilities).cutoffs(codes)
                ),
                "mislabeled": labels.Confident(
                    probabilities=probabilities
                ).mislabeled(codes),
                "integrate": labels.Detector(seed=0).integrate(features, codes),
                "margins": labels.Detector(seed=0).margins(features, codes),
                "ppi": labels.Rate.ppi(
                    numpy.full(100, 0.1),
                    numpy.full(20, 0.12),
                    (numpy.arange(20) < 3).astype(float),
                ),
                "noisiness": [
                    labels.Rate.measure(numpy.arange(rows) % 9 == 0),
                    labels.Rate.measure(numpy.arange(rows) % 9 == 0, audit),
                ],
                "hoeffding": [
                    labels.Detector.hoeffding(100),
                    labels.Detector.hoeffding(1000, 0.9),
                ],
                "sample": labels.Detector(seed=0).sample(
                    features, flipped, audit
                ),
                "detect": labels.Detector(seed=0).detect(features, flipped),
                "detect_audited": labels.Detector(seed=0)
                .detect(features, flipped, audit)
                .encode(),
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
        sets = minhash.Shingling.tokens(frame)
        bands = minhash.Bands(threshold=0.5)
        table = minhash.Hasher(seed=1).signatures(sets, 64)
        golden.check(
            "detectors_minhash",
            {
                "similarity": [
                    minhash.Shingling().similarity(),
                    minhash.Shingling(width=3).similarity(0.1),
                ],
                "shingles": minhash.Shingling(width=3).shingles("abcdefg"),
                "tokens": sets,
                "jaccard": minhash.Bands.jaccard(sets[0], sets[1]),
                "bands": [
                    bands.shape,
                    bands.rows,
                    bands.count,
                    bands.layout(),
                    bands.chance(0.5),
                    bands.chance(0.9),
                ],
                "hashes": minhash.Hasher.hashes(["a", "b"], {}),
                "signatures": table,
                "candidates": bands.candidates(table),
                "links": minhash.Bands(threshold=0.5, seed=1).links(sets),
                "group": minhash.Bands.group(sets),
                "pairs": minhash.Bands(threshold=0.5).pairs(sets),
                "pairs_default": minhash.Bands().pairs(sets),
                "flags": minhash.Bands(threshold=0.5).flags(sets),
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
        fit = missingness.Moments.estimate(values)
        seen = ~numpy.isnan(values)
        golden.check(
            "detectors_missingness",
            {
                "numerics": missingness.Missingness.numerics(
                    frame.assign(t="x")
                ),
                "em": fit,
                "group": missingness.Moments.group(seen[:10]),
                "expect": fit.expect(values[:5], seen[0]),
                "measure": fit.measure(values),
                "normalize": missingness.Mcar.normalize(values[:8]),
                "little": missingness.Mcar.test(frame),
                "little_raw": missingness.Mcar.test(
                    frame, ["a", "c"], transform="none"
                ),
                "ranksum": missingness.Predictability.ranksum(
                    numpy.arange(10.0), numpy.arange(10) % 2 == 0
                ),
                "crossfit": golden.outcome(
                    missingness.Predictability.crossfit,
                    values[:, :1],
                    seen[:, 1].astype(float),
                    [
                        numpy.flatnonzero(numpy.arange(rows) % 3 == k)
                        for k in range(3)
                    ],
                ),
                "predict": missingness.Predictability.predict(
                    frame, "b", permutations=19
                ),
                "investigate": missingness.Missingness.investigate(
                    frame, permutations=19
                ),
                "tipover": missingness.Sensitivity.tipover(
                    frame["c"].dropna().to_numpy(),
                    15,
                    lambda v: float(numpy.mean(v)) > 0.0,
                    -3.0,
                    3.0,
                    61,
                ),
                "provision": [
                    imputation.Imputer.named(s).build()
                    for s in ("mean", "median")
                ],
                "imputers": golden.outcome(
                    imputation.Imputer.named("mean").folds, values, 0, 3
                ),
                "fit": golden.outcome(
                    imputation.Imputer.named("median").fit,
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
        result = outliers.Provenance(
            fields=provenance, contracts=contracts
        ).triage(frame[["a", "b"]])
        golden.check(
            "detectors_outliers",
            {
                "standardize": outliers.Provenance.standardize(
                    frame["a"].iloc[:10]
                ),
                "outside": outliers.Provenance.outside(
                    frame["a"].iloc[:10], (-1.0, 1.0)
                ),
                "triage": result,
                "triage_plain": outliers.Provenance().triage(frame[["a", "b"]]),
                "counts": result.counts()
                if callable(result.counts)
                else result.counts,
                "misrecorded": outliers.Provenance(
                    fields=provenance, contracts=contracts
                ).misrecorded(frame[["a", "b"]]),
                "summary": result.summary(),
            },
        )


class TestSentinels:
    def test_hunt(self, golden):
        frame = World.table()
        report = sentinels.Sentinels.hunt(frame, numbers=(-999.0,))
        golden.check(
            "detectors_sentinels",
            {
                "pitch": sentinels.Suspect.pitch(
                    numpy.array([1.0, 2.0, 4.0, 8.0])
                ),
                "expect": sentinels.Suspect.expect(
                    numpy.arange(50.0), 25.0, 1.0
                ),
                "spot": sentinels.Suspect.spot("a", frame["a"]),
                "scour": sentinels.Dictionary.scour("c", frame["c"], ("n/a",)),
                "hunt": report,
                "to_dict": report.encode(),
                "coded": report.coded(frame),
                "nullify": report.nullify(frame),
                "placeholders": sentinels.Sentinels.placeholders(frame),
            },
        )


class TestPipeline:
    def test_run(self, golden):
        frame = World.table()
        store = certificates.Store()
        findings = pipeline.Findings.run(frame, target="y", store=store, seed=0)
        golden.check(
            "detectors_pipeline",
            {
                "adjudication": [
                    registry.SPECS["f5-sentinel"].authority(None),
                    registry.SPECS["f5-sentinel"].authority(store),
                ],
                "order": findings.order,
                "status": findings.status,
                "skipped": findings.skipped,
                "log": findings.log,
                "results": findings.results,
                "untargeted": pipeline.Findings.run(
                    frame[["a", "b", "c"]], store=store
                ).status,
            },
        )
