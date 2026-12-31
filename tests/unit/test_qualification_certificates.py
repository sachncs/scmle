"""Detector certificates: Wilson bounds, code hashes and gating rules."""

import json
import textwrap

import pytest
from scipy import stats

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.detectors import intervals
from scmle.contracts import qualification

HASH_A = "a" * 64
HASH_B = "b" * 64
CORPUS = "c" * 64
POLICY = certificates.Standard(recall=0.8, alarms=0.05, confidence=0.95)


class TestCheckAll:
    """`--check all` runs every certificate family and fails on any."""

    @staticmethod
    def patch(monkeypatch, failing=None):
        import benchmarks.qualification.__main__

        calls = []

        def fake(name):
            def check():
                calls.append(name)
                return {"ok": name != failing}

            return check

        monkeypatch.setattr(
            benchmarks.qualification.__main__,
            "check_certificates",
            lambda: (
                calls.append("certificates") or int(failing == "certificates")
            ),
        )
        for name, module in (
            ("f10", benchmarks.qualification.__main__.f10_certify),
            ("f11", benchmarks.qualification.__main__.f11_certify),
            ("loop", benchmarks.qualification.__main__.loop_certify),
            ("framing", benchmarks.qualification.__main__.framing_certify),
            ("ingest", benchmarks.qualification.__main__.ingest_certify),
        ):
            if name == "f10":
                monkeypatch.setattr(
                    module,
                    "problems",
                    lambda: (
                        calls.append("f10")
                        or (["x"] if failing == "f10" else [])
                    ),
                )
                monkeypatch.setattr(module, "descriptive_only", list)
            else:
                monkeypatch.setattr(module, "check", fake(name))
        return benchmarks.qualification.__main__, calls

    def test_every_family_is_run_and_all_passing_exits_zero(
        self, monkeypatch, capsys
    ):
        entry, calls = self.patch(monkeypatch)
        assert entry.main(["--check", "all"]) == 0
        assert sorted(calls) == [
            "certificates",
            "f10",
            "f11",
            "framing",
            "ingest",
            "loop",
        ]
        assert '"ok": true' in capsys.readouterr().out

    @pytest.mark.parametrize(
        "failing",
        ["certificates", "f10", "f11", "loop", "framing", "ingest"],
    )
    def test_one_failing_family_fails_the_run_and_the_rest_still_run(
        self, monkeypatch, capsys, failing
    ):
        entry, calls = self.patch(monkeypatch, failing)
        assert entry.main(["--check", "all"]) == 1
        assert len(calls) == 6
        assert failing in capsys.readouterr().out


class TestQualificationCertificates:
    """The qualification certificates tests."""

    @staticmethod
    def measured(
        defect="label_flip", planted=200, detected=190, fa=2, clean=1000
    ):
        return qualification.Certificate(
            detector="d1",
            defect=defect,
            planted=planted,
            detected=detected,
            clean=clean,
            alarms=fa,
            seeds=(0, "inject.label_flip", 0),
        )

    @staticmethod
    def certified(code_hash=HASH_A, results=None):
        return certificates.Certification.certify(
            "d1",
            code_hash,
            CORPUS,
            (0, 1, 2),
            [TestQualificationCertificates.measured()]
            if results is None
            else results,
            POLICY,
        )

    @pytest.mark.parametrize("confidence", [0.8, 0.9, 0.95, 0.99])
    @pytest.mark.parametrize(
        ("successes", "n"),
        [
            (0, 10),
            (1, 10),
            (5, 10),
            (9, 10),
            (10, 10),
            (37, 120),
            (1, 1),
            (0, 1),
        ],
    )
    def test_wilson_interval_matches_scipy(self, successes, n, confidence):
        low, high = intervals.Proportion(successes=successes, trials=n).wilson(
            confidence
        )
        reference = stats.binomtest(successes, n).proportion_ci(
            confidence_level=confidence, method="wilson"
        )
        assert low == pytest.approx(reference.low, abs=1e-12)
        assert high == pytest.approx(reference.high, abs=1e-12)
        assert 0.0 <= low <= successes / n <= high <= 1.0

    def test_wilson_interval_agrees_with_the_certificate_lower_bound(self):
        cert = self.measured(planted=57, detected=49)
        low = intervals.Proportion(successes=49, trials=57).wilson(0.95)[0]
        assert low == pytest.approx(cert.bound(0.95), abs=1e-12)

    @pytest.mark.parametrize(
        ("successes", "n", "confidence"),
        [(1, 0, 0.95), (-1, 5, 0.95), (6, 5, 0.95), (1, 5, 0.0), (1, 5, 1.0)],
    )
    def test_wilson_interval_rejects_invalid_input(
        self, successes, n, confidence
    ):
        with pytest.raises(ValueError):
            intervals.Proportion(successes=successes, trials=n).wilson(
                confidence
            )

    def test_code_hash_ignores_comments_docstrings_and_blank_lines(self):
        plain = "def f(x):\n    return x + 1\n"
        decorated = textwrap.dedent(
            '''
        def f(x):
            """Adds one."""

            # a comment
            return x + 1  # trailing comment
        '''
        )
        assert (
            hashing.Source(text=plain).digest()
            == hashing.Source(text=decorated).digest()
        )

    @pytest.mark.parametrize(
        "changed",
        [
            "def f(x):\n    return x + 2\n",
            "def f(x):\n    return x - 1\n",
            "def g(x):\n    return x + 1\n",
            "def f(x):\n    return x + 1.0\n",
        ],
    )
    def test_code_hash_changes_with_the_logic(self, changed):
        original = "def f(x):\n    return x + 1\n"
        assert (
            hashing.Source(text=original).digest()
            != hashing.Source(text=changed).digest()
        )

    def test_code_hash_keeps_a_docstring_that_shares_a_line_with_code(self):
        one = 'def f():\n    "doc"; return 1\n'
        two = 'def f():\n    "doc"; return 2\n'
        assert (
            hashing.Source(text=one).digest()
            != hashing.Source(text=two).digest()
        )

    def test_code_hash_of_objects_depends_on_order_and_content(self):
        def first() -> int:
            return 1

        def second() -> int:
            return 2

        forward = hashing.Code(objects=(first, second)).digest()
        assert forward == hashing.Code(objects=(first, second)).digest()
        assert forward != hashing.Code(objects=(second, first)).digest()
        assert forward != hashing.Code(objects=(first,)).digest()
        assert len(forward) == 64

    def test_corpus_hash_is_order_independent_and_needs_parts(self):
        assert hashing.Corpus(parts=(HASH_A, HASH_B)).digest() == (
            hashing.Corpus(parts=(HASH_B, HASH_A)).digest()
        )
        assert (
            hashing.Corpus(parts=(HASH_A,)).digest()
            != hashing.Corpus(parts=(HASH_A, HASH_B)).digest()
        )
        with pytest.raises(ValueError):
            hashing.Corpus(parts=()).digest()

    def test_certify_passes_only_when_both_bounds_hold(self):
        good = self.certified()
        assert good.certified == ("label_flip",)
        outcome = good.outcomes[0]
        assert outcome.recall[0] >= POLICY.recall
        assert outcome.alarms[1] <= POLICY.alarms

    def test_low_recall_lower_bound_fails_even_when_the_point_estimate_passes(
        self,
    ):
        # 8/10 = 0.8 meets the floor as a point estimate; the interval does not.
        weak = self.certified(
            results=[self.measured(planted=10, detected=8, fa=0)]
        )
        assert weak.certified == ()
        assert weak.outcomes[0].passed is False

    def test_high_false_alarm_upper_bound_fails(self):
        noisy = self.certified(results=[self.measured(fa=60)])
        assert noisy.certified == ()

    def test_certify_rejects_empty_duplicate_and_bad_inputs(self):
        with pytest.raises(ValueError):
            self.certified(results=[])
        with pytest.raises(ValueError):
            self.certified(results=[self.measured(), self.measured()])
        with pytest.raises(ValueError):
            certificates.Certification.certify(
                "d1", "short", CORPUS, (0,), [self.measured()], POLICY
            )
        with pytest.raises(ValueError):
            certificates.Certification.certify(
                "d1", HASH_A, CORPUS, (), [self.measured()], POLICY
            )
        with pytest.raises(ValueError):
            certificates.Standard(recall=1.5, alarms=0.05)
        with pytest.raises(ValueError):
            certificates.Standard(recall=0.8, alarms=0.05, confidence=1.0)

    def test_store_round_trips_with_stable_bytes(self, tmp_path):
        store = certificates.Store([self.certified()])
        path = tmp_path / "detector_certificates.json"
        store.save(path)
        first = path.read_bytes()
        loaded = certificates.Store.load(path)
        loaded.save(path)
        assert path.read_bytes() == first
        assert loaded.certificates == store.certificates
        assert (
            json.loads(first)["schema_version"] == certificates.SCHEMA_VERSION
        )

    def test_store_rejects_tampered_pass_flags_and_unknown_fields(
        self, tmp_path
    ):
        store = certificates.Store(
            [
                self.certified(
                    results=[self.measured(planted=10, detected=8, fa=0)]
                )
            ]
        )
        document = store.encode()
        document["certificates"][0]["outcomes"][0]["passed"] = True
        with pytest.raises(certificates.CertificateError, match="passed"):
            certificates.Store.decode(document)

        document = store.encode()
        document["certificates"][0]["outcomes"][0]["recall"] = [0.9, 1.0]
        with pytest.raises(certificates.CertificateError, match="interval"):
            certificates.Store.decode(document)

        document = store.encode()
        document["certificates"][0]["extra"] = 1
        with pytest.raises(ValueError, match="unexpected"):
            certificates.Store.decode(document)

        document = store.encode()
        document["schema_version"] = 99
        with pytest.raises(certificates.CertificateError, match="schema"):
            certificates.Store.decode(document)

    def test_a_current_certified_detector_may_gate_for_that_defect_only(self):
        store = certificates.Store([self.certified()])
        assert store.state("d1", HASH_A) is certificates.Freshness.CURRENT
        assert (
            store.status("d1", HASH_A, "label_flip")
            is certificates.Authority.GATING
        )
        assert (
            store.status("d1", HASH_A, "sentinel")
            is certificates.Authority.DESCRIPTIVE
        )
        assert (
            store.authorise("d1", HASH_A, "label_flip")
            is certificates.Authority.GATING
        )
        with pytest.raises(certificates.CertificateError, match="sentinel"):
            store.authorise("d1", HASH_A, "sentinel")

    def test_a_code_change_makes_the_certificate_stale_and_blocks_gating(self):
        store = certificates.Store([self.certified(HASH_A)])
        assert store.state("d1", HASH_B) is certificates.Freshness.STALE
        assert (
            store.status("d1", HASH_B, "label_flip")
            is certificates.Authority.DESCRIPTIVE
        )
        with pytest.raises(certificates.StaleError):
            store.authorise("d1", HASH_B, "label_flip")

    def test_a_detector_without_a_certificate_cannot_be_marked_gating(self):
        # Enforces docs/GLOSSARY.md:426.
        # Enforces website/src/learn/glossary.html:207.
        # Enforces website/src/pages/docs/qualification.astro:42.
        # Enforces website/src/pages/index.astro:462.
        store = certificates.Store()
        assert store.state("d1", HASH_A) is certificates.Freshness.MISSING
        with pytest.raises(
            certificates.CertificateError, match="no certificate"
        ):
            store.authorise("d1", HASH_A, "label_flip")

    def test_a_failed_outcome_does_not_certify_gating(self):
        weak = self.certified(
            results=[self.measured(planted=10, detected=8, fa=0)]
        )
        store = certificates.Store([weak])
        assert (
            store.status("d1", HASH_A, "label_flip")
            is certificates.Authority.DESCRIPTIVE
        )
        with pytest.raises(certificates.CertificateError):
            store.authorise("d1", HASH_A, "label_flip")

    def test_add_replaces_the_entry_with_the_same_key(self):
        first = self.certified()
        second = self.certified(results=[self.measured(detected=180)])
        store = certificates.Store([first])
        store.add(second)
        assert len(store.certificates) == 1
        assert store.certificates[0] == second
        other = self.certified(HASH_B)
        store.add(other)
        assert len(store.certificates) == 2

    def test_descriptive_status_demotes_blocking_decisions(self):
        # Enforces docs/GLOSSARY.md:426-427.
        # Enforces docs/WHAT_SCMLE_CANNOT_DO.md:154.
        # Enforces website/src/learn/glossary.html:207.
        # Enforces website/src/learn/what-scmle-cannot-do.html:33.
        # Enforces website/src/pages/docs/causal-decision.astro:41.
        # Enforces website/src/pages/docs/qualification.astro:106.
        # Enforces website/src/pages/docs/qualification.astro:42.
        # Enforces website/src/pages/index.astro:462.
        descriptive = certificates.Authority.DESCRIPTIVE
        gating = certificates.Authority.GATING
        decision = qualification.Decision
        assert descriptive.demote(decision.BLOCK) is decision.WARN
        assert descriptive.demote(decision.QUARANTINE) is decision.WARN
        assert descriptive.demote(decision.WARN) is decision.WARN
        assert descriptive.demote(decision.PASS) is decision.PASS
        assert gating.demote(decision.BLOCK) is decision.BLOCK

    def test_audit_reports_missing_and_stale_gating_detectors(self):
        store = certificates.Store([self.certified(HASH_A)])
        report = store.audit(
            {
                "d1": (HASH_B, "label_flip"),
                "d2": (HASH_A, "label_flip"),
            }
        )
        assert report.stale == ("d1",)
        assert report.missing == ("d2",)
        assert report.uncertified == ()
        assert not report.ok

        fine = store.audit({"d1": (HASH_A, "label_flip")})
        assert fine.ok

        uncertified = store.audit({"d1": (HASH_A, "sentinel")})
        assert uncertified.uncertified == ("d1",)
        assert store.audit({}).ok

    def test_an_exact_policy_decides_by_the_clopper_pearson_bounds(self):
        policy = certificates.Standard(
            recall=0.8, alarms=0.075, confidence=0.90, method="exact"
        )
        result = self.measured(planted=300, detected=300, fa=60, clean=1000)
        outcome = certificates.Outcome.measure(result, policy)
        upper = stats.beta.ppf(0.95, 61, 940)
        lower = stats.beta.ppf(0.05, 300, 1)
        assert outcome.alarms[1] == pytest.approx(upper, abs=1e-12)
        assert outcome.recall[0] == pytest.approx(lower, abs=1e-12)
        assert outcome.passed is bool(upper <= 0.075 and lower >= 0.8)
        wilson = certificates.Outcome.measure(
            result,
            certificates.Standard(recall=0.8, alarms=0.075, confidence=0.90),
        )
        assert wilson.alarms != outcome.alarms
        with pytest.raises(ValueError, match="method"):
            certificates.Standard(
                recall=0.8, alarms=0.05, confidence=0.95, method="normal"
            )

    def test_an_exact_policy_round_trips_and_an_old_policy_is_refused(
        self,
        tmp_path,
    ):
        store = certificates.Store(
            [
                certificates.Certification.certify(
                    "d1",
                    HASH_A,
                    CORPUS,
                    (0,),
                    [self.measured()],
                    certificates.Standard(
                        recall=0.8, alarms=0.05, confidence=0.90, method="exact"
                    ),
                )
            ]
        )
        path = tmp_path / "store.json"
        store.save(path)
        assert certificates.Store.load(path).certificates == store.certificates
        old = POLICY.encode()
        del old["method"]
        old["schema_version"] = 2
        with pytest.raises(ValueError, match="schema version 2; this build"):
            certificates.Standard.decode(old)
        assert POLICY.method == "wilson"
