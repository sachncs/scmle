"""Certification runs and the smoke gate built from the whole harness."""

import json
import pathlib

import pandas
import pytest

from benchmarks.qualification import __main__
from benchmarks.qualification import certify
from benchmarks.qualification import inject
from benchmarks.qualification import smoke
from benchmarks.qualification import standins
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.detectors import sentinels

POLICY = certificates.Standard(recall=0.5, alarms=0.1)


class TestQualificationCertify:
    """The qualification certify tests."""

    @staticmethod
    def under_mutation() -> bool:
        """Whether mutmut has instrumented the sources the certificates hash.

        A certificate records the hash of its detector's source. mutmut rewrites
        the sources in its scope (`setup.cfg`), so `--check` can only report them
        stale there; that is the instrument working, not a regression.
        """
        text = pathlib.Path(sentinels.__file__).read_text(encoding="utf-8")
        return "__mutmut_orig" in text

    @staticmethod
    def small_frame(rows: int = 120) -> pandas.DataFrame:
        return standins.demo_frame().head(rows).reset_index(drop=True)

    @staticmethod
    def duplicate_plan() -> certify.DefectPlan:
        return certify.DefectPlan(
            "duplicate_exact",
            lambda frame, seed: inject.inject_duplicates(frame, 0.1, seed),
        )

    def test_the_frame_digest_follows_the_data(self):
        frame = self.small_frame()
        assert certify.frame_digest(frame) == certify.frame_digest(frame.copy())
        changed = frame.copy()
        changed.iloc[0, 0] += 1.0
        assert certify.frame_digest(changed) != certify.frame_digest(frame)
        assert len(certify.frame_digest(frame)) == 64

    def test_a_detector_that_finds_the_plants_is_certified(self):
        frame = self.small_frame()
        result = certify.certify_detector(
            "dup",
            standins.duplicate_standin,
            hashing.Code(objects=(standins.duplicate_standin,)).digest(),
            frame,
            [self.duplicate_plan()],
            seeds=(0, 1),
            policy=POLICY,
        )
        outcome = result.outcomes[0]
        assert outcome.certificate.planted == 2 * round(0.1 * len(frame))
        assert outcome.certificate.recall == 1.0
        assert outcome.certificate.alarms == 0
        # Clean rows are counted once even with two seeds (no pseudo-replication).
        assert outcome.certificate.clean == len(frame)
        assert result.certified == ("duplicate_exact",)
        assert result.seeds == (0, 1)
        assert (
            result.digests["corpus"]
            == hashing.Corpus(parts=(certify.frame_digest(frame),)).digest()
        )

    def test_a_detector_that_finds_nothing_is_not_certified(self):
        def silent(frame: pandas.DataFrame) -> pandas.Series:
            return pandas.Series(False, index=frame.index)

        result = certify.certify_detector(
            "silent",
            silent,
            hashing.Code(objects=(silent,)).digest(),
            self.small_frame(),
            [self.duplicate_plan()],
            seeds=(0,),
            policy=POLICY,
        )
        assert result.outcomes[0].certificate.recall == 0.0
        assert result.certified == ()

    def test_a_detector_that_flags_everything_is_not_certified(self):
        def alarmist(frame: pandas.DataFrame) -> pandas.Series:
            return pandas.Series(True, index=frame.index)

        result = certify.certify_detector(
            "alarmist",
            alarmist,
            hashing.Code(objects=(alarmist,)).digest(),
            self.small_frame(),
            [self.duplicate_plan()],
            seeds=(0,),
            policy=POLICY,
        )
        outcome = result.outcomes[0]
        assert outcome.certificate.recall == 1.0
        assert outcome.certificate.fallout == 1.0
        assert outcome.passed is False

    @pytest.mark.parametrize(
        "bad",
        [
            lambda frame: pandas.Series(True, index=frame.index[:-1]),
            lambda frame: pandas.Series(1, index=frame.index),
            lambda frame: [True] * len(frame),
        ],
    )
    def test_a_malformed_detector_output_is_refused(self, bad):
        with pytest.raises(ValueError, match="flags"):
            certify.certify_detector(
                "bad",
                bad,
                "a" * 64,
                self.small_frame(),
                [self.duplicate_plan()],
                seeds=(0,),
                policy=POLICY,
            )

    def test_certification_needs_plans_seeds_and_a_unique_defect_type(self):
        args = ("d", standins.duplicate_standin, "a" * 64, self.small_frame())
        with pytest.raises(ValueError, match="plan"):
            certify.certify_detector(*args, [], seeds=(0,), policy=POLICY)
        with pytest.raises(ValueError, match="seed"):
            certify.certify_detector(
                *args, [self.duplicate_plan()], seeds=(), policy=POLICY
            )
        with pytest.raises(ValueError, match="defect type"):
            certify.certify_detector(
                *args,
                [self.duplicate_plan(), self.duplicate_plan()],
                seeds=(0,),
                policy=POLICY,
            )

    def test_certification_is_reproducible(self):
        first = standins.certify_all(seeds=(0, 1))
        second = standins.certify_all(seeds=(0, 1))
        assert first.certificates == second.certificates

    def test_every_standin_is_certified_with_its_current_code_hash(self):
        store = standins.certify_all(seeds=(0, 1, 2))
        for name, standin in standins.STANDINS.items():
            digest = standin.code_hash()
            assert store.state(name, digest) is certificates.Freshness.CURRENT
            assert (
                store.status(name, digest, standin.plan.defect_type)
                is certificates.Authority.GATING
            )
            assert standin.code_hash() == standin.code_hash()

    def test_editing_a_standin_makes_its_certificate_stale(self):
        store = standins.certify_all(seeds=(0,))
        name = "standin-duplicate"
        changed = "f" * 64
        assert store.state(name, changed) is certificates.Freshness.STALE
        with pytest.raises(certificates.StaleError):
            store.authorise(name, changed, "duplicate_exact")

    def test_the_committed_sample_is_current_for_the_standin_code(self):
        store = certificates.Store.load(standins.SAMPLE_PATH)
        assert {c.detector for c in store.certificates} == set(
            standins.STANDINS
        )
        problems = standins.sample_problems(store)
        assert problems == []

    def test_a_sample_with_an_old_code_hash_is_reported(self):
        store = certificates.Store.load(standins.SAMPLE_PATH)
        document = store.encode()
        document["certificates"][0]["digests"]["code"] = "0" * 64
        stale = certificates.Store.decode(document)
        assert standins.sample_problems(stale)

    def test_the_smoke_gate_passes_and_lists_every_check(self):
        report = smoke.run_smoke()
        names = {check.name for check in report.checks}
        assert report.ok, [c for c in report.checks if not c.ok]
        assert {
            "injector masks are exact",
            "mask checker detects a corrupted mask",
            "null size inside the band",
            "biased test falls outside the band",
            "oracles load and agree",
            "corpus manifest is valid",
            "stand-in certificates",
            "stale certificate demotes gating",
        } <= names

    def test_the_smoke_gate_can_fail(self):
        report = smoke.run_smoke(sabotage="size")
        assert not report.ok
        failed = {c.name for c in report.checks if not c.ok}
        assert "null size inside the band" in failed

    @pytest.mark.skipif(
        under_mutation(),
        reason="mutmut instruments the hashed detector sources",
    )
    def test_the_command_line_runs_smoke_check_and_writes_a_sample(
        self, tmp_path, capsys
    ):
        assert __main__.main(["--smoke"]) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed["ok"] is True
        assert __main__.main(["--check"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
        target = tmp_path / "sample.json"
        assert __main__.main(["--write-sample", str(target)]) == 0
        capsys.readouterr()
        written = certificates.Store.load(target)
        assert standins.sample_problems(written) == []
        with pytest.raises(SystemExit):
            __main__.main([])

    def test_check_fails_when_a_gating_detector_has_no_certificate(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setitem(__main__.GATING, "ghost", ("a" * 64, "label_flip"))
        assert __main__.main(["--check"]) == 1
        printed = json.loads(capsys.readouterr().out)
        assert printed["ok"] is False
        assert printed["missing"] == ["ghost"]
