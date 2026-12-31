"""Wiring of the admissibility tests and data detectors onto the exploration set."""

import numpy
import pandas
import pytest

from scmle.assurance.admissibility import qualify
import scmle.assurance.admissibility.dag
import scmle.assurance.admissibility.leakage
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen import settings
from scmle.assurance.admissibility.screen import vetting
import scmle.assurance.charter.causal
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.contracts import errors
from scmle.contracts import qualification
from tests.unit.test_charter_contracts import CharterContracts


class TestAdmissibilityQualify:
    """The admissibility qualify tests."""

    @staticmethod
    def leaky(rows=400, seed=0):
        rng = numpy.random.default_rng(seed)
        frame = pandas.DataFrame(
            {"a": rng.normal(size=rows), "b": rng.normal(size=rows)}
        )
        target = pandas.Series(
            (frame.a + rng.normal(size=rows) > 0).astype(int), name="y"
        )
        frame["copy"] = target.to_numpy() * 1.0
        return frame, target

    def test_a_missing_store_is_descriptive_and_says_so(self, tmp_path):
        loaded = qualify.Shelf.load(qualify.F5_STORE, tmp_path)

        assert loaded.store is None
        assert "descriptive" in loaded.note

    def test_an_unreadable_store_is_descriptive_and_says_so(self, tmp_path):
        (tmp_path / qualify.F5_STORE).write_text("not json")

        loaded = qualify.Shelf.load(qualify.F5_STORE, tmp_path)

        assert loaded.store is None
        assert "unreadable" in loaded.note

    def test_the_shipped_stores_are_found_from_a_checkout(self):
        assert qualify.Shelf.load(qualify.F5_STORE).store is not None
        assert planning.Certificates.bundled() is not None

    def test_without_detector_certificates_only_the_screen_gates(
        self, tmp_path
    ):
        # The detectors still need their certificates; the leakage screen does
        # not, because its false alarms are bounded by construction (ERR-1).
        # Enforces docs/GLOSSARY.md:428.
        # Enforces website/src/learn/glossary.html:207.
        # Enforces website/src/pages/docs/qualification.astro:22.
        features, target = self.leaky()

        found = qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            directory=tmp_path,
        )

        assert found.gate is certificates.Authority.GATING
        assert "copy" in found.suspects
        assert "copy" in found.quarantined
        assert found.store is None
        assert any("detectors are descriptive" in note for note in found.notes)
        assert all(
            s is certificates.Authority.DESCRIPTIVE
            for by_defect in found.detectors.status.values()
            for s in by_defect.values()
        )

    def test_the_charter_run_uses_the_same_screen_as_a_run_without_one(self):
        features, target = self.leaky()

        found = qualify.Qualification.run(
            features, target, kind="predictive", classification=True, seed=0
        )
        direct = vetting.Vetting.certified("y", "classification", 0).vet(
            features.assign(y=target), list(features.columns)
        )

        assert found.leakage is not None
        assert found.leakage.encode() == direct.encode()
        assert [f.feature for f in found.leakage.suspects] == [
            f.feature for f in direct.suspects
        ]

    def test_a_certified_suspect_is_quarantined_and_ledgered(self):
        features, target = self.leaky()

        found = qualify.Qualification.run(
            features, target, kind="predictive", classification=True, seed=0
        )

        assert found.gate is certificates.Authority.GATING
        assert set(found.quarantined) == {"copy"}
        assert "leakage suspicion" in found.quarantined["copy"]
        sources = {source for source, check in found.checks}
        assert sources == {settings.DETECTOR_ID}
        by_id = {check.identifier: check for source, check in found.checks}
        assert by_id["leakage.screen.skill:copy"].decision is (
            qualification.Decision.QUARANTINE
        )
        assert by_id["leakage.screen.skill:a"].decision is (
            qualification.Decision.PASS
        )

    def test_a_suspect_without_a_gate_only_warns(self):
        features, target = self.leaky()
        frame = features.assign(y=target)
        report = scanner.Scanner(
            target="y",
            task="classification",
            cfg=scmle.assurance.admissibility.leakage.CERTIFIED,
        ).screen(frame)
        finding = next(f for f in report.suspects if f.feature == "copy")
        assert finding.gate is certificates.Authority.DESCRIPTIVE
        check = qualify.Diagnosis(rows=report.rows, seed=0).screened(finding, 0)
        assert check.decision is qualification.Decision.WARN

    def test_a_regression_leak_is_gated_and_quarantined(self):
        # ERR-1: a leak in a continuous target gates and is quarantined;
        # before, regression never gated.
        features, target = self.leaky()
        target = target.astype(float) + numpy.arange(len(target)) * 1e-3
        features["copy"] = target.to_numpy()

        found = qualify.Qualification.run(
            features, target, kind="predictive", classification=False, seed=0
        )

        assert found.gate is certificates.Authority.GATING
        assert "copy" in found.quarantined

    def test_a_causal_estimand_without_a_graph_skips_admissibility(self):
        features, target = self.leaky(rows=120)

        found = qualify.Qualification.run(
            features, target, kind="causal", classification=True, seed=0
        )

        assert found.table is None and found.leakage is None
        assert found.checks == ()
        assert any("graph" in note for note in found.notes)

    @staticmethod
    def causal_world(rows=500, seed=0):
        rng = numpy.random.default_rng(seed)
        x1 = rng.normal(size=rows)
        t = (rng.uniform(size=rows) < 1 / (1 + numpy.exp(-x1))).astype(float)
        after = t + rng.normal(size=rows)  # a descendant of the treatment
        y = pandas.Series(2 * t + x1 + rng.normal(size=rows), name="y")
        return pandas.DataFrame({"x1": x1, "t": t, "after": after}), y

    @staticmethod
    def spec(assumptions):
        return scmle.assurance.charter.causal.Question(
            treatment="t",
            outcome="y",
            estimand="ATE",
            assumptions=assumptions,
            strategies=("backdoor_aipw",),
        )

    @staticmethod
    def graph():
        return scmle.assurance.admissibility.dag.Dag(
            nodes=("after", "t", "x1", "y"),
            edges=(("t", "after"), ("t", "y"), ("x1", "t"), ("x1", "y")),
            latent=(),
            source="test",
            prompt="none",
        )

    def test_a_causal_estimand_with_a_graph_applies_the_graph_rules(self):
        features, target = self.causal_world()

        found = qualify.Qualification.run(
            features,
            target,
            kind="causal",
            classification=False,
            seed=0,
            causal=self.spec(("unconfoundedness_given:x1", "positivity")),
            dag=self.graph(),
        )

        assert found.table is not None and found.table.kind == "causal"
        assert set(found.quarantined) == {"after"}
        assert "descendant of the treatment" in found.quarantined["after"]
        assert found.dag["dag_hash"] == self.graph().digest()
        assert found.dag["adjustment_members_refused"] == {}
        assert found.dag["falsification"]["ran"] is True
        assert not any("graph" in note for note in found.notes)

    def test_a_refused_adjustment_member_is_reported_and_called_ineligible(
        self,
    ):
        features, target = self.causal_world()

        found = qualify.Qualification.run(
            features,
            target,
            kind="causal",
            classification=False,
            seed=0,
            causal=self.spec(("unconfoundedness_given:x1,after", "positivity")),
            dag=self.graph(),
        )

        assert set(found.dag["adjustment_members_refused"]) == {"after"}
        assert any("backdoor_aipw is ineligible" in n for n in found.notes)

    def test_a_graph_that_names_missing_columns_cannot_be_tested_but_runs(self):
        features, target = self.causal_world()
        wide = scmle.assurance.admissibility.dag.Dag(
            nodes=("t", "u", "x1", "y"),
            edges=(("t", "y"), ("u", "y"), ("x1", "t")),
            latent=(),
            source="test",
            prompt="none",
        )

        found = qualify.Qualification.run(
            features,
            target,
            kind="causal",
            classification=False,
            seed=0,
            causal=self.spec(("unconfoundedness_given:x1", "positivity")),
            dag=wide,
        )

        assert found.dag["falsification"]["ran"] is False
        assert any("could not be tested" in n for n in found.notes)

    def test_many_candidates_without_a_declared_set_say_the_claim_is_attested_at_best(
        self,
    ):
        rng = numpy.random.default_rng(1)
        columns = {f"c{i}": rng.normal(size=300) for i in range(17)}
        columns["t"] = rng.integers(0, 2, 300).astype(float)
        features = pandas.DataFrame(columns)
        target = pandas.Series(rng.normal(size=300), name="y")
        nodes = tuple(sorted([*columns, "y"]))
        edges = tuple(
            sorted([("t", "y"), *[(f"c{i}", "y") for i in range(17)]])
        )

        found = qualify.Qualification.run(
            features,
            target,
            kind="causal",
            classification=False,
            seed=0,
            causal=self.spec(("positivity",)),
            dag=scmle.assurance.admissibility.dag.Dag(
                nodes=nodes,
                edges=edges,
                latent=(),
                source="test",
                prompt="none",
            ),
        )

        assert any("attested at best" in n for n in found.notes)

    def test_structure_columns_are_not_candidates(self):
        features, target = self.leaky(rows=120)
        features["g"] = numpy.arange(len(target)) % 6

        found = qualify.Qualification.run(
            features,
            target,
            kind="predictive",
            classification=True,
            seed=0,
            structure=("g",),
            group_column="g",
        )

        assert found.table is not None
        assert "g" not in [d.name for d in found.table.decisions]

    @staticmethod
    def make_ledger(path=None):
        charter = CharterContracts.make_charter()
        return scmle.assurance.ledger.ledger.Ledger.create(
            path,
            charter_hash=charter.digest,
            config=online_fdr.Settings(
                rule=online_fdr.ELOND, alpha=charter.budget.exploration.initial
            ),
            alpha=charter.budget.confirmation.alpha,
            seed=0,
        )

    @staticmethod
    def sample_check(set_id=qualification.Subset.EXPLORATION):
        return qualification.Check(
            identifier="leakage.skill:copy",
            null="no skill",
            statistic=0.9,
            p_value=0.01,
            interval=None,
            effect=0.9,
            n=100,
            decision=qualification.Decision.WARN,
            subset=set_id,
            seeds=(0, "leakage", 0),
            tier=qualification.Tier.UNVERIFIED,
        )

    def test_a_diagnostic_spends_no_wealth_and_survives_reload(self, tmp_path):
        path = tmp_path / "ledger.jsonl"
        ledger = self.make_ledger(path)
        before = ledger.wealth

        ledger.inspect(self.sample_check(), "f4-leakage-skill")
        ledger.freeze()

        assert ledger.wealth == before
        assert not ledger.hypotheses
        reloaded = scmle.assurance.ledger.ledger.Ledger.load(path)
        assert reloaded.diagnostics == [self.sample_check()]
        assert reloaded.head == ledger.head

    def test_a_diagnostic_cannot_follow_the_freeze(self):
        ledger = self.make_ledger()
        ledger.freeze()

        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="frozen"
        ):
            ledger.inspect(self.sample_check(), "f4-leakage-skill")

    def test_a_diagnostic_that_read_c_is_refused(self):
        ledger = self.make_ledger()
        check = self.sample_check(qualification.Subset.CONFIRMATION)

        with pytest.raises(
            scmle.assurance.ledger.ledger.LedgerError, match="exploration"
        ):
            ledger.inspect(check, "f4-leakage-skill")

    @staticmethod
    def causal_run():
        features, target = TestAdmissibilityQualify.causal_world()
        return qualify.Qualification.run(
            features,
            target,
            kind="causal",
            classification=False,
            seed=0,
            causal=TestAdmissibilityQualify.spec(
                ("unconfoundedness_given:x1", "positivity")
            ),
            dag=TestAdmissibilityQualify.graph(),
        )

    def test_an_input_problem_is_a_note_and_a_defect_is_not(self, monkeypatch):
        # ERR-20: the gate caught every ValueError, so a bug in the graph rules
        # became a note that the rules "were not applied".
        def unusable(*args, **kwargs):
            raise errors.InputError("the graph names no treatment")

        monkeypatch.setattr(qualify.rules.Admissibility, "build", unusable)
        found = self.causal_run()
        assert any("graph rules were not applied" in n for n in found.notes)

        def broken(*args, **kwargs):
            raise ValueError("a defect")

        monkeypatch.setattr(qualify.rules.Admissibility, "build", broken)
        with pytest.raises(ValueError, match="a defect"):
            self.causal_run()

    def test_an_input_error_is_still_a_value_error_and_a_data_error(self):
        error = errors.InputError("bad")
        assert isinstance(error, ValueError) and isinstance(
            error, errors.DataError
        )
        assert error.category == "input"
