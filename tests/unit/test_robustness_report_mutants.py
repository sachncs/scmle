"""Exact documents and validator messages of the robustness reports."""

import types

import pytest

from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import report
from scmle.assurance.robustness import shift
from scmle.assurance.robustness import stability


class Dumped:
    def __init__(self, payload):
        self.payload = payload

    def encode(self):
        return self.payload


class TestRobustnessReportMutants:
    """The robustness report mutants tests."""

    @staticmethod
    def found_stability(**overrides):
        values = {
            "grid": None,
            "findings": (),
            "stability_note": "no grid",
            "rule": Dumped({"s_min": 0.5}),
            "applicable": (),
            "notes": (),
            "gate": certificates.Authority.GATING,
            "store_note": "",
            "note": "",
            "fragile": (),
        }
        values.update(overrides)
        return types.SimpleNamespace(**values)

    @staticmethod
    def make_finding(name, status):
        return types.SimpleNamespace(
            name=name, status=status, encode=lambda: {"name": name}
        )

    def test_a_report_without_a_grid_or_findings_is_exact(self):
        document = report.Stability(found=self.found_stability()).encode()

        assert document["schema_version"] == 2
        assert document["status"] == "not_evaluated"
        assert document["reason"] == "no grid"
        assert document["rule"] == {"s_min": 0.5}
        assert document["grid"] == {
            "declaration_sha256": None,
            "total": None,
            "run": None,
            "subset": None,
            "choices": [],
            "not_run": [],
            "inclusion_note": "first_half and second_half refer to the stored row "
            "order",
        }
        assert document["counts"] == {
            "stable": 0,
            "fragile": 0,
            "not_evaluable": 0,
        }
        assert document["findings"] == []
        assert document["fragile"] == []
        assert set(document) == set(report.STABILITY_KEYS)

    def test_the_estimator_and_guarantee_texts_are_stated(self):
        document = report.Stability(found=self.found_stability()).encode()

        assert document["estimator"].startswith("Spearman rank correlation")
        assert (
            "bootstrap resamples whole groups or time blocks"
            in (document["estimator"])
        )
        assert document["guarantee"].startswith(
            "Stability is relative to the declared specification set and is not "
            "a confirmation."
        )
        assert document["guarantee"].endswith(
            "single test on the confirmation set."
        )

    def test_a_grid_and_findings_are_summarised(self):
        grid = types.SimpleNamespace(
            digest="abc", total=9, specs=(1, 2, 3), subset=True
        )
        findings = (
            self.make_finding("a", stability.STABLE),
            self.make_finding("b", stability.FRAGILE),
            self.make_finding("c", stability.FRAGILE),
            self.make_finding("d", stability.NOT_EVALUABLE),
        )
        document = report.Stability(
            found=self.found_stability(
                grid=grid,
                findings=findings,
                applicable=(Dumped({"choice": 1}), Dumped({"choice": 2})),
                notes=("n1", "n2"),
                fragile=("b", "c"),
            )
        ).encode()

        assert document["status"] == "evaluated"
        assert document["reason"] == (
            "survivors re-run over the declared specification grid"
        )
        assert document["grid"]["declaration_sha256"] == "abc"
        assert document["grid"]["total"] == 9
        assert document["grid"]["run"] == 3
        assert document["grid"]["subset"] is True
        assert document["grid"]["choices"] == [{"choice": 1}, {"choice": 2}]
        assert document["grid"]["not_run"] == ["n1", "n2"]
        assert document["counts"] == {
            "stable": 1,
            "fragile": 2,
            "not_evaluable": 1,
        }
        assert document["fragile"] == ["b", "c"]
        assert document["findings"] == [
            {"name": "a"},
            {"name": "b"},
            {"name": "c"},
            {"name": "d"},
        ]

    def test_the_certificate_note_prefers_the_store_then_the_rule_note(self):
        both = report.Stability(
            found=self.found_stability(store_note="store", note="rule")
        ).encode()
        rule_only = report.Stability(
            found=self.found_stability(note="rule")
        ).encode()

        assert both["certificate"] == {"gate": "gating", "note": "store"}
        assert rule_only["certificate"]["note"] == "rule"

    def test_the_default_certificate_note_depends_on_the_gate(self):
        gating = report.Stability(found=self.found_stability()).encode()
        descriptive = report.Stability(
            found=self.found_stability(gate=certificates.Authority.DESCRIPTIVE)
        ).encode()

        assert gating["certificate"]["note"] == (
            "a current passing certificate lets a fragile verdict quarantine"
        )
        assert descriptive["certificate"]["gate"] == "descriptive"
        assert descriptive["certificate"]["note"] == (
            "no current passing certificate: a fragile verdict is a warning"
        )

    def test_the_confirmation_filter_text_defaults_and_is_overridden(self):
        default = report.Stability(found=self.found_stability()).encode()
        given = report.Stability(
            found=self.found_stability(), note="withdrew 2"
        ).encode()

        assert default["confirmation_filter"].startswith(
            "not applied: the charter does not ask for fragile survivors to be "
            "withdrawn"
        )
        assert default["confirmation_filter"].endswith("on their own merits")
        assert given["confirmation_filter"] == "withdrew 2"

    @staticmethod
    def found_shift(**overrides):
        values = {
            "shift": Dumped(
                {
                    "status": "pass",
                    "reason": "r",
                    "agreement": 0.5,
                    "c2st": {"a": 1},
                    "mmd": {"b": 2},
                    "features": [{"column": "x"}],
                }
            ),
            "classifier": certificates.Authority.GATING,
            "kernel": certificates.Authority.DESCRIPTIVE,
            "coverage": (Dumped({"level": "l1"}), Dumped({"level": "l2"})),
            "forward": Dumped({"status": "skipped"}),
            "store_note": "note",
            "drift": Dumped({"status": "unverifiable", "reason": "no time"}),
        }
        values.update(overrides)
        return types.SimpleNamespace(**values)

    def test_the_shift_report_carries_each_part(self):
        document = report.Shift(found=self.found_shift()).encode()

        assert document["schema_version"] == 2
        assert document["status"] == "pass"
        assert document["reason"] == "r"
        assert document["agreement"] == 0.5
        assert document["c2st"] == {"a": 1}
        assert document["mmd"] == {"b": 2}
        assert document["features"] == [{"column": "x"}]
        assert document["coverage"] == [{"level": "l1"}, {"level": "l2"}]
        assert document["forward"] == {"status": "skipped"}
        assert document["certificate"] == {
            "gates": {shift.C2ST_ID: "gating", shift.MMD_ID: "descriptive"},
            "note": "note",
        }
        assert document["periods"] == {
            "status": "unverifiable",
            "reason": "no time",
        }
        assert set(document) == set(report.SHIFT_KEYS)
        assert document["assumptions"] == [
            "Selection into the deployment sample is assumed random.",
            "Two-sample tests detect covariate shift, not label or concept shift.",
            "A pass means no shift was detected, not that none exists.",
            (
                "Exact only under exchangeability of the sides; clustered or "
                "temporal data need block-matched samples."
            ),
        ]

    def test_the_key_tuples_are_exact(self):
        assert report.SCHEMA_VERSION == 2
        assert report.STABILITY_STATUSES == ("evaluated", "not_evaluated")
        assert report.FINDING_STATUSES == ("stable", "fragile", "not_evaluable")
        assert report.FINDING_KEYS == (
            "name",
            "status",
            "reason",
            "specs",
            "attribution",
        )
        assert report.STABILITY_KEYS == (
            "schema_version",
            "status",
            "reason",
            "estimator",
            "rule",
            "grid",
            "certificate",
            "counts",
            "fragile",
            "findings",
            "confirmation_filter",
            "guarantee",
        )
        assert report.SHIFT_KEYS == (
            "schema_version",
            "status",
            "reason",
            "agreement",
            "c2st",
            "mmd",
            "features",
            "coverage",
            "periods",
            "forward",
            "certificate",
            "assumptions",
        )

    def test_require_keys_names_the_document_and_the_missing_keys(self):
        with pytest.raises(
            ValueError, match=r"^thing is missing \['b', 'c'\]$"
        ):
            report.Document.require(
                {"schema_version": 1, "a": 1}, ("a", "b", "c"), "thing"
            )
        with pytest.raises(
            ValueError, match=r"^thing has an unsupported schema_version$"
        ):
            report.Document.require(
                {"schema_version": 3, "a": 1}, ("a",), "thing"
            )
        with pytest.raises(
            ValueError, match=r"^thing has an unsupported schema_version$"
        ):
            report.Document.require(
                {"schema_version": 0, "a": 1}, ("a",), "thing"
            )
        with pytest.raises(
            ValueError, match=r"^thing has an unsupported schema_version$"
        ):
            report.Document.require(
                {"schema_version": 1, "a": 1}, ("a",), "thing"
            )
        report.Document.require({"schema_version": 2, "a": 1}, ("a",), "thing")

    @staticmethod
    def valid_stability():
        document = report.Stability(
            found=TestRobustnessReportMutants.found_stability()
        ).encode()
        document["findings"] = [
            {
                "name": "x",
                "status": "stable",
                "reason": "",
                "specs": [],
                "attribution": {},
            }
        ]
        return document

    def test_validate_stability_messages_and_findings(self):
        good = self.valid_stability()
        report.Stability.check(good)

        with pytest.raises(
            ValueError, match=r"^stability report has an unknown status$"
        ):
            report.Stability.check({**good, "status": "bogus"})
        with pytest.raises(
            ValueError, match=r"^a finding has an unknown status$"
        ):
            report.Stability.check(
                {
                    **good,
                    "findings": [{**good["findings"][0], "status": "bogus"}],
                }
            )
        lacking = {k: v for k, v in good["findings"][0].items() if k != "specs"}
        with pytest.raises(
            ValueError, match=r"^finding is missing \['specs'\]$"
        ):
            report.Stability.check({**good, "findings": [lacking]})
        for status in ("stable", "fragile", "not_evaluable"):
            report.Stability.check(
                {
                    **good,
                    "findings": [{**good["findings"][0], "status": status}],
                }
            )
        report.Stability.check({**good, "status": "not_evaluated"})

    def test_validate_shift_messages_and_statuses(self):
        document = report.Shift(found=self.found_shift()).encode()
        document["status"] = "unverifiable"
        report.Shift.check(document)
        report.Shift.check({**document, "status": "fail"})
        report.Shift.check({**document, "status": "pass"})

        with pytest.raises(
            ValueError, match=r"^shift report has an unknown status$"
        ):
            report.Shift.check({**document, "status": "bogus"})
        with pytest.raises(
            ValueError,
            match=r"^a pass needs a deployment sample and a test$",
        ):
            report.Shift.check({**document, "status": "pass", "c2st": None})
        report.Shift.check({**document, "status": "fail", "c2st": None})
        with pytest.raises(ValueError, match=r"^shift report is missing "):
            report.Shift.check({"schema_version": 1})

    def test_validate_stability_names_the_report_in_its_errors(self):
        with pytest.raises(
            ValueError, match=r"^stability report is missing \["
        ):
            report.Stability.check({"schema_version": 1})
        good = self.valid_stability()
        with pytest.raises(
            ValueError,
            match=r"^stability report has an unsupported schema_version$",
        ):
            report.Stability.check({**good, "schema_version": 3})
