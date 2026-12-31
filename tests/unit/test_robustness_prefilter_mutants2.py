"""The second stage's records and notes, whatever the gate status."""

import types

import pytest

from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import prefilter
from scmle.assurance.robustness import shift
from scmle.assurance.robustness import stability
from scmle.contracts import qualification
from scmle.runtime import randomness


class TestRobustnessPrefilterMutants2:
    """The robustness prefilter mutants2 tests."""

    @staticmethod
    def make_check(identifier, subset=qualification.Subset.EXPLORATION):
        return qualification.Check(
            identifier=identifier,
            null="h",
            statistic=0.5,
            p_value=0.5,
            interval=None,
            effect=0.1,
            n=10,
            decision=qualification.Decision.PASS,
            subset=subset,
            seeds=(1, identifier, 0),
            tier=qualification.Tier.UNVERIFIED,
        )

    @staticmethod
    def make_finding(name, status, check=None, reason="why"):
        return types.SimpleNamespace(
            name=name, status=status, check=check, reason=reason
        )

    @staticmethod
    def make_found(
        findings=(),
        gate=certificates.Authority.GATING,
        c2st=None,
        mmd=None,
        features=(),
        rule_note="",
        store_note="",
    ):
        return types.SimpleNamespace(
            findings=tuple(findings),
            gate=gate,
            fragile=tuple(
                f.name for f in findings if f.status == stability.FRAGILE
            ),
            shift=types.SimpleNamespace(c2st=c2st, mmd=mmd, features=features),
            rule=stability.DEFAULT_RULE,
            note=rule_note,
            store_note=store_note,
        )

    @staticmethod
    def make_hypothesis(column, identifier):
        return types.SimpleNamespace(
            spec=types.SimpleNamespace(column=column), identifier=identifier
        )

    @staticmethod
    def stage_with(found, requested, rows=40, seed=3):
        seen = []

        def compute(columns):
            seen.append(columns)
            return found

        return prefilter.Prefilter(compute, requested, rows, seed), seen

    def test_the_constants_are_exact(self):
        assert prefilter.FILTER_ID == "f6-stability-filter"
        assert prefilter.FEATURE_SHIFT_ID == "f6-shift-feature"
        assert prefilter.MAX_FEATURE_ROWS == 200

    def test_a_feature_check_records_the_row_and_the_context(self):
        row = types.SimpleNamespace(
            column="age",
            statistic=2.5,
            p_value=0.125,
            effect=0.75,
            rejected=True,
        )

        (check,) = prefilter.Prefilter(
            compute=None, requested=False, rows=33, seed=9
        ).shifts(types.SimpleNamespace(features=(row,)))

        assert check.identifier == "f6-shift-feature:age"
        assert check.null == (
            "'age' has the same distribution in the exploration rows and the "
            "reference sample"
        )
        assert check.statistic == 2.5
        assert check.p_value == 0.125
        assert check.interval is None
        assert check.effect == 0.75
        assert check.n == 33
        assert check.tier is qualification.Tier.UNVERIFIED
        assert (
            check.seeds
            == randomness.Stream(
                seed=9, component="f6-shift-feature", index=0
            ).path()
        )

    def test_the_cap_keeps_the_first_rejected_columns(self):
        rows = tuple(
            types.SimpleNamespace(
                column=f"c{i}",
                statistic=1.0,
                p_value=0.5,
                effect=0.0,
                rejected=i >= 250,
            )
            for i in range(300)
        )

        checks = prefilter.Prefilter(
            compute=None, requested=False, rows=1, seed=0
        ).shifts(types.SimpleNamespace(features=rows))

        assert len(checks) == 200
        assert checks[0].identifier == "f6-shift-feature:c250"
        assert checks[49].identifier == "f6-shift-feature:c299"
        assert checks[50].identifier == "f6-shift-feature:c0"
        assert checks[-1].identifier == "f6-shift-feature:c149"

    def test_diagnostics_are_ordered_and_keep_only_exploration_checks(self):
        first = self.make_check("s1")
        outside = self.make_check("s2", qualification.Subset.CONFIRMATION)
        c2st = self.make_check("c2st")
        mmd = self.make_check("mmd")
        found = self.make_found(
            findings=(
                self.make_finding("a", stability.STABLE, first),
                self.make_finding("b", stability.STABLE, None),
                self.make_finding("c", stability.STABLE, outside),
            ),
            c2st=c2st,
            mmd=mmd,
            features=(
                types.SimpleNamespace(
                    column="x",
                    statistic=1.0,
                    p_value=0.5,
                    effect=0.0,
                    rejected=False,
                ),
            ),
        )

        rows = prefilter.Prefilter(
            compute=None, requested=False, rows=7, seed=2
        ).gather(found)

        assert [source for source, check in rows] == [
            stability.DETECTOR_ID,
            shift.C2ST_ID,
            shift.MMD_ID,
            "f6-shift-feature",
        ]
        assert rows[0][1] is first
        assert rows[1][1] is c2st
        assert rows[2][1] is mmd
        assert rows[3][1].identifier == "f6-shift-feature:x"
        assert rows[3][1].n == 7

    def test_diagnostics_skip_missing_shift_checks(self):
        found = self.make_found(mmd=self.make_check("mmd"))

        rows = prefilter.Prefilter(
            compute=None, requested=False, rows=1, seed=0
        ).gather(found)

        assert [source for source, check in rows] == [shift.MMD_ID]

    def test_an_unrequested_stage_only_describes(self):
        found = self.make_found(
            findings=(self.make_finding("o", stability.FRAGILE),),
            gate=certificates.Authority.GATING,
        )
        stage, seen = self.stage_with(found, requested=False)

        result = stage(
            [self.make_hypothesis("o", "h1"), self.make_hypothesis(None, "h2")]
        )

        assert seen == [("o",)]
        assert stage.found is found
        assert stage.applied is False
        assert stage.note == (
            "not applied: the charter does not ask for fragile survivors to be "
            "withdrawn"
        )
        assert dict(result.reasons) == {}
        assert result.accounted is False
        assert result.rule["requested"] is False
        assert result.rule["applied"] is False

    @pytest.mark.parametrize(
        ("rule_note", "store_note", "suffix"),
        [
            ("", "", ""),
            ("rule says no", "", " (rule says no)"),
            ("", "store says no", " (store says no)"),
            ("rule says no", "store says no", " (rule says no)"),
        ],
    )
    def test_a_requested_but_descriptive_stage_explains_itself(
        self, rule_note, store_note, suffix
    ):
        found = self.make_found(
            findings=(self.make_finding("o", stability.FRAGILE),),
            gate=certificates.Authority.DESCRIPTIVE,
            rule_note=rule_note,
            store_note=store_note,
        )
        stage = self.stage_with(found, requested=True)[0]

        result = stage([self.make_hypothesis("o", "h1")])

        assert stage.applied is False
        assert stage.note == (
            "requested but not applied: the stability rule has no current "
            "passing certificate for these thresholds, so fragile verdicts are "
            "warnings" + suffix
        )
        assert dict(result.reasons) == {}
        assert result.accounted is True
        assert result.rule["gate"] == "descriptive"
        assert result.rule["fragile"] == ["o"]
        assert result.rule["note"] == stage.note

    def test_a_gating_requested_stage_withdraws_the_fragile_survivors(self):
        found = self.make_found(
            findings=(
                self.make_finding("o", stability.FRAGILE, reason="moves"),
                self.make_finding("s", stability.STABLE),
                self.make_finding("p", stability.FRAGILE, reason="flips"),
            ),
            c2st=self.make_check("c2st"),
            features=(
                types.SimpleNamespace(
                    column="x",
                    statistic=1.0,
                    p_value=0.5,
                    effect=0.0,
                    rejected=False,
                ),
            ),
        )
        stage = self.stage_with(found, requested=True, rows=12, seed=5)[0]

        result = stage(
            [
                self.make_hypothesis("s", "h1"),
                self.make_hypothesis("o", "h2"),
                self.make_hypothesis("p", "h3"),
                self.make_hypothesis("zz", "h4"),
            ]
        )

        assert stage.applied is True
        assert dict(result.reasons) == {
            "h2": "fragile across the declared grid: moves",
            "h3": "fragile across the declared grid: flips",
        }
        assert stage.note == (
            "applied before C was opened: 2 of 4 survivors withdrawn as fragile; "
            "the verdicts read the exploration set only"
        )
        assert result.accounted is True
        assert dict(result.rule) == {
            "name": "f6-stability-filter",
            "requested": True,
            "applied": True,
            "gate": "gating",
            "thresholds": stability.DEFAULT_RULE.encode(),
            "assessed": ["o", "s", "p"],
            "fragile": ["o", "p"],
            "note": stage.note,
        }
        assert result.diagnostics == prefilter.Prefilter(
            compute=None, requested=False, rows=12, seed=5
        ).gather(found)
        assert len(result.diagnostics) == 2
        feature = result.diagnostics[1][1]
        assert feature.n == 12
        assert (
            feature.seeds
            == randomness.Stream(
                seed=5, component="f6-shift-feature", index=0
            ).path()
        )

    def test_survivors_without_a_column_are_not_assessed(self):
        stage, seen = self.stage_with(self.make_found(), requested=True)

        stage([self.make_hypothesis("a", "h1"), self.make_hypothesis("", "h2")])

        assert seen == [("a",)]
