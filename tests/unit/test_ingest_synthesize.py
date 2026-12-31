"""As-of view and synthesis: point-in-time correctness and bookkeeping."""

import ast
import datetime
import fractions
import pathlib

import numpy
import pandas
import pytest

from benchmarks.qualification import ingest_checks
from scmle.assurance.admissibility import provenance
from scmle.assurance.ingest import asof_view
from scmle.assurance.ingest.synthesize import evaluation
from scmle.assurance.ingest.synthesize import grammar
from scmle.assurance.ingest.synthesize import selection
from scmle.assurance.ledger import online_fdr
import scmle.assurance.ledger.ledger
from scmle.contracts import qualification

ROOT = pathlib.Path(__file__).resolve().parents[2]


class TestIngestSynthesize:
    """The ingest synthesize tests."""

    @staticmethod
    def small_view(rule=None, permissive=False):
        frame = pandas.DataFrame(
            {
                "cid": [1, 1, 1, 2],
                "ev": [1.0, 5.0, 9.0, 3.0],
                "rec": [1.5, 20.0, 9.5, 3.5],
                "val": [10.0, 20.0, 30.0, 40.0],
            }
        )
        rule = rule or asof_view.Transaction(recorded="rec")
        return asof_view.View(
            frame, "cid", rule, "ev", "events", permissive=permissive
        )

    @staticmethod
    def asked(cutoff, key=1):
        return pandas.DataFrame(
            {
                "cid": [key],
                asof_view.TARGET_COLUMN: [0],
                asof_view.CUTOFF_COLUMN: [cutoff],
            }
        )

    def test_late_arrival_is_excluded_by_recorded_time(self):
        # Enforces docs/ARCHITECTURE.md:109.
        seen = self.small_view().visible(self.asked(10.0))
        # event 5.0 is before the cutoff but was recorded at 20.0
        assert seen["val"].tolist() == [10.0, 30.0]

    def test_event_delay_mode_uses_the_declared_delay(self):
        rule = asof_view.Delay(delay=2.0)
        seen = self.small_view(rule).visible(self.asked(10.0))
        assert seen["val"].tolist() == [10.0, 20.0]  # 9.0 + 2.0 > 10
        assert self.small_view(rule).tier is qualification.Tier.UNVERIFIED

    def test_non_versioned_table_is_refused_unless_permissive(self):
        rule = asof_view.Unversioned()
        frame = pandas.DataFrame({"cid": [1], "segment": ["gold"]})
        view = asof_view.View(frame, "cid", rule, name="dim")
        with pytest.raises(asof_view.HistoryError):
            view.visible(self.asked(10.0))
        open_view = asof_view.View(
            frame, "cid", rule, name="dim", permissive=True
        )
        assert open_view.visible(self.asked(10.0))["segment"].tolist() == [
            "gold"
        ]
        assert open_view.tier is qualification.Tier.UNVERIFIED

    def test_time_rule_validation_and_tiers(self):
        with pytest.raises(ValueError):
            asof_view.Transaction()
        with pytest.raises(ValueError):
            asof_view.Delay()
        with pytest.raises(ValueError):
            asof_view.Timing.build(mode="nope")
        with pytest.raises(ValueError):
            asof_view.Delay(delay=-1.0)
        good = provenance.Reconstruction(rows=100, mismatched=0, tolerance=0.01)
        bad = provenance.Reconstruction(rows=100, mismatched=50, tolerance=0.01)
        assert (
            asof_view.Transaction(recorded="rec", check=good).tier()
            is qualification.Tier.CONFIRMED
        )
        assert (
            asof_view.Transaction(recorded="rec", check=bad).tier()
            is qualification.Tier.UNVERIFIED
        )
        assert (
            asof_view.Delay(delay=1.0, check=good).tier()
            is qualification.Tier.UNVERIFIED
        )

    def test_reserved_and_missing_columns_are_rejected(self):
        frame = pandas.DataFrame({"cid": [1], "ev": [1.0], "event_days": [3]})
        with pytest.raises(ValueError):
            asof_view.View(
                frame,
                "cid",
                asof_view.Delay(delay=0),
                "ev",
            )
        with pytest.raises(ValueError):
            asof_view.View(
                pandas.DataFrame({"cid": [1]}),
                "cid",
                asof_view.Delay(delay=0),
                "ev",
            )

    def test_datetime_columns_become_days_and_null_keys_never_match(self):
        frame = pandas.DataFrame(
            {
                "cid": [1, None],
                "ev": pandas.to_datetime(
                    ["2024-01-01", "2024-01-02"], utc=True
                ),
            }
        )
        view = asof_view.View(
            frame,
            "cid",
            asof_view.Delay(delay=0.0),
            "ev",
        )
        seen = view.visible(self.asked(20_000.0, key=1))
        assert len(seen) == 1
        assert seen[asof_view.EVENT_COLUMN].iloc[0] == pytest.approx(19_723.0)
        assert asof_view.Times(values=pandas.Series(["2024-01-01"])).days()[
            0
        ] == pytest.approx(19_723.0)

    def test_iso_times_of_mixed_precision_in_one_column_are_read(self):
        # Northwind's Orders.OrderDate holds both forms in one column.
        mixed = pandas.Series(["2016-07-04", "2023-08-29 09:23:46", None])
        days = asof_view.Times(values=mixed).days()
        assert days[0] == 16_986.0
        assert days[1] == pytest.approx(
            19_598.0 + (9 * 3600 + 23 * 60 + 46) / 86_400
        )
        assert numpy.isnan(days[2])

    def test_scope_boundaries_match_the_reference_on_a_small_table(self):
        source = grammar.Source(view=self.small_view(), anchor="cid")
        targets = pandas.DataFrame({"cid": [1], "moment": [11.0]})
        spec = grammar.Feature(
            name="f", source=0, primitive="sum", value="val", window=None
        )
        got = spec.evaluate(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[source],
                nests=[],
                lag=1.0,
            )
        )
        assert got.tolist() == [40.0]  # cutoff 10: values 10 and 30

    @pytest.mark.parametrize("seed", range(150))
    def test_differential_against_the_naive_reference(self, seed):
        assert ingest_checks.differential_equal(seed), seed

    @pytest.mark.parametrize("seed", range(150))
    def test_metamorphic_rewriting_unknown_rows_changes_nothing(self, seed):
        assert ingest_checks.metamorphic_unchanged(seed), seed

    def test_late_arrival_worlds_leak_for_the_baseline_and_not_for_the_view(
        self,
    ):
        results = [ingest_checks.late_leaks(seed) for seed in range(40)]
        assert all(r.view == 0 for r in results)
        assert sum(r.baseline > 0 for r in results) >= 35

    def test_synthesis_declares_family_size_and_drops_with_reasons(self):
        rng = numpy.random.default_rng(0)
        targets = pandas.DataFrame(
            {"cid": numpy.arange(30), "moment": numpy.full(30, 80.0)}
        )
        events = pandas.DataFrame(
            {
                "cid": rng.integers(0, 30, 400),
                "ev": rng.uniform(0, 100, 400),
                "amt": rng.normal(size=400),
                "flat": numpy.ones(400),
            }
        )
        view = asof_view.View(
            events,
            "cid",
            asof_view.Delay(delay=0.0),
            "ev",
            "events",
        )
        found = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[grammar.Source(view=view, anchor="cid")],
            )
        )
        reasons = {m["dropped"] for m in found.manifest if not m["kept"]}
        assert "constant" in reasons
        assert any(r.startswith("duplicate of") for r in reasons)
        assert found.family == found.frame.shape[1]
        assert found.family == len(found.kept())
        capped = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[grammar.Source(view=view, anchor="cid")],
            ),
            cap=5,
        )
        assert sum(m["dropped"] == "cap" for m in capped.manifest) == (
            len(capped.manifest) - 5
        )
        assert capped.family <= 5

    def test_mutable_dimension_is_excluded_by_default_and_unverified_when_opened(
        self,
    ):
        targets = pandas.DataFrame(
            {"cid": [1, 2, 3], "moment": [10.0, 10.0, 10.0]}
        )
        dim = pandas.DataFrame({"cid": [1, 2, 3], "segment": ["a", "b", "a"]})
        rule = asof_view.Unversioned()
        closed = asof_view.View(dim, "cid", rule, name="dim")
        out = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[
                    grammar.Source(
                        view=closed, anchor="cid", role=grammar.PARENT
                    )
                ],
            )
        )
        assert out.family == 0
        assert out.manifest[0]["dropped"].startswith("no as-of rule")
        opened = asof_view.View(dim, "cid", rule, name="dim", permissive=True)
        sources = [
            grammar.Source(view=opened, anchor="cid", role=grammar.PARENT)
        ]
        permissive = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets, moment="moment", sources=sources
            )
        )
        assert permissive.manifest[0]["tier"] == "unverified"
        assert permissive.family == 1
        strict = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets, moment="moment", sources=sources
            ),
            strict=True,
        )
        assert strict.family == 0
        assert strict.manifest[0]["dropped"] == "unverified (strict)"
        table = permissive.lineage(0.0, [opened])
        assert table.fields[0].tier() is qualification.Tier.UNVERIFIED

    @staticmethod
    def attested_rule(kind=asof_view.EVENT_DELAY):
        note = provenance.Attestation(
            attestor="A. Owner",
            role="data owner",
            statement="recorded within 2 days",
            evidence="ticket 1",
            date="2024-01-01",
            scope="scope",
            expires="2099-01-01",
        )
        if kind == asof_view.EVENT_DELAY:
            return asof_view.Timing.build(
                mode=kind, delay=2.0, attestation=note
            )
        return asof_view.Timing.build(
            mode=kind,
            recorded="rec",
            delay=2.0,
            attestation=note,
            check=provenance.Reconstruction(
                rows=100, mismatched=0, tolerance=0.01
            ),
        )

    def test_feature_tier_is_the_weakest_source_tier(self):
        # Enforces docs/ARCHITECTURE.md:112.
        targets = pandas.DataFrame(
            {"cid": [1, 2, 1], "moment": [10.0, 10.0, 2.0]}
        )
        strong = self.small_view(self.attested_rule(asof_view.TRANSACTION))
        weak = asof_view.View(
            pandas.DataFrame(
                {"cid": [1, 2], "ev": [1.0, 1.0], "x": [1.0, 2.0]}
            ),
            "cid",
            asof_view.Delay(delay=0.0),
            "ev",
            "weak",
        )
        out = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[
                    grammar.Source(view=strong, anchor="cid"),
                    grammar.Source(view=weak, anchor="cid"),
                ],
            )
        )
        tiers = {m["tables"][0]: m["tier"] for m in out.kept()}
        assert tiers["events"] == "confirmed"
        assert tiers["weak"] == "unverified"
        table = out.lineage(0.0, [strong, weak])
        by_name = table.tiers()
        kept_strong = [
            m["name"] for m in out.kept() if m["tables"] == ["events"]
        ]
        assert by_name[kept_strong[0]] is qualification.Tier.CONFIRMED
        attested = self.small_view(self.attested_rule())
        solo = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[grammar.Source(view=attested, anchor="cid")],
            )
        )
        solo_table = solo.lineage(1.0, [attested])
        assert set(solo_table.tiers().values()) == {qualification.Tier.ATTESTED}
        assert solo_table.fields[0].lead.seconds == 86_400.0

    def test_nested_features_are_depth_two_and_registered(self):
        schema = ingest_checks.random_schema(11)
        source, items = ingest_checks.views(schema)
        nest = grammar.Nest(mid=source, leaf=items, link="oid")
        out = selection.Selection.synthesize(
            evaluation.Context(
                targets=schema.targets,
                moment="moment",
                sources=[source],
                nests=[nest],
                lag=schema.lag,
            )
        )
        assert any(m["kind"] == "nested" for m in out.manifest)

    def test_multiplicity_matches_registered_hypotheses_and_mismatch_fails(
        self,
    ):
        targets = pandas.DataFrame(
            {"cid": numpy.arange(5), "moment": numpy.full(5, 50.0)}
        )
        rng = numpy.random.default_rng(1)
        events = pandas.DataFrame(
            {
                "cid": rng.integers(0, 5, 60),
                "ev": rng.uniform(0, 40, 60),
                "amt": rng.normal(size=60),
            }
        )
        view = asof_view.View(
            events,
            "cid",
            asof_view.Delay(delay=0.0),
            "ev",
            "events",
        )
        out = selection.Selection.synthesize(
            evaluation.Context(
                targets=targets,
                moment="moment",
                sources=[grammar.Source(view=view, anchor="cid")],
            )
        )
        ledger = scmle.assurance.ledger.ledger.Ledger.create(
            None,
            charter_hash="0" * 64,
            config=online_fdr.Settings(
                rule="lord++", alpha=fractions.Fraction(1, 20)
            ),
            alpha=fractions.Fraction(1, 20),
            seed=0,
        )
        registered = out.enlist(ledger)
        assert len(registered) == out.family
        short = selection.Selection(
            frame=out.frame, manifest=out.manifest, family=out.family + 1
        )
        with pytest.raises(selection.MultiplicityError):
            selection.Selection.plurality(short.family, ledger)

    @staticmethod
    def imported_modules(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                names.add(base)
                names.update(f"{base}.{a.name}" for a in node.names)
        return names

    def test_synthesize_has_no_raw_read_path(self):
        # Enforces docs/ARCHITECTURE.md:109.
        files = sorted(
            (ROOT / "scmle/assurance/ingest/synthesize").glob("*.py")
        )
        assert files
        names = set().union(*(self.imported_modules(path) for path in files))
        forbidden = (
            "scmle.data.readers",
            "scmle.assurance.ingest.profile",
            "sqlite3",
        )
        assert not [n for n in names if n.startswith(forbidden)]
        source = "\n".join(path.read_text() for path in files)
        assert "read_csv" not in source and "read_sql" not in source
        assert "scmle.data.readers" in "\n".join(
            self.imported_modules(ROOT / "scmle/assurance/ingest/profile.py")
        )

    def test_today_default_does_not_change_tier_of_unexpired_attestation(self):
        rule = self.attested_rule()
        assert (
            rule.tier(datetime.date(2025, 1, 1)) is qualification.Tier.ATTESTED
        )
        assert (
            rule.tier(datetime.date(2100, 1, 1))
            is qualification.Tier.UNVERIFIED
        )

    def test_evidence_and_expressions_are_stated_exactly(self):
        view = self.small_view()
        assert view.evidence() == {
            "table": "events",
            "mode": "transaction",
            "known_column": "rec",
            "delta_rec_days": None,
            "tier": "unverified",
        }
        aggregate = grammar.Feature(
            name="f", source=0, primitive="sum", value="val", window=7.0
        )
        assert aggregate.expression() == "sum(val) over 7d"
        free = grammar.Feature(
            name="f", source=0, primitive="count", value=None, window=None
        )
        assert free.expression() == "count(*) over all"
        nested = grammar.Nested(
            name="f",
            source=0,
            primitive="mean",
            value="q",
            window=30.0,
            nest=0,
            inner="sum",
        )
        assert nested.expression() == "mean(per-row sum(q) in 30d)"
        assert grammar.Feature.caption(None) == "all"
        assert grammar.Feature.caption(90.0) == "90d"

    def test_weakest_tier_and_unknown_inputs(self):
        tiers = [qualification.Tier.CONFIRMED, qualification.Tier.ATTESTED]
        assert asof_view.Timing.weakest(tiers) is qualification.Tier.ATTESTED
        assert asof_view.Timing.weakest([]) is qualification.Tier.UNVERIFIED
        with pytest.raises(ValueError):
            grammar.Source(view=self.small_view(), anchor="cid", role="sibling")
        with pytest.raises(ValueError):
            selection.Selection.synthesize(
                evaluation.Context(
                    targets=pandas.DataFrame({"cid": [1], "moment": [1.0]}),
                    moment="moment",
                    sources=[
                        grammar.Source(view=self.small_view(), anchor="cid")
                    ],
                    lag=-1.0,
                )
            )
        with pytest.raises(ValueError):
            evaluation.Primitive.named("median").fold(
                self.small_view().reader(), "val", None, 1
            )
