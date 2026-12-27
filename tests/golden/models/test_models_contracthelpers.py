"""Characterisation of the census helpers of `scmle.contracts`.

Every function listed for `scmle.contracts` in `plan/census/models.json` is
called on fixed inputs, valid and invalid, and what it returns (or the
error it raises) is recorded. Functions are found through `Golden.locate`,
so the record stays valid when the refactor moves a function onto the
class named in the census.
"""

import datetime
import json
import pathlib

from scmle.contracts import artifacts
from scmle.contracts import evaluation
from scmle.contracts import modalities
from scmle.contracts import observability
from scmle.contracts import performance
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.contracts.tasks import config
from scmle.contracts.tasks import sections

FIXTURES = pathlib.Path(__file__).parents[2] / "fixtures" / "records"


class Records:
    """Reads stored record fixtures."""

    @staticmethod
    def stored(path):
        """A parsed record fixture below `tests/fixtures/records`."""
        return json.loads((FIXTURES / path).read_text(encoding="utf-8"))


class TestArtifacts:
    """Level tokens of `scmle.contracts.artifacts`."""

    def test_cloak(self, golden):
        levels = {"colour": {"red": 9, "blue": 2}, "size": {"s": 1, "l": 40}}
        cloak = artifacts.Cloak.derive(levels)
        golden.check(
            "contracts.artifacts.cloak",
            {
                "derive": cloak.key,
                "derive_empty": artifacts.Cloak.derive({}).key,
                "derive_reordered": artifacts.Cloak.derive(
                    {"size": {"l": 40, "s": 1}, "colour": {"blue": 2, "red": 9}}
                ).key,
                "token": cloak.token("blue"),
                "token_other": cloak.token("red"),
                "token_badkey": golden.attempt(
                    artifacts.Cloak(key="nothex").token, "x"
                ),
                "conceal": cloak.conceal(levels["colour"]),
                "conceal_floor": cloak.conceal({"a": 3, "b": 1}, floor=2),
            },
        )


class TestFields:
    """The text, number and JSON field checks spread over contracts."""

    @staticmethod
    def blanks(fields):
        """Checks each named text collection for a blank value, in order."""
        for name, values in fields:
            qualification.Field(name).blanks(values)

    def test_text(self, golden):
        found = {}
        exact = evaluation.parts.Canonical("field").exact
        found["scmle.contracts.evaluation.parts.sanitize"] = [
            golden.attempt(exact, value)
            for value in ("text", "  padded  ", "", "   ")
        ]
        # The four copies of the trimmed-text check are one method now.
        for module in ("evidence", "explanations", "lineage", "observability"):
            found[f"scmle.contracts.{module}.require"] = [
                golden.attempt(qualification.Field("field").require, value)
                for value in ("text", "  padded  ", "", "   ")
            ]
        golden.check("contracts.fields.text", found)

    def test_collections(self, golden):
        vet = evaluation.parts.Canonical("names").distinct
        confine = evaluation.parts.Canonical("share").fraction
        golden.check(
            "contracts.fields.collections",
            {
                "vet": [
                    golden.attempt(vet, values)
                    for values in (("a", "b"), ("a", "a"), ("a", " b"), ())
                ],
                "confine": [
                    golden.attempt(confine, value)
                    for value in (0.5, 0.0, 1.0, -0.1, 0.999)
                ],
                "blanks": [
                    golden.attempt(self.blanks, fields)
                    for fields in (
                        (("tags", ("a", "b")),),
                        (("tags", ("a", " ")), ("more", ("",))),
                        (),
                    )
                ],
                "tupled": [
                    golden.attempt(qualification.Field("items").tupled, value)
                    for value in ((), (1,), [1], "x")
                ],
            },
        )

    def test_numbers(self, golden):
        finite = qualification.Field("x").finite
        probability = qualification.Field("p").probability
        count = qualification.Field("n").count
        values = (1, 2.5, 0, -3, True, "1", None, float("nan"), float("inf"))
        golden.check(
            "contracts.fields.numbers",
            {
                "finite": [golden.attempt(finite, v) for v in values],
                "probability": [
                    golden.attempt(probability, v)
                    for v in (*values, 1.0, 1.5, -0.01)
                ],
                "count": [golden.attempt(count, v) for v in values],
                "count_minimum": [
                    golden.attempt(count, v, minimum=2) for v in (1, 2, 3)
                ],
            },
        )

    def test_json(self, golden):
        sanitise = qualification.Field("value").native
        normalise = golden.locate(
            "scmle.contracts.data.findings", "normalise", "Observation"
        )
        nested = {"a": [1, 2.5, None, True, "x"], "b": {"c": (1, 2)}}
        golden.check(
            "contracts.fields.json",
            {
                "sanitise": [
                    golden.attempt(sanitise, value)
                    for value in (
                        nested,
                        None,
                        3,
                        float("nan"),
                        {1: "x"},
                        {"a": {"b": object()}},
                        {"a": [1, float("inf")]},
                    )
                ],
                "sanitise_named": golden.attempt(
                    qualification.Field("spec").native, {"k": {2}}
                ),
                "normalise": [
                    golden.attempt(normalise, value)
                    for value in (nested, {"x": float("nan")})
                ],
                "normalise_list": golden.attempt(normalise, [1, 2], "evidence"),
            },
        )

    def test_instants(self, golden):
        validate = qualification.Field("at").instant
        parse = qualification.Field("at").moment
        values = (
            "2026-10-20T12:00:00+00:00",
            "2026-10-20T12:00:00",
            "2026-10-20",
            "not a date",
            "",
        )
        golden.check(
            "contracts.fields.instants",
            {
                "validate": [golden.attempt(validate, v) for v in values],
                "parse": [golden.attempt(parse, v) for v in values],
            },
        )


class TestFindings:
    """Finding validation of `scmle.contracts.data.findings`."""

    def test_vet(self, golden):
        vet = golden.locate("scmle.contracts.data.findings", "vet", "Finding")
        passport = Records.stored("contracts/passport.json")
        from scmle.contracts import data

        real = data.Passport.decode(passport).findings
        golden.check(
            "contracts.findings.vet",
            {
                "empty": golden.attempt(vet, ()),
                "real": golden.attempt(vet, tuple(real)),
                "foreign": golden.attempt(vet, ("x",)),
                "mixed": golden.attempt(vet, (*real, 1)),
            },
        )


class TestExplanations:
    """Explanation threshold check of `scmle.contracts.evaluation.parts`."""

    def test_qualify(self, golden):
        qualify = golden.locate(
            "scmle.contracts.evaluation.parts", "qualify", "Explanations"
        )
        golden.check(
            "contracts.parts.qualify",
            [
                golden.attempt(qualify, *args)
                for args in (
                    (0.5, "stability", True, "a model"),
                    (1.0, "fidelity", True, "a model"),
                    (1.5, "stability", True, "a model"),
                    (-0.1, "stability", False, "a model"),
                    (0.5, "fidelity", False, "explanations.enabled"),
                )
            ],
        )


class TestEvents:
    """The default timestamp of `scmle.contracts.events`."""

    def test_stamp(self, golden):
        stamp = golden.locate("scmle.contracts.events", "stamp", "Event")
        value = stamp()
        parsed = datetime.datetime.fromisoformat(value)
        golden.check(
            "contracts.events.stamp",
            {
                "type": type(value).__name__,
                "offset": parsed.utcoffset().total_seconds(),
                "fresh": abs(
                    (
                        datetime.datetime.now(datetime.UTC) - parsed
                    ).total_seconds()
                )
                < 60,
            },
        )


class TestModalities:
    """Modality identity helpers of `scmle.contracts.modalities`."""

    def test_identity(self, golden):
        module = "scmle.contracts.modalities"
        serialise = golden.locate(module, "serialise", "Bespoke")
        restore = golden.locate(module, "restore", "Bespoke")
        members = sorted(member.value for member in modalities.Modality)
        golden.check(
            "contracts.modalities.identity",
            {
                "members": members,
                "serialise": [
                    golden.attempt(serialise, value)
                    for value in (
                        *modalities.Modality,
                        modalities.Bespoke("sonar"),
                        "tabular",
                    )
                ],
                "restore": [
                    golden.attempt(restore, value)
                    for value in (
                        *members,
                        "extension:sonar",
                        "sonar",
                        "",
                        " ",
                        3,
                    )
                ],
            },
        )


class TestObservability:
    """Canonical policy text of `scmle.contracts.observability`."""

    def test_canonize(self, golden):
        policy = observability.Requirements(
            retention=30,
            signals=(
                observability.Indicator.ERROR,
                observability.Indicator.LATENCY,
            ),
            fields=("email", "phone"),
            thresholds={"latency_p95_ms": 250.0},
        )
        metric = observability.Sample(
            name="p95_latency",
            kind=observability.Indicator.LATENCY,
            value=12.5,
            unit="ms",
            timestamp="2026-10-20T12:00:00+00:00",
            labels={"model": "baseline", "a": "b"},
        )
        event = observability.Inference(
            request="req-1",
            run="run-1",
            model_fingerprint="model-sha",
            outcome="error",
            latency=20.0,
            timestamp="2026-10-20T12:00:00+00:00",
            category="schema",
            fields=("email",),
        )
        golden.check(
            "contracts.observability.canonize",
            {
                "empty": policy.canonize((), ()),
                "full": policy.canonize((metric,), (event,)),
                "sample": observability.Sample.decode(metric.encode()),
                "invalid": [
                    golden.attempt(
                        observability.Requirements,
                        retention=0,
                        signals=(observability.Indicator.ERROR,),
                        fields=(),
                        thresholds={},
                    ),
                    golden.attempt(
                        observability.Inference,
                        request="r",
                        run="r",
                        model_fingerprint="m",
                        outcome="error",
                        latency=1.0,
                        timestamp="2026-10-20T12:00:00+00:00",
                    ),
                ],
            },
        )


class TestPerformance:
    """Regression arithmetic of `scmle.contracts.performance`."""

    def test_rise(self, golden):
        rise = golden.locate("scmle.contracts.performance", "rise", "Drift")
        weigh = golden.locate(
            "scmle.contracts.performance", "weigh", "Drift"
        )
        fit = performance.Operation.FIT
        golden.check(
            "contracts.performance.rise",
            {
                "rise": [
                    rise(*pair)
                    for pair in (
                        (1.0, 1.5),
                        (2.0, 1.0),
                        (0.0, 0.0),
                        (0.0, -1.0),
                        (0.0, 3.0),
                        (3.0, 3.0),
                    )
                ],
                "weigh": [
                    golden.attempt(weigh, fit, reference, current)
                    for reference, current in (
                        ([1.0, 2.0, 3.0], 4.0),
                        ([1.0, None], 4.0),
                        ([1.0, 2.0], None),
                        ([], 1.0),
                        ([2.0, 2.0], 1.0),
                    )
                ],
                "operations": [
                    operation.value for operation in performance.Operation
                ],
            },
        )


class TestQualification:
    """Stored-record field check of `scmle.contracts.qualification`."""

    def test_require(self, golden):
        require = qualification.Stored(qualification.Check).require
        check = Records.stored("contracts/qualification_check.json")
        extra = {**check, "surplus": 1}
        short = {k: v for k, v in check.items() if k != "statistic"}
        current = qualification.Check.decode(check).encode()
        golden.check(
            "contracts.qualification.require",
            {
                "stored": golden.attempt(require, check),
                "current": golden.attempt(require, current),
                "extra": golden.attempt(require, extra),
                "short": golden.attempt(require, short),
            },
        )


class TestRecords:
    """Version steps of `scmle.contracts.records`."""

    STEP = records.Migration(renames={"old": "new"})

    def test_anchor(self, golden):
        anchor = golden.locate("scmle.contracts.records", "anchor", "Record")
        layout = json.loads(
            (FIXTURES / "v1" / "evaluation_policy.json").read_text("utf-8")
        )
        criteria = evaluation.Criteria.model_validate(layout)
        golden.check(
            "contracts.records.anchor",
            {
                "anchor": anchor(criteria),
                "same": anchor(criteria) == layout,
                "current": criteria.model_dump(mode="json"),
            },
        )

    @staticmethod
    def detected(layout, legacy=None):
        """The version `History.detect` reads, and what it leaves behind."""
        copy = dict(layout)
        found = records.History(name="Kind", legacy=legacy).detect(copy)
        return {"version": found, "rest": copy}

    def test_versions(self, golden):
        steps = (self.STEP, records.Migration(renames={"new": "newest"}))
        history = records.History(steps, "Kind")
        golden.check(
            "contracts.records.versions",
            {
                "detect": [
                    golden.attempt(self.detected, layout, legacy)
                    for layout, legacy in (
                        ({"a": 1}, None),
                        ({"schema_version": 2, "a": 1}, None),
                        ({"version": 3, "a": 1}, "version"),
                        ({"version": 3, "a": 1}, None),
                        ({"schema_version": "2"}, None),
                        ({"schema_version": True}, None),
                        ({"schema_version": 0}, None),
                    )
                ],
                "load": [
                    golden.attempt(history.load, raw)
                    for raw in (
                        {"old": 1, "keep": 2},
                        {"schema_version": 2, "new": 1},
                        {"schema_version": 3, "newest": 1},
                        {"schema_version": 4, "newest": 1},
                        {"old": 1, "new": 2},
                    )
                ],
                "load_legacy": golden.attempt(
                    records.History(steps, "Kind", "v").load,
                    {"v": 2, "new": 1},
                ),
                "upgrade": [
                    golden.attempt(history.upgrade, {"old": 1}, version)
                    for version in (1, 2, 3)
                ],
                "downgrade": [
                    golden.attempt(history.downgrade, {"newest": 1}, version)
                    for version in (1, 2, 3)
                ],
            },
        )

    def test_nesting(self, golden):
        folds = {"group": {"left": "l", "right": "r"}}
        grouped = records.Nested(groups=folds)
        step = records.Nested(
            {"name": "label"},
            parts={"child": self.STEP},
            groups=folds,
        )
        older = {
            "name": "n",
            "left": 1,
            "right": 2,
            "child": {"old": 3},
            "children": [{"old": 4}],
        }
        newer = step.upgrade(dict(older))
        listed = records.Nested({}, parts={"children": self.STEP})
        golden.check(
            "contracts.records.nesting",
            {
                "renames": dict(step.renames),
                "upgrade": newer,
                "downgrade": step.downgrade(dict(newer)),
                "list": listed.upgrade({"children": [{"old": 1}, "x"]}),
                "shift": [
                    records.Nested.shift(
                        value, lambda layout: {**layout, "moved": True}
                    )
                    for value in ({"a": 1}, [{"a": 1}, 2], (3,), "x", None)
                ],
                "gather": [
                    golden.attempt(grouped.gather, layout)
                    for layout in (
                        {"left": 1, "right": 2, "other": 3},
                        {"left": 1},
                        {"group": {}, "left": 1},
                    )
                ],
                "scatter": [
                    golden.attempt(grouped.scatter, layout)
                    for layout in (
                        {"group": {"l": 1, "r": 2}, "other": 3},
                        {"other": 3},
                        {"group": {"l": 1, "z": 9}},
                    )
                ],
                "migration_errors": [
                    golden.attempt(
                        records.Migration, renames={"a": "x", "b": "x"}
                    ),
                    golden.attempt(records.Migration, change=dict),
                    golden.attempt(self.STEP.upgrade, {"old": 1, "new": 2}),
                ],
            },
        )


class TestReliability:
    """Requirement checks and drills of `scmle.contracts.reliability`."""

    def test_plans(self, golden):
        module = "scmle.contracts.reliability"
        require = golden.locate(module, "require", "Plan")
        drills = golden.locate(module, "drills", "Plan")
        golden.check(
            "contracts.reliability.plans",
            {
                "require": [
                    golden.attempt(require, value)
                    for value in (
                        ("a", "b"),
                        (),
                        ("a", " "),
                        ("a", 1),
                        ("a", "a"),
                    )
                ],
                "drills": drills(),
            },
        )


class TestServing:
    """Request parsing and schema digests of `scmle.contracts.serving`."""

    def test_parse(self, golden):
        digest = golden.locate("scmle.contracts.serving", "digest", "Inquiry")
        parse = golden.locate("scmle.contracts.serving", "parse", "Inquiry")
        schema = {"columns": [{"name": "a", "type": "float"}], "version": 1}
        golden.check(
            "contracts.serving.parse",
            {
                "digest": digest(schema),
                "digest_reordered": digest(
                    {"version": 1, "columns": [{"type": "float", "name": "a"}]}
                ),
                "digest_empty": digest({}),
                "parse": [
                    golden.attempt(parse, payload, 2)
                    for payload in (
                        {"records": [{"a": 1}]},
                        {"records": [{"a": 1}], "schema_version": "1"},
                        {"records": [{"a": 1}], "expected_schema_digest": "x"},
                        [],
                        {"records": [{"a": 1}], "schema_version": "9"},
                        {"records": [{"a": 1}], "extra": 1},
                        {"records": {"a": 1}},
                        {"records": []},
                        {"records": [{}, {}, {}]},
                        {"records": [1]},
                        {"records": [{}], "expected_schema_digest": 3},
                    )
                ],
            },
        )


class TestSigning:
    """Key lookup and MACs of `scmle.contracts.signing`."""

    def test_keys(self, golden, tmp_path, monkeypatch):
        module = "scmle.contracts.signing"
        lookup = golden.locate(module, "lookup", "Signer")
        keying = golden.locate(module, "keying", "Signer")
        canonicalise = golden.locate(module, "canonicalise", "Signer")
        from scmle.contracts import signing

        direct, named = signing.SIGNING_KEY_ENV, signing.SIGNING_KEY_FILE_ENV
        monkeypatch.delenv(direct, raising=False)
        monkeypatch.delenv(named, raising=False)
        good = tmp_path / "key"
        good.write_text("  secret-from-file \n", encoding="utf-8")
        empty = tmp_path / "empty"
        empty.write_text("  \n", encoding="utf-8")
        payload = {"b": [1, 2], "a": {"z": None, "y": "é"}}
        golden.check(
            "contracts.signing.keys",
            {
                "names": [direct, named],
                "lookup": [
                    golden.attempt(lookup, environ)
                    for environ in (
                        {},
                        {direct: "k"},
                        {direct: ""},
                        {direct: "k", named: str(good)},
                        {named: str(good)},
                        {named: ""},
                        {named: str(empty)},
                        {named: str(tmp_path / "absent")},
                    )
                ],
                "keying": [
                    golden.attempt(keying, value)
                    for value in ("k", b"k", "", b"", None)
                ],
                "canonicalise": canonicalise(payload),
                "mac": [
                    golden.attempt(signing.Signer(key=key).mac, payload)
                    for key in ("k", b"k", "other", "")
                ],
            },
        )


class TestConfig:
    """Cross-field checks of `scmle.contracts.tasks.config`."""

    @staticmethod
    def base(**data):
        """A valid configuration with `data` merged into the data section."""
        return config.Config(data={"uri": "x.csv", "target": "y", **data})

    @staticmethod
    def amend(found, section=None, **fields):
        """A copy of `found` with fields changed and no validation run."""
        if section is None:
            return found.model_copy(update=fields)
        part = getattr(found, section).model_copy(update=fields)
        return found.model_copy(update={section: part})

    def test_vocabulary(self, golden):
        parts = golden.locate("scmle.contracts.tasks.config", "parts", "Config")
        renamed = golden.locate(
            "scmle.contracts.tasks.config", "renamed", "Config"
        )
        found = self.base()
        golden.check(
            "contracts.config.vocabulary",
            {
                "parts": parts(),
                "renamed": renamed(),
                "default": found.model_dump(mode="json"),
                "anchor": found.anchor(),
                "digest": found.digest(),
                "canonize": found.canonize(),
                "primary": found.primary,
                "brief": found.brief,
                "budgeted": found.budgeted(),
                "effective": found.effective(),
            },
        )

    def test_checks(self, golden):
        module = "scmle.contracts.tasks.config"
        names = {
            "validate": "partitioned",
            "ordered": "ordered",
            "streamed": "streamed",
            "targeted": "targeted",
            "exclusive": "exclusive",
        }
        calls = {
            label: golden.locate(module, name, "Config")
            for label, name in names.items()
        }
        base = self.base()
        amend = self.amend
        cases = {
            "valid": base,
            "group_without_column": amend(base, "validation", strategy="group"),
            "temporal_without_time": amend(
                base, "validation", strategy="temporal"
            ),
            "grouped_temporal": amend(
                amend(base, "data", time="t"),
                "validation",
                strategy="grouped_temporal",
            ),
            "horizon_not_rolling": amend(
                base, "validation", strategy="random", horizon=3
            ),
            "unseen_without_group": amend(
                base, "validation", entities="unseen"
            ),
            "delays_without_time": amend(base, "data", delays={"a": 2}),
            "delay_zero": amend(base, "data", delays={"a": 0}, time="t"),
            "stratified_regression": amend(
                amend(base, task="regression"),
                "validation",
                strategy="stratified",
            ),
            "survival_without_event": amend(base, task="survival"),
            "event_without_survival": amend(base, "data", event="e"),
            "ordinal_without_order": amend(base, task="ordinal"),
            "repeated_order": amend(
                amend(base, task="ordinal"), "data", order=["a", "a", "b"]
            ),
            "short_order": amend(
                amend(base, task="ordinal"), "data", order=["a", "b"]
            ),
            "memory_with_time": amend(base, "data", memory=10, time="t"),
            "stream_without_memory": amend(base, "data", training="stream"),
            "forecast_without_horizon": amend(base, task="forecast"),
            "horizon_not_forecast": amend(base, "data", horizon=2),
            "multilabel_without_targets": amend(base, task="multilabel"),
            "multilabel_short_targets": amend(
                amend(base, task="multilabel"), "data", targets=["y"]
            ),
            "multilabel_wrong_first": amend(
                amend(base, task="multilabel"), "data", targets=["z", "y"]
            ),
            "event_is_target": amend(base, "data", event="y"),
            "group_is_target": amend(base, "data", group="y"),
            "target_identifier": amend(base, "data", identifiers=["y"]),
            "target_excluded": amend(base, "data", excluded=["y"]),
            "monotonic_sign": amend(base, "data", monotonic={"a": 2}),
            "target_monotonic": amend(base, "data", monotonic={"y": 1}),
            "target_sensitive": amend(base, "data", sensitive=["y"]),
            "target_unavailable": amend(base, "data", unavailable=["y"]),
        }
        golden.check(
            "contracts.config.checks",
            {
                label: {
                    name: golden.attempt(call, found)
                    for name, call in calls.items()
                }
                for label, found in cases.items()
            },
        )

    def test_construction(self, golden):
        golden.check(
            "contracts.config.construction",
            {
                "forecast": golden.attempt(
                    self.base,
                    horizon=2,
                    time="t",
                    lags=[1],
                    windows=[3],
                    period=7,
                    calendar=["month"],
                ),
                "forecast_task": golden.attempt(
                    config.Config,
                    task="forecast",
                    data={
                        "uri": "x.csv",
                        "target": "y",
                        "horizon": 2,
                        "time": "t",
                        "lags": [1],
                        "windows": [3],
                    },
                ),
                "delays": golden.attempt(
                    config.Config,
                    data={
                        "uri": "x.csv",
                        "target": "y",
                        "time": "t",
                        "delays": {"a": 2},
                    },
                ),
                "invalid": golden.attempt(
                    config.Config,
                    data={"uri": "x.csv", "target": "y"},
                    validation={"strategy": "group"},
                ),
            },
        )


class TestGraph:
    """Feature node builders of `scmle.contracts.tasks.graph`."""

    def test_nodes(self, golden):
        module = "scmle.contracts.tasks.graph"
        horizons = config.Config.horizons
        derive = golden.locate(module, "derive", "Node")
        featurize = golden.locate(module, "featurize", "Node")
        golden.check(
            "contracts.graph.nodes",
            {
                "horizons": [horizons("sales", h) for h in (0, 1, 3)],
                "derive": derive("a__lag1", "lag", "a", k=1),
                "featurize_default": featurize({}, "sales"),
                "featurize_full": featurize(
                    {
                        "period": 12,
                        "lags": [1, 2],
                        "windows": [4],
                        "time": "when",
                        "calendar": ["month", "dayofweek"],
                    },
                    "sales",
                ),
                "featurize_period_listed": featurize(
                    {"period": 2, "lags": [1, 2]}, "v"
                ),
            },
        )


class TestSections:
    """Spelling helpers of `scmle.contracts.tasks.sections`."""

    def test_spelling(self, golden):
        vocabulary = {"old_name": "name", "split_rows": "split.rows"}
        words = sections.Vocabulary(words=vocabulary)
        excepted = sections.Vocabulary(
            words=vocabulary, exceptions={"split_rows": "rows"}
        )
        step = words.origin()
        older = {"old_name": 1, "split_rows": 2, "kept": 3}
        dataset = {"uri": "x.csv", "target": "y"}
        spelled = {
            name: golden.attempt(kind.normalize, raw)
            for name, kind, raw in (
                ("dataset", sections.Dataset, dataset),
                ("dataset_none", sections.Dataset, None),
                (
                    "dataset_model",
                    sections.Dataset,
                    sections.Dataset(**dataset),
                ),
            )
        }
        golden.check(
            "contracts.sections.spelling",
            {
                "keys": words.keys(),
                "keys_exceptions": excepted.keys(),
                "spell_renames": dict(step.renames),
                "spell_upgrade": step.upgrade(dict(older)),
                "spell_downgrade": step.downgrade(step.upgrade(dict(older))),
                "spell_fields": dict(excepted.spell().renames),
                "normalize": spelled,
                "vocabularies": {
                    name: {"vocabulary": kind.vocabulary}
                    for name, kind in sorted(
                        {
                            **config.Config.parts(),
                            "config": config.Config,
                        }.items()
                    )
                },
            },
        )
