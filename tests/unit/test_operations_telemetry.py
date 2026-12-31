"""Metrics, logs, windowed signals, webhooks, classifier, cost."""

import json
import pathlib

import pytest

from scmle.contracts import observability
from scmle.operations import classify
from scmle.operations import cost
from scmle.operations import logs
from scmle.operations import metrics
from scmle.operations import notify
from scmle.operations import respond
from scmle.operations import signals
from scmle.security import audit
from tests import support_ops

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "ops"
STAMP = "2026-11-05T10:00:00+00:00"


# ---- webhooks ----------------------------------------------------------


NOTE = {"severity": "critical", "summary": "down", "incident_id": "inc-1"}


class OperationsTelemetry:
    """Fixtures and helpers the operations telemetry tests share."""

    # ---- classifier --------------------------------------------------------

    @staticmethod
    def window(**breach):
        """Signals where the named ones are breached and the rest are fine."""
        rows = []
        for name, category, threshold, direction in [
            ("server_error_rate", signals.Category.INFRASTRUCTURE, 0.05, "max"),
            ("availability", signals.Category.INFRASTRUCTURE, 0.99, "min"),
            (
                "latency_p95_seconds",
                signals.Category.INFRASTRUCTURE,
                1.0,
                "max",
            ),
            (
                "invalid_request_rate",
                signals.Category.DATA_QUALITY,
                0.05,
                "max",
            ),
            (
                "feature_missing_increase",
                signals.Category.DATA_QUALITY,
                0.05,
                "max",
            ),
            ("unseen_category_rate", signals.Category.DATA_QUALITY, 0.2, "max"),
            ("feature_psi_max", signals.Category.DATA_QUALITY, 0.25, "max"),
            ("windowed_loss", signals.Category.MODEL_PERFORMANCE, 0.15, "max"),
        ]:
            state = breach.get(name, "ok")
            status = {
                "ok": signals.Status.OK,
                "breach": signals.Status.BREACHED,
                "unseen": signals.Status.INSUFFICIENT_DATA,
            }[state]
            value = (
                None
                if state == "unseen"
                else (threshold * 2 if state == "breach" else threshold / 2)
            )
            rows.append(
                signals.Signal(
                    name=name,
                    category=category,
                    status=status,
                    value=value,
                    threshold=threshold,
                    direction=direction,
                    samples=100,
                )
            )
        return rows


# ---- cost --------------------------------------------------------------


RATES = cost.Rates(
    vcpu_second=0.000024,
    gib_second=0.0000025,
    per_thousand_requests=0.40,
    per_gb_egress=0.12,
    source="declared in test",
)


class TestOperationsTelemetry:
    """The operations telemetry tests."""

    @staticmethod
    def fixture(name):
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    # ---- metrics -----------------------------------------------------------

    @staticmethod
    def make_service():
        registry = metrics.Registry()
        return registry, metrics.Instrumentation(
            registry, "v1", "sha256:" + "a" * 64
        )

    def test_counts_error_rates_availability_and_latency_are_kept_apart(self):
        registry, service = self.make_service()
        for status in [200] * 90 + [422] * 4 + [429] * 2 + [500] * 3 + [503]:
            service.tally("/predict", status, 0.05)
        summary = service.summary()
        assert summary["requests"] == 100
        assert summary["server_error_rate"] == pytest.approx(0.04)
        assert summary["client_error_rate"] == pytest.approx(0.04)
        assert summary["availability"] == pytest.approx(0.94)
        assert summary["latency_p95_seconds"] <= 0.1
        assert registry.total(service.REQUESTS, status="500") == 3

    def test_a_service_with_no_requests_reports_none_not_perfect(self):
        ignored, service = self.make_service()
        summary = service.summary()
        assert summary["availability"] is None and summary["requests"] == 0

    def test_the_quantile_estimate_follows_the_buckets(self):
        registry = metrics.Registry(buckets=(0.1, 1.0, 10.0))
        for value in [0.05] * 50 + [0.5] * 40 + [5.0] * 10:
            registry.observe("t", value)
        hist = registry.histogram("t")
        assert 0.1 <= hist.quantile(0.7) <= 1.0
        assert 1.0 < hist.quantile(0.99) <= 10.0
        assert metrics.Registry().histogram("t") is None

    def test_the_text_exposition_is_valid_prometheus(self):
        registry, service = self.make_service()
        service.tally("/predict", 200, 0.02)
        service.tally("/predict", 500, 0.3)
        service.poll()
        text = registry.render()
        assert text.endswith("\n")
        assert "# TYPE scmle_http_requests_total counter" in text
        assert (
            'scmle_http_requests_total{model_version="v1",route="/predict",'
            'status="500"} 1'
        ) in text
        assert 'le="+Inf"} 2' in text
        assert "scmle_http_request_duration_seconds_count" in text
        assert "scmle_process_resident_memory_peak_bytes" in text
        assert "artifact_digest=" in text
        for row in text.splitlines():
            if row and not row.startswith("#"):
                name_and_labels, value = row.rsplit(" ", 1)
                float(value.replace("+Inf", "inf"))
                assert name_and_labels[0].isalpha() or name_and_labels[0] == "_"

    def test_the_registry_refuses_bad_names_labels_and_values(self):
        registry = metrics.Registry()
        with pytest.raises(ValueError):
            registry.increment("1bad")
        with pytest.raises(ValueError):
            registry.increment("ok", {"__x": "y"})
        with pytest.raises(ValueError):
            registry.increment("ok", amount=-1)
        registry.increment("ok")
        with pytest.raises(ValueError):
            registry.set("ok", 1.0)
        with pytest.raises(ValueError):
            registry.observe("h", float("nan"))
        with pytest.raises(ValueError):
            metrics.Registry(buckets=(1.0, 0.5))
        registry.set("g", 1.0, {"a": 'x"\n\\y'})
        assert 'a="x\\"\\n\\\\y"' in registry.render()

    # ---- logs --------------------------------------------------------------

    def test_logs_carry_trace_version_and_digest_and_never_a_secret(self):
        lines = []
        log = logs.Journal(
            "serve", "v1", "sha256:" + "a" * 64, sink=lines.append
        )
        trace = logs.Trace.new()
        log.request(
            trace,
            "/predict",
            500,
            0.25,
            authorization="Bearer not-a-digest-zq",
            n=3,
        )
        record = json.loads(lines[0])
        assert record["trace_id"] == trace and record["level"] == "error"
        assert record["model_version"] == "v1"
        assert record["artifact_digest"].startswith("sha256:")
        assert record["duration_ms"] == 250.0
        assert record["authorization"] == logs.REDACTED
        assert "not-a-digest-zq" not in lines[0]
        nested = log.emit("info", "x", None, context={"api_key": "k", "ok": 1})
        assert nested["context"] == {"api_key": logs.REDACTED, "ok": 1}

    def test_logs_refuse_reserved_fields_and_unknown_levels(self, tmp_path):
        log = logs.Journal("s", "v", "d", path=tmp_path / "x.log")
        with pytest.raises(ValueError):
            log.emit("info", "m", model_version="other")
        with pytest.raises(ValueError):
            log.emit("loud", "m")
        log.emit("info", "written")
        assert (
            json.loads((tmp_path / "x.log").read_text())["message"] == "written"
        )
        with pytest.raises(ValueError):
            logs.Journal("s", "v", "d")

    def test_traceparent_round_trips_and_bad_headers_get_a_new_id(self):
        trace = logs.Trace.new()
        header = trace.header()
        assert logs.Trace.parse(header) == trace
        assert logs.Trace.propagate(header) == trace
        for bad in (None, "", "00-xyz", f"00-{'0' * 32}-{'1' * 16}-01"):
            assert logs.Trace.parse(bad) is None
            assert len(logs.Trace.propagate(bad)) == 32
        with pytest.raises(ValueError):
            logs.Trace("short").header()

    # ---- windowed signals --------------------------------------------------

    def test_healthy_traffic_and_data_breach_nothing(self):
        watch = support_ops.SupportOps.monitor()
        support_ops.SupportOps.healthy_traffic(watch)
        watch.sense(
            support_ops.START, support_ops.SupportOps.frame(300, seed=1)
        )
        watch.observe(support_ops.START, [0.0] * 90 + [1.0] * 10)
        rows = watch.evaluate(support_ops.START + 20)
        assert not [r for r in rows if r.breached], [r.encode() for r in rows]
        assert (
            classify.Classification.classify(rows).verdict
            is classify.Verdict.NONE
        )

    def test_too_little_data_is_reported_not_called_healthy(self):
        # Enforces docs/OPERATIONS.md:28.
        # Enforces website/src/learn/observability.html:14.
        watch = support_ops.SupportOps.monitor(minimum=50)
        support_ops.SupportOps.healthy_traffic(watch, count=10)
        rows = watch.evaluate(support_ops.START + 5)
        assert all(r.status is signals.Status.INSUFFICIENT_DATA for r in rows)
        assert (
            classify.Classification.classify(rows).verdict
            is classify.Verdict.INDETERMINATE
        )

    def test_old_events_leave_the_window(self):
        watch = support_ops.SupportOps.monitor(window=60.0)
        support_ops.SupportOps.healthy_traffic(watch, status=500, count=100)
        assert self.named(
            watch.evaluate(support_ops.START + 20), "server_error_rate"
        ).breached
        later = self.named(
            watch.evaluate(support_ops.START + 500), "server_error_rate"
        )
        assert later.status is signals.Status.INSUFFICIENT_DATA

    @staticmethod
    def named(rows, name):
        return support_ops.SupportOps.named(rows, name)

    def test_feature_quality_and_drift_are_each_detected(self):
        watch = support_ops.SupportOps.monitor()
        watch.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=2, shift=25.0),
        )
        rows = watch.evaluate(support_ops.START + 1)
        assert self.named(rows, "feature_psi_max").breached
        assert self.named(rows, "feature_psi_max").detail["worst"][0][0] in {
            "age",
            "balance",
        }
        watch = support_ops.SupportOps.monitor()
        watch.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=3, missing=0.4),
        )
        rows = watch.evaluate(support_ops.START + 1)
        assert self.named(rows, "feature_missing_increase").breached
        assert self.named(rows, "feature_missing_increase").detail[
            "features"
        ] == ["age"]
        watch = support_ops.SupportOps.monitor()
        watch.sense(
            support_ops.START,
            support_ops.SupportOps.frame(400, seed=4, unseen=0.5),
        )
        assert self.named(
            watch.evaluate(support_ops.START + 1), "unseen_category_rate"
        ).breached

    def test_a_feature_missing_from_the_batch_counts_as_missing(self):
        watch = support_ops.SupportOps.monitor()
        watch.sense(
            support_ops.START,
            support_ops.SupportOps.frame(300, seed=5).drop(columns=["balance"]),
        )
        row = self.named(
            watch.evaluate(support_ops.START + 1), "feature_missing_increase"
        )
        assert row.breached and "balance" in row.detail["features"]

    def test_delayed_label_loss_breaches_above_reference_plus_tolerance(self):
        watch = support_ops.SupportOps.monitor()
        watch.observe(support_ops.START, [1.0] * 40 + [0.0] * 60)
        row = self.named(watch.evaluate(support_ops.START + 1), "windowed_loss")
        assert row.breached and row.value == pytest.approx(0.4)
        assert row.threshold == pytest.approx(0.15)
        with pytest.raises(ValueError):
            watch.observe(support_ops.START, [1.5])
        assert list(signals.Monitor.misses([1, 0, 1], [1, 1, 1])) == [0, 1, 0]
        with pytest.raises(ValueError):
            signals.Monitor.misses([1], [1, 2])

    def test_sampling_keeps_a_share_and_is_deterministic(self):
        kept = []
        for ignored in range(2):
            watch = signals.Monitor(
                signals.Window(sampling=0.25, seed=7),
                profile=support_ops.SupportOps.profile(),
            )
            kept.append(
                watch.sense(
                    support_ops.START,
                    support_ops.SupportOps.frame(4000, seed=1),
                )
            )
        assert kept[0] == kept[1] and 800 < kept[0] < 1200
        with pytest.raises(ValueError):
            signals.Window(sampling=0.0)
        with pytest.raises(ValueError):
            signals.Window(window=0)

    def test_signals_become_metric_samples_for_export(self):
        watch = support_ops.SupportOps.monitor()
        support_ops.SupportOps.healthy_traffic(watch)
        samples = [
            row.sample(STAMP, {"model_version": "v1"})
            for row in watch.evaluate(support_ops.START + 20)
            if row.value is not None
        ]
        names = {s.name for s in samples}
        assert {
            "server_error_rate",
            "availability",
            "latency_p95_seconds",
        } <= names
        unit = {s.name: s.unit for s in samples}
        assert (
            unit["latency_p95_seconds"] == "s"
            and unit["availability"] == "ratio"
        )

    # ---- samples -----------------------------------------------------------

    @staticmethod
    def samples():
        return [
            observability.Sample(
                name="latency_p95_seconds",
                kind=observability.Indicator.LATENCY,
                value=0.35,
                unit="s",
                timestamp=STAMP,
                labels={"model_version": "v1"},
            ),
            observability.Sample(
                name="server_error_rate",
                kind=observability.Indicator.ERROR,
                value=0.02,
                unit="ratio",
                timestamp=STAMP,
                labels={"model_version": "v1"},
            ),
        ]

    @staticmethod
    def sender(script, kind="pager", attempts=3, **kwargs):
        seen = []
        waits = []

        def transport(request):
            seen.append(request)
            step = script[min(len(seen) - 1, len(script) - 1)]
            if isinstance(step, Exception):
                raise step
            return step

        made = notify.Sender(
            kind,
            "https://hooks.example.test/x",
            "shared-secret",
            transport,
            attempts=attempts,
            sleep=waits.append,
            clock=lambda: 1000.0,
            **kwargs,
        )
        return made, seen, waits

    def test_a_delivery_is_signed_and_the_receiver_can_verify_it(self):
        made, seen, waits = self.sender([202])
        result = made.send(NOTE)
        assert result.delivered and result.attempts == 1 and not waits
        request = seen[0]
        signature = notify.Signature("shared-secret")
        assert signature.verify(request.headers, request.body, 1000.0)
        assert not notify.Signature("other").verify(
            request.headers, request.body, 1000.0
        )
        assert not signature.verify(
            request.headers, request.body + b" ", 1000.0
        )
        assert not signature.verify(request.headers, request.body, 5000.0)
        assert not signature.verify({}, request.body, 1000.0)
        assert json.loads(request.body)["kind"] == "pager"
        assert "shared-secret" not in json.dumps(result.encode())

    def test_server_errors_and_timeouts_are_retried_with_one_idempotency_key(
        self,
    ):
        made, seen, waits = self.sender([503, TimeoutError("slow"), 200])
        result = made.send(NOTE)
        assert result.delivered and result.attempts == 3
        assert waits == [0.5, 1.0]
        keys = {r.headers[notify.IDEMPOTENCY_HEADER] for r in seen}
        assert keys == {result.idempotency}

    def test_client_errors_are_final_and_exhausted_retries_are_reported(self):
        made, ignored, ignored = self.sender([400])
        result = made.send(NOTE)
        assert (
            not result.delivered and result.attempts == 1 and result.code == 400
        )
        made, ignored, ignored = self.sender([500])
        result = made.send(NOTE)
        assert not result.delivered and result.attempts == 3
        assert "after 3 attempts" in result.reason
        made, ignored, ignored = self.sender([ConnectionError("down")])
        result = made.send(NOTE)
        assert not result.delivered and result.code is None
        made, ignored, ignored = self.sender([429, 200])
        assert made.send(NOTE).delivered

    def test_the_sender_rejects_bad_configuration_and_notifications(self):
        with pytest.raises(ValueError):
            notify.Sender("sms", "https://x", "k")
        with pytest.raises(ValueError):
            notify.Sender("pager", "https://x", "")
        with pytest.raises(ValueError):
            notify.Sender("pager", "https://x", "k", attempts=0)
        made, ignored, ignored = self.sender([200])
        with pytest.raises(ValueError):
            made.send({"severity": "apocalyptic"})
        with pytest.raises(ValueError):
            made.send({"severity": "info", "blob": "x" * 70000})
        plain = notify.Courier()
        with pytest.raises(ValueError):
            plain(
                notify.Request(
                    url="http://insecure.test", headers={}, body=b"{}"
                )
            )

    def test_routing_follows_severity_and_reports_a_missing_sender(self):
        pager, ignored, ignored = self.sender([200], "pager")
        ticket, ignored, ignored = self.sender([200], "ticket")
        both = notify.Notifier(pager, ticket)
        assert [d.kind for d in both.notify(NOTE)] == ["pager", "ticket"]
        warning = {**NOTE, "severity": "warning"}
        assert [d.kind for d in both.notify(warning)] == ["ticket"]
        assert both.notify({**NOTE, "severity": "info"}) == []
        missing = notify.Notifier(None, ticket).notify(NOTE)
        assert [d.delivered for d in missing] == [False, True]
        assert missing[0].reason == "no sender configured"

    def test_each_kind_of_fault_gets_its_own_verdict(self):
        infra = classify.Classification.classify(
            OperationsTelemetry.window(server_error_rate="breach")
        )
        assert infra.verdict is classify.Verdict.INFRASTRUCTURE
        assert infra.severity == "warning"
        outage = classify.Classification.classify(
            OperationsTelemetry.window(
                availability="breach", server_error_rate="breach"
            )
        )
        assert (
            outage.verdict is classify.Verdict.INFRASTRUCTURE
            and outage.severity == "critical"
        )
        data = classify.Classification.classify(
            OperationsTelemetry.window(feature_missing_increase="breach")
        )
        assert data.verdict is classify.Verdict.DATA_QUALITY
        model = classify.Classification.classify(
            OperationsTelemetry.window(windowed_loss="breach")
        )
        assert model.verdict is classify.Verdict.MODEL_PERFORMANCE
        assert "escalation" in model.response
        assert (
            classify.Classification.classify(
                OperationsTelemetry.window()
            ).verdict
            is classify.Verdict.NONE
        )

    def test_ambiguous_cases_are_mixed_not_guessed(self):
        drifted_and_worse = classify.Classification.classify(
            OperationsTelemetry.window(
                feature_psi_max="breach", windowed_loss="breach"
            )
        )
        assert drifted_and_worse.verdict is classify.Verdict.MIXED
        assert set(drifted_and_worse.breached) == {
            "feature_psi_max",
            "windowed_loss",
        }
        assert len(drifted_and_worse.categories) == 2
        errors_and_bad_inputs = classify.Classification.classify(
            OperationsTelemetry.window(
                server_error_rate="breach", invalid_request_rate="breach"
            )
        )
        assert errors_and_bad_inputs.verdict is classify.Verdict.MIXED
        assert errors_and_bad_inputs.severity == "critical"
        all_three = classify.Classification.classify(
            OperationsTelemetry.window(
                availability="breach",
                feature_missing_increase="breach",
                windowed_loss="breach",
            )
        )
        assert all_three.verdict is classify.Verdict.MIXED
        assert len(all_three.categories) == 3

    def test_caveats_say_what_a_verdict_does_not_establish(self):
        drift_only = classify.Classification.classify(
            OperationsTelemetry.window(
                feature_psi_max="breach", windowed_loss="unseen"
            )
        )
        assert drift_only.verdict is classify.Verdict.DATA_QUALITY
        assert any("drift is not harm" in c for c in drift_only.caveats)
        blind = classify.Classification.classify(
            OperationsTelemetry.window(
                windowed_loss="breach", feature_psi_max="unseen"
            )
        )
        assert blind.verdict is classify.Verdict.MODEL_PERFORMANCE
        assert any("data cause is not excluded" in c for c in blind.caveats)
        outage = classify.Classification.classify(
            OperationsTelemetry.window(
                server_error_rate="breach", windowed_loss="unseen"
            )
        )
        assert any(
            "model quality was not observed" in c for c in outage.caveats
        )
        clean = classify.Classification.classify(
            OperationsTelemetry.window(windowed_loss="breach")
        )
        assert not clean.caveats

    def test_nothing_judged_is_indeterminate_and_a_partial_view_is_not_healthy(
        self,
    ):
        all_unseen = classify.Classification.classify(
            [
                signals.Signal(
                    name="x",
                    category=signals.Category.INFRASTRUCTURE,
                    status=signals.Status.INSUFFICIENT_DATA,
                    value=None,
                    threshold=1.0,
                    direction="max",
                    samples=0,
                )
            ]
        )
        assert all_unseen.verdict is classify.Verdict.INDETERMINATE
        partial = classify.Classification.classify(
            OperationsTelemetry.window(windowed_loss="unseen")
        )
        assert partial.verdict is classify.Verdict.NONE
        assert partial.unobserved == ("windowed_loss",)

    def test_the_notification_carries_trace_version_and_digest(self):
        found = classify.Classification.classify(
            OperationsTelemetry.window(server_error_rate="breach")
        )
        body = found.notification(
            "inc-1", "v1", "sha256:" + "a" * 64, "t" * 32, STAMP
        )
        assert (
            body["verdict"] == "infrastructure" and body["trace_id"] == "t" * 32
        )
        assert body["model_version"] == "v1" and body["severity"] == "warning"
        assert (
            json.loads(json.dumps(found.encode()))["verdict"]
            == "infrastructure"
        )

    def test_cost_is_grouped_by_service_and_version_from_declared_rates(self):
        usages = [
            cost.Usage.allocate("serve", "v1", 1.0, 2.0, 3600, 100000, 1.5),
            cost.Usage.allocate("serve", "v2", 1.0, 2.0, 1800, 50000, 0.5),
            cost.Usage.allocate("serve", "v1", 1.0, 2.0, 3600),
            cost.Usage.allocate("batch", "v1", 4.0, 8.0, 600),
        ]
        out = RATES.report(usages)
        serve = out["services"]["serve"]
        assert set(serve["versions"]) == {"v1", "v2"}
        v1 = serve["versions"]["v1"]
        assert v1["compute"] == pytest.approx(2 * 3600 * 0.000024, abs=1e-6)
        assert v1["requests"] == pytest.approx(40.0)
        assert v1["egress"] == pytest.approx(0.18)
        assert serve["total"] == pytest.approx(
            sum(v["total"] for v in serve["versions"].values())
        )
        assert out["total"] == pytest.approx(
            sum(s["total"] for s in out["services"].values())
        )
        assert "Not a bill" in out["statement"] and out["rates"]["source"]

    def test_rates_and_usage_are_validated(self):
        with pytest.raises(ValueError):
            cost.Rates(vcpu_second=-1.0, gib_second=0.0, source="x")
        with pytest.raises(ValueError):
            cost.Rates(vcpu_second=1.0, gib_second=1.0, source="  ")
        with pytest.raises(ValueError):
            cost.Usage(
                service="s",
                version="v",
                vcpu_seconds=float("nan"),
                gib_seconds=0.0,
            )
        assert RATES.report([])["total"] == 0.0

    # ---- the desk: classify, notify, retain, audit -------------------------

    @staticmethod
    def make_desk(tmp_path, script=(200,)):
        pager, ignored, ignored = TestOperationsTelemetry.sender(
            list(script), "pager"
        )
        ticket, ignored, ignored = TestOperationsTelemetry.sender(
            list(script), "ticket"
        )
        log = audit.Log.open(tmp_path / "audit.jsonl")
        desk = respond.Desk(
            tmp_path / "ops",
            log,
            notify.Notifier(pager, ticket),
            "v1",
            "sha256:" + "a" * 64,
            clock=lambda: 2000.0,
        )
        return desk, log

    def test_a_breach_is_classified_notified_retained_and_audited(
        self, tmp_path
    ):
        desk, log = self.make_desk(tmp_path)
        result = desk.handle(OperationsTelemetry.window(availability="breach"))
        assert result.incident.startswith("inc-")
        assert result.classification.verdict is classify.Verdict.INFRASTRUCTURE
        assert [d.kind for d in result.deliveries] == ["pager", "ticket"]
        assert all(d.delivered for d in result.deliveries)
        kept = desk.retained()
        assert len(kept) == 1 and kept[0]["model_version"] == "v1"
        opened = log.rows("admin")[0]["body"]
        assert opened["action"] == "incident_opened"
        assert opened["incident_id"] == result.incident
        assert opened["telemetry_digest"] == result.digest
        desk.act(result.incident, "oncall-1", "acknowledged", "restarting")
        desk.act(result.incident, "oncall-1", "resolved", "rolled back")
        actions = [r["body"]["action"] for r in log.rows("admin")]
        assert actions == [
            "incident_opened",
            "incident_acknowledged",
            "incident_resolved",
        ]
        log.ledger.verify()

    def test_a_healthy_window_is_retained_but_opens_nothing(self, tmp_path):
        desk, log = self.make_desk(tmp_path)
        result = desk.handle(OperationsTelemetry.window())
        assert result.incident is None and not result.deliveries
        assert len(desk.retained()) == 1 and log.rows("admin") == []

    def test_a_failed_page_is_recorded_not_hidden(self, tmp_path):
        # Enforces docs/OPERATIONS.md:56.
        # Enforces website/src/learn/observability.html:25.
        desk, log = self.make_desk(tmp_path, script=(500,))
        result = desk.handle(OperationsTelemetry.window(availability="breach"))
        assert not any(d.delivered for d in result.deliveries)
        recorded = log.rows("admin")[0]["body"]["deliveries"]
        assert [d["delivered"] for d in recorded] == [False, False]

    def test_operator_actions_need_a_known_incident_and_a_known_action(
        self, tmp_path
    ):
        desk, ignored = self.make_desk(tmp_path)
        with pytest.raises(ValueError):
            desk.act("inc-nope", "oncall", "resolved", "x")
        result = desk.handle(OperationsTelemetry.window(availability="breach"))
        with pytest.raises(ValueError):
            desk.act(result.incident, "oncall", "ignored", "x")

    def test_retained_telemetry_can_expire(self, tmp_path):
        desk, ignored = self.make_desk(tmp_path)
        desk.handle(OperationsTelemetry.window())
        assert desk.expire(older_than=1000.0) == 0
        assert desk.expire(older_than=3000.0) == 1 and desk.retained() == []

    def test_a_notification_cannot_override_the_senders_kind(self):
        made, seen, ignored = self.sender([202], kind="pager")
        made.send({**NOTE, "kind": "ticket"})
        assert json.loads(seen[0].body)["kind"] == "pager"

    def test_verification_rejects_a_nan_timestamp_and_non_ascii_signatures(
        self,
    ):
        made, seen, ignored = self.sender([202])
        made.send(NOTE)
        request = seen[0]
        body = request.body
        nan_stamp = "nan"
        forged = {
            notify.TIMESTAMP_HEADER: nan_stamp,
            notify.SIGNATURE_HEADER: notify.Signature("shared-secret").sign(
                nan_stamp, body
            ),
        }
        assert not notify.Signature("shared-secret").verify(
            forged, body, 1000.0
        )
        garbled = {**request.headers, notify.SIGNATURE_HEADER: "sha256=é"}
        assert not notify.Signature("shared-secret").verify(
            garbled, body, 1000.0
        )

    def test_signing_with_an_empty_secret_is_refused(self):
        with pytest.raises(ValueError, match="secret"):
            notify.Signature("")
        with pytest.raises(ValueError, match="secret"):
            notify.Signature(b"")

    @pytest.mark.parametrize(
        ("direction", "value", "status"),
        [
            ("max", 0.5, signals.Status.OK),
            ("max", 0.6, signals.Status.BREACHED),
            ("min", 0.5, signals.Status.OK),
            ("min", 0.4, signals.Status.BREACHED),
            ("sideways", 9.0, signals.Status.OK),
        ],
    )
    def test_a_value_at_its_limit_is_ok_and_past_it_breaches(
        self, direction, value, status
    ):
        found = signals.Signal.judge(
            "probe",
            signals.Category.INFRASTRUCTURE,
            value,
            0.5,
            direction,
            10,
            5,
        )
        assert found.status is status
