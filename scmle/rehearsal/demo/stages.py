"""The demo's steps, each measured and recorded in the transcript."""

import dataclasses
import http
import json
import logging
import os
import pathlib
import shutil
import time
from typing import Any

import pandas

from scmle.artifacts import bundle
import scmle.artifacts.results
from scmle.deploy import packaging
from scmle.deploy import parity
from scmle.deploy import provenance
import scmle.governance.registry
from scmle.monitoring import monitor
from scmle.operations import lifecycle
from scmle.rehearsal.demo import client
from scmle.rehearsal.demo import fixture
from scmle.rehearsal.demo import journal
from scmle.serving import server

logger = logging.getLogger(__name__)

# Seconds `tamper` waits for a damaged copy to report the failed phase.
TAMPER_SECONDS = 30
# Rows of `fresh.csv` sent online by `compare` and by the rollback drill.
COMPARED_ROWS = 60
DRILLED_ROWS = 40


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rehearsal:
    """The demo's steps that need no started service, in one transcript.

    Attributes:
        workdir: Working directory; created as needed.
        data: Directory holding the demo datasets.
        transcript: Where each step is recorded.
    """

    workdir: pathlib.Path
    data: pathlib.Path = fixture.DATA_DIRECTORY
    transcript: journal.Transcript = dataclasses.field(
        default_factory=journal.Transcript
    )

    def prepare(self) -> dict[str, pathlib.Path]:
        """Trains, evaluates, registers and packages.

        Writes `evaluation.json` and a model registry into the working
        directory, registers the good and the bad model, promotes the good
        one, and exports the good model and the golden reference model as
        service folders. `data` holds `train.csv` and `bad_release_train.csv`.

        Returns:
            A dict with the paths `service` and `golden_service`.
        """
        self.workdir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        published = fixture.Fixture()
        good = published.train("good", self.data / "train.csv")
        bad = published.train("bad", self.data / "bad_release_train.csv")
        evaluation = {
            "good": good.evaluation["metrics"],
            "bad_release": bad.evaluation["metrics"],
        }
        (self.workdir / "evaluation.json").write_text(
            json.dumps(evaluation, indent=2, sort_keys=True),
            encoding="utf-8",
            newline="\n",
        )
        self.transcript.record(
            "train and evaluate",
            started,
            ok=all(
                metrics["roc_auc"] > fixture.MINIMUM_ROC_AUC
                for metrics in evaluation.values()
            ),
            test_metrics=evaluation,
        )
        return self.package(good, bad)

    def package(
        self,
        good: scmle.artifacts.results.Run,
        bad: scmle.artifacts.results.Run,
    ) -> dict[str, pathlib.Path]:
        """Registers both models, promotes the good one and packages services.

        Args:
            good: The run of the good model.
            bad: The run of the bad release.

        Returns:
            A dict with the paths `service` and `golden_service`.
        """
        started = time.monotonic()
        registry = scmle.governance.registry.Registry(self.workdir / "registry")
        records = []
        for label, result in (("v1 good", good), ("v2 bad release", bad)):
            exported = result.bundle.save(
                self.workdir / f"export-{label[:2]}", fixture.DEMO_SIGNING_KEY
            )
            records.append(
                registry.register(
                    fixture.MODEL,
                    exported,
                    metrics=result.evaluation["metrics"],
                    run_id=result.identifier,
                    signing_key=fixture.DEMO_SIGNING_KEY,
                )
            )
        registry.promote(
            fixture.MODEL,
            records[0].version,
            approval=fixture.Fixture().sanction(
                records[0], "initial release", "evaluation.json"
            ),
            signing_key=fixture.DEMO_SIGNING_KEY,
        )
        service = packaging.Service.scaffold(
            good.bundle,
            self.workdir / "service",
            key=fixture.DEMO_SIGNING_KEY,
        )
        golden = parity.Goldens.load(fixture.GOLDEN_DIRECTORY)
        reference = packaging.Service.scaffold(
            parity.Model(spec=golden.spec).handwrite(),
            self.workdir / "golden-service",
            key=fixture.DEMO_SIGNING_KEY,
        )
        self.transcript.record(
            "register and package",
            started,
            ok=(service / "provenance.json").exists(),
            versions=[record.version for record in records],
            champion=registry.resolve(fixture.MODEL).version,
            bundle_digest=provenance.Digest.directory(service / "model"),
            files=sorted(p.name for p in service.iterdir()),
        )
        return {"service": service, "golden_service": reference}

    def compare(
        self, endpoint: client.Endpoint, model: pathlib.Path
    ) -> dict[str, Any]:
        """Compares online, batch and golden predictions with the bundle.

        The batch output is written into the working directory.

        Args:
            endpoint: The running service.
            model: Directory of the model bundle the service serves.

        Returns:
            A dict with whether the online and batch predictions match the
            bundle, the largest probability difference, the artifact digests
            seen in the response and in the batch manifest, and whether they
            are the same.
        """
        fresh = self.data / "fresh.csv"
        frame = pandas.read_csv(fresh).drop(columns=[fixture.TARGET])
        head = frame.head(COMPARED_ROWS)
        direct = bundle.Bundle.load(model, signing_key=fixture.DEMO_SIGNING_KEY)
        status, body = endpoint.post(
            "/predict", {"records": head.to_dict("records")}
        )
        online = (
            status == http.HTTPStatus.OK
            and body["predictions"] == direct.predict(head).tolist()
        )
        worst = 0.0
        if status == http.HTTPStatus.OK:
            served = pandas.DataFrame(body["probabilities"]).to_numpy()
            worst = float(abs(direct.predict_proba(head) - served).max())
        scored = self.workdir / "batch-predictions.csv"
        server.Batcher(direct).score(fresh, scored)
        batch = (
            pandas.read_csv(scored)["prediction"].tolist()
            == direct.predict(frame).tolist()
        )
        manifest = json.loads(
            (self.workdir / "batch-predictions.csv.manifest.json").read_text(
                encoding="utf-8"
            )
        )
        return {
            "online_matches_bundle": online,
            "max_probability_difference": worst,
            "batch_matches_bundle": batch,
            "digest_in_response": body.get("artifact_digest"),
            "digest_in_batch_manifest": manifest["artifact_digest"],
            "same_digest": body.get("artifact_digest")
            == manifest["artifact_digest"],
        }

    def rollback(self) -> dict[str, Any]:
        """Promotes the bad release, monitors it, rolls back, serves the result.

        The lifecycle manager loads registered bundles with the key from the
        environment, so the demo key is set for the duration of the drill
        only.

        Returns:
            The findings of `drill`.
        """
        previous = os.environ.get("SCMLE_SIGNING_KEY")
        os.environ["SCMLE_SIGNING_KEY"] = fixture.DEMO_SIGNING_KEY
        try:
            return self.drill()
        finally:
            if previous is None:
                os.environ.pop("SCMLE_SIGNING_KEY", None)
            else:
                os.environ["SCMLE_SIGNING_KEY"] = previous

    def drill(self) -> dict[str, Any]:
        """Runs the drill itself: promote, monitor, roll back, serve.

        Reads the registry `prepare` wrote and `fresh.csv` from `data`.

        Returns:
            A dict with the champion version before and after rollback, the
            monitor's recommendation and reasons, whether the rollback
            happened and which version was restored, whether the restored
            model serves the same predictions as the original, whether the
            audit log has the rollback check, and the bad release's metrics
            on the fresh data.
        """
        logger.info("running the rollback drill")
        published = fixture.Fixture()
        registry = scmle.governance.registry.Registry(self.workdir / "registry")
        manager = lifecycle.Maintainer(
            registry, fixture.MODEL, str(self.workdir / "work")
        )
        fresh = pandas.read_csv(self.data / "fresh.csv")
        good, bad = registry.versions(fixture.MODEL)[:2]
        registry.promote(
            fixture.MODEL,
            bad.version,
            approval=published.sanction(bad, "bad release (drill)", "drill"),
            signing_key=fixture.DEMO_SIGNING_KEY,
        )
        before = registry.resolve(fixture.MODEL).version
        features = fresh.drop(columns=[fixture.TARGET])
        report = monitor.Watcher(
            registry.load(fixture.MODEL, signing_key=fixture.DEMO_SIGNING_KEY)
        ).assess(features, fresh[fixture.TARGET])
        outcome = manager.revertible(
            fresh,
            fixture.TARGET,
            approval=published.sanction(
                good, "rollback to v1 (drill)", "drill"
            ),
            signing_key=fixture.DEMO_SIGNING_KEY,
        )
        restored = registry.load(
            fixture.MODEL, signing_key=fixture.DEMO_SIGNING_KEY
        )
        original = bundle.Bundle.load(
            self.workdir / "export-v1", signing_key=fixture.DEMO_SIGNING_KEY
        )
        head = features.head(DRILLED_ROWS)
        adapter = server.Service(restored)
        adapter.start()
        try:
            status, body = client.Endpoint(base=adapter.address).post(
                "/predict", {"records": head.to_dict("records")}
            )
        finally:
            adapter.stop()
        audit = [
            json.loads(line)["action"]
            for line in (registry.root / scmle.governance.registry.AUDIT_FILE)
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        return {
            "champion_before_rollback": before,
            "monitor_recommendation": report.recommendation.action,
            "monitor_reasons": report.recommendation.reasons,
            "rolled_back": outcome.reverted,
            "restored_version": outcome.restored,
            "champion_after_rollback": registry.resolve(fixture.MODEL).version,
            "serves_restored_model": status == http.HTTPStatus.OK
            and body["predictions"] == original.predict(head).tolist(),
            "audit_has_rollback_check": "lifecycle.rollback_check" in audit,
            "bad_release_metrics_on_fresh": getattr(
                report.performance, "metrics", None
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Live(Rehearsal):
    """The demo's steps that start, call and judge local services.

    Attributes:
        children: Services the steps started; the caller halts them.
    """

    children: list[client.Child] = dataclasses.field(default_factory=list)

    def tamper(self, service: pathlib.Path) -> dict[str, Any]:
        """Checks that a modified and an unsigned copy are alive, not ready.

        The two copies are made in the working directory.

        Args:
            service: Service folder to copy and damage.

        Returns:
            For `corrupted` and `unsigned`, the HTTP statuses of `/livez`,
            `/readyz` and `/predict` and the reason the service reports.
        """
        outcomes: dict[str, Any] = {}
        corrupt = self.workdir / "corrupt-service"
        unsigned = self.workdir / "unsigned-service"
        for target in (corrupt, unsigned):
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(service, target)
        with (corrupt / "model" / bundle.MODEL_FILE).open("ab") as handle:
            handle.write(b"tampered")
        (unsigned / "model" / bundle.SIGNATURE_FILE).unlink()
        for label, folder in (("corrupted", corrupt), ("unsigned", unsigned)):
            port = client.Child.unused()
            child = client.Child.launch(folder, port)
            endpoint = client.Endpoint(base=f"http://127.0.0.1:{port}")
            try:
                deadline = time.monotonic() + TAMPER_SECONDS
                status = 0
                ready: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    try:
                        status, ready = endpoint.get(
                            "/readyz", timeout=client.POLL_SECONDS
                        )
                    except OSError:
                        # handled: not-yet-ready poll retried until deadline
                        time.sleep(client.INTERVAL_SECONDS)
                        continue
                    if ready.get("phase") == client.FAILED:
                        break
                    time.sleep(client.INTERVAL_SECONDS)
                outcomes[label] = {
                    "livez": endpoint.get("/livez")[0],
                    "readyz": status,
                    "predict": endpoint.post(
                        "/predict", {"records": [{"age": 1.0}]}
                    )[0],
                    "reason": ready.get("reason"),
                }
            finally:
                child.halt()
        return outcomes

    def mirror(
        self, store: client.Endpoint, service: pathlib.Path
    ) -> pathlib.Path:
        """Uploads the service folder, fetches it back and records the result.

        The copy is fetched into `fetched-service` below the working
        directory, replacing an earlier copy.

        Args:
            store: The object store.
            service: The service folder to upload.

        Returns:
            The folder the service was fetched into.
        """
        started = time.monotonic()
        etags = store.sync(service, "models/churn/v1")
        fetched = self.workdir / "fetched-service"
        if fetched.exists():
            shutil.rmtree(fetched)
        store.download("models/churn/v1", etags, fetched)
        same = provenance.Digest.directory(
            fetched / "model"
        ) == provenance.Digest.directory(service / "model")
        self.transcript.record(
            "object store round trip",
            started,
            ok=same and len(etags) > 0,
            objects=len(etags),
        )
        return fetched

    def start(
        self, folder: pathlib.Path
    ) -> tuple[client.Endpoint, client.Child]:
        """Launches a service folder on a free port and keeps its process.

        Args:
            folder: The service folder to launch.

        Returns:
            The service's endpoint and its process, which is appended to
            `children` so the caller stops it.
        """
        port = client.Child.unused()
        child = client.Child.launch(folder, port)
        self.children.append(child)
        return client.Endpoint(base=f"http://127.0.0.1:{port}"), child

    def corroborate(self, golden: pathlib.Path) -> None:
        """Serves the golden-record service and checks parity against it.

        Args:
            golden: The service folder holding the golden bundle.
        """
        started = time.monotonic()
        endpoint, child = self.start(golden)
        seen: dict[str, Any] = {}
        report: dict[str, Any] = {"passed": False}
        reason, tail = None, None
        if endpoint.settle(child, seen=seen) is not None:
            report = parity.Goldens.crosscheck(
                endpoint.base,
                fixture.GOLDEN_DIRECTORY,
                "cross_environment",
                30.0,
            )
        else:
            reason, tail = seen.get("reason"), child.drain()
        self.transcript.record(
            "golden-record parity",
            started,
            ok=bool(report["passed"]),
            max_probability_error=report.get("error"),
            tolerance=report.get("tolerance"),
            reason=reason,
            stderr_tail=tail,
        )

    def instrument(
        self,
        *,
        endpoint: client.Endpoint,
        child: client.Child,
        sink: client.Endpoint,
        rolled: bool,
        startup: float | None,
    ) -> None:
        """Measures latency and memory, ships them to the sink, records it.

        Args:
            endpoint: The running service.
            child: The service process, whose memory is read.
            sink: The metrics sink.
            rolled: Whether the rollback drill rolled back.
            startup: Seconds the service took to become ready, if it did.
        """
        started = time.monotonic()
        frame = pandas.read_csv(self.data / "fresh.csv").drop(
            columns=[fixture.TARGET]
        )
        single = endpoint.measure(client.Endpoint.serialize(frame.head(1)))
        hundred = endpoint.measure(
            client.Endpoint.serialize(frame.head(100)), 40
        )
        memory = child.footprint()
        accepted = sink.push(
            {
                "latency_single_p95": (single["p95_ms"], "ms"),
                "latency_hundred_p95": (hundred["p95_ms"], "ms"),
                "memory_resident": (memory or 0.0, "MiB"),
                "drift_rollback_drill": (1.0 if rolled else 0.0, "bool"),
            },
            "v1",
        )
        count = sink.get("/metrics")[1]["count"]
        self.transcript.record(
            "measure and ship metrics",
            started,
            ok=accepted == fixture.EXPECTED_SAMPLES
            and count >= fixture.EXPECTED_SAMPLES,
            single_record=single,
            hundred_records=hundred,
            resident_mib=memory,
            startup_seconds=None if startup is None else round(startup, 2),
            samples_in_sink=count,
        )

    def serve(
        self, fetched: pathlib.Path
    ) -> tuple[client.Endpoint, client.Child, float]:
        """Serves the fetched folder under production rules and records it.

        Args:
            fetched: The service folder fetched from the object store.

        Returns:
            The service's endpoint, its process (also appended to `children`
            so the caller stops it) and the seconds it took to become ready.

        Raises:
            ArtifactError: If the service did not become ready, carrying the
                tail of its stderr.
        """
        started = time.monotonic()
        endpoint, child = self.start(fetched)
        seen: dict[str, Any] = {}
        startup = endpoint.settle(child, seen=seen)
        status, ready = endpoint.get("/readyz") if startup else (0, seen)
        self.transcript.record(
            "serve under production rules",
            started,
            ok=startup is not None and status == http.HTTPStatus.OK,
            startup_seconds=None if startup is None else round(startup, 2),
            artifact_digest=ready.get("artifact_digest"),
            verify_note=ready.get("notes", {}).get("verifying"),
            reason=ready.get("reason"),
        )
        if startup is None:
            child.unready(ready.get("reason"))
        return endpoint, child, startup

    def score(self, endpoint: client.Endpoint, fetched: pathlib.Path) -> None:
        """Predicts online and in batch, compares with the bundle, records it.

        Args:
            endpoint: The running service.
            fetched: The service folder the service runs from.
        """
        started = time.monotonic()
        checks = self.compare(endpoint, fetched / "model")
        self.transcript.record(
            "predict (online and batch)",
            started,
            ok=checks["online_matches_bundle"]
            and checks["batch_matches_bundle"]
            and checks["same_digest"]
            and checks["max_probability_difference"]
            < fixture.PROBABILITY_TOLERANCE,
            **checks,
        )

    def reject(self, service: pathlib.Path) -> None:
        """Checks that damaged copies never become ready and records it.

        Args:
            service: Service folder to copy and damage.
        """
        started = time.monotonic()
        negatives = self.tamper(service)
        self.transcript.record(
            "corrupted and unsigned bundles never become ready",
            started,
            ok=all(
                item["livez"] == http.HTTPStatus.OK
                and item["readyz"] == http.HTTPStatus.SERVICE_UNAVAILABLE
                and item["predict"] == http.HTTPStatus.SERVICE_UNAVAILABLE
                for item in negatives.values()
            ),
            **negatives,
        )
