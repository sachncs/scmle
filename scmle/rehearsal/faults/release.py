"""The bad-release scenario, on a control plane made of local processes.

`Processes` is the control plane, `Rig` the registered versions on it and
`Restore` the scenario, which registers itself under its fault id.
"""

from collections.abc import Mapping
import dataclasses
import http
import json
import logging
import pathlib
import time
from typing import Any
from typing import Self

import numpy

from scmle.contracts import errors
from scmle.deploy import control
from scmle.deploy import observation
from scmle.deploy import parity
from scmle.deploy import release_state
from scmle.governance import deployment_ledger
from scmle.governance import registry
from scmle.operations import classify
from scmle.operations import recovery
from scmle.operations import signals
from scmle.rehearsal import demo
from scmle.rehearsal.faults import harness

logger = logging.getLogger(__name__)


class Processes(control.Platform):
    """Revisions are local service processes; the interface is the same.

    ``deploy(digest)`` starts a revision of the folder registered for the
    digest and leaves earlier ones running, as a managed platform keeps
    earlier revisions; ``route`` points the single entry at one of
    them; ``observe`` reports the revision that holds the traffic, with its
    readiness from ``/readyz``.

    Attributes:
        provider: Name of the platform.
        fleet: The fleet that owns the processes.
        images: The registered service folders by artifact digest.
        revisions: The running instances by revision name.
        digests: The artifact digest of each revision.
        primary: The revision that holds the traffic, or None.
        count: Revisions deployed so far.
    """

    provider = "local"

    def __init__(self, fleet: harness.Fleet) -> None:
        """Starts with no images and no revisions.

        Args:
            fleet: The fleet that owns the processes.
        """
        self.fleet = fleet
        self.images: dict[str, harness.Folder] = {}
        self.revisions: dict[str, harness.Instance] = {}
        self.digests: dict[str, str] = {}
        self.primary: str | None = None
        self.count = 0

    def enroll(self, folder: harness.Folder) -> str:
        """Starts a folder's service once to learn its digest and registers it.

        The service is started, its ``/health`` ``artifact_digest`` is read, and
        the process is killed; the digest then maps to the folder for `deploy`.

        Args:
            folder: A service folder.

        Returns:
            The artifact digest the service reports.

        Raises:
            ScmleError: If the service does not become ready.
        """
        probe = self.fleet.start(folder)
        probe.ensure("the image does not start")
        digest = str(probe.endpoint().get("/health")[1]["artifact_digest"])
        probe.process.kill()
        probe.process.wait(timeout=15)
        self.images[digest] = folder
        return digest

    def deploy(self, image_digest: str) -> str:
        """Starts a revision of an image; the first one gets the traffic.

        Earlier revisions are left running.

        Args:
            image_digest: The digest of a registered image.

        Returns:
            The name of the new revision, ``local-<n>``.
        """
        self.count += 1
        revision = f"local-{self.count}"
        self.revisions[revision] = self.fleet.start(self.images[image_digest])
        self.digests[revision] = image_digest
        if self.primary is None:
            self.primary = revision
        return revision

    def route(self, allocation: Mapping[str, int]) -> None:
        """Points all traffic at one revision.

        Args:
            allocation: A mapping from revision to percentage.

        Raises:
            Unsupported: If the allocation is not 100 percent to a single
                revision.
        """
        if (
            len(allocation) != 1
            or sum(allocation.values()) != harness.FULL_TRAFFIC_PERCENT
        ):
            logger.debug("refused a traffic split across revisions")
            raise control.Unsupported("only all traffic to one revision")
        self.primary = next(iter(allocation))

    def ready(self, revision: str) -> bool:
        """Whether a revision answers /readyz with 200.

        Args:
            revision: The revision to ask.

        Returns:
            True if it answers with status 200; False otherwise.
        """
        try:
            status = self.revisions[revision].endpoint().get("/readyz", 2.0)[0]
        except OSError:
            # handled: documented False when not ready
            return False
        return status == http.HTTPStatus.OK

    def observe(self) -> observation.Observation:
        """What is running and where traffic goes.

        Returns:
            An observation of the revision that holds the traffic, with its
            image digest, its readiness (from ``/readyz``) and the sorted
            (revision, digest) pairs of every revision deployed.

        Raises:
            ArtifactError: If nothing is deployed.
        """
        if self.primary is None:
            logger.debug("refused to observe an empty plane")
            raise errors.ArtifactError("nothing is deployed")
        return observation.Observation(
            provider=self.provider,
            service="local-service",
            revision=self.primary,
            image_digest=self.digests[self.primary],
            ready=self.ready(self.primary),
            traffic=(observation.Traffic(revision=self.primary, percent=100),),
            observed=demo.Fixture.now(),
            revisions=tuple(sorted(self.digests.items())),
        )

    def serving(self) -> harness.Instance:
        """The instance of the revision that holds the traffic.

        Returns:
            The instance of the primary revision.

        Raises:
            ArtifactError: If nothing is deployed.
        """
        if self.primary is None:
            logger.debug(
                "refused to name the serving revision of an empty plane"
            )
            raise errors.ArtifactError("nothing is deployed")
        return self.revisions[self.primary]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Rig:
    """Three registered versions of the recovery model on a process plane.

    The versions are the golden model, its inverted (wrong) copy and a third
    copy of the golden model, each signed, registered and approved, with
    their images enrolled on the plane in the same order.

    Attributes:
        release: The release registry, over a fresh deployment ledger, with
            time-scaled polling.
        plane: The process plane that runs the images.
        versions: The three registered versions.
        images: Their image digests, in the same order.
    """

    release: release_state.Registry
    plane: Processes
    versions: tuple[registry.Release, ...]
    images: tuple[str, ...]

    @classmethod
    def assemble(cls, fleet: harness.Fleet, base: pathlib.Path) -> Self:
        """Registers three versions and enrolls their images on a new plane.

        Args:
            fleet: The fleet that owns the processes.
            base: The scratch folder; the model registry lives in
                ``registry``.

        Returns:
            The rig.
        """
        store = registry.Registry(base / "registry")
        ledger = deployment_ledger.Ledger.create(
            None, charter_hash="recovery", policy={}, alpha_promo="1/20"
        )
        release = release_state.Registry(
            store,
            ledger,
            control.Polling(
                attempts=40, delay=recovery.Scale.read().stretch(0.5)
            ),
        )
        golden = harness.Golden()
        specs = {
            "1": golden.specify(),
            "2": golden.invert(),
            "3": {**golden.specify(), "model_version": "golden-3"},
        }
        versions = tuple(
            cls.register(store, release, spec, base, f"v{label}")
            for label, spec in specs.items()
        )
        plane = Processes(fleet)
        images = tuple(
            plane.enroll(harness.Folder.export(base / f"img{label}", spec))
            for label, spec in specs.items()
        )
        logger.info("registered and enrolled %d versions", len(versions))
        return cls(
            release=release, plane=plane, versions=versions, images=images
        )

    @staticmethod
    def register(
        store: registry.Registry,
        release: release_state.Registry,
        spec: dict[str, Any],
        work: pathlib.Path,
        label: str,
    ) -> registry.Release:
        """Registers and approves one signed bundle.

        Args:
            store: The model registry.
            release: The release registry.
            spec: The reference model's specification.
            work: Directory in which the bundle is saved, under `label`.
            label: Name of the bundle, also used as the run id.

        Returns:
            The record of the registered version.
        """
        exported = (
            parity.Model(spec=spec)
            .handwrite()
            .save(work / label, demo.DEMO_SIGNING_KEY)
        )
        record = store.register(
            harness.MODEL,
            exported,
            metrics={},
            run_id=label,
            signing_key=demo.DEMO_SIGNING_KEY,
        )
        release.approve(
            harness.MODEL,
            record.version,
            demo.Fixture().sanction(
                record, f"recovery run {label}", "recovery-run"
            ),
            demo.DEMO_SIGNING_KEY,
        )
        return record

    def promote(self, index: int) -> release_state.Outcome:
        """Promotes one registered version of the recovery model to production.

        Args:
            index: The position of the version in `versions`.

        Returns:
            The release registry's outcome.
        """
        return self.release.promote(
            harness.MODEL,
            self.versions[index].version,
            self.plane,
            harness.ENVIRONMENT,
            self.images[index],
            signing_key=demo.DEMO_SIGNING_KEY,
        )

    def answers(self) -> Any:
        """The predictions the revision holding the traffic serves.

        Returns:
            The ``predictions`` of a ``/predict`` call with three golden
            records, or None if it did not answer with them.
        """
        return self.plane.serving().predict()[1].get("predictions")

    def degradation(
        self,
        watch: signals.Monitor,
        rng: numpy.random.Generator,
        known: list[Any] | None,
    ) -> tuple[int | None, float | None]:
        """Feeds noisy delayed labels to the monitor until it flags the release.

        Args:
            watch: The monitor that receives the labelled outcomes.
            rng: Source of the label noise.
            known: The answers of the good release, which stand in for the
                truth; labelling stops being possible without them.

        Returns:
            The number of labelled cases served when the loss was first
            classified as model performance and the `time.monotonic()` of
            that moment, or `(None, None)` if it never was.
        """
        for step in range(60):
            served = self.answers() or []
            if not known or len(served) != len(known):
                # A request that failed or came back short has no labels to
                # compare with; it must not abort the run with a mismatch.
                continue
            truth = [
                p if rng.random() > harness.LABEL_NOISE_RATE else 1 - p
                for p in known
            ]
            watch.observe(float(step), signals.Monitor.misses(served, truth))
            verdict = classify.Classification.classify(
                watch.evaluate(float(step))
            )
            if verdict.verdict is classify.Verdict.MODEL_PERFORMANCE:
                logger.info("the loss signal flagged the bad release")
                return (step + 1) * 3, time.monotonic()
        return None, None

    def recover(
        self, known: list[Any] | None
    ) -> tuple[int | None, float | None, release_state.Outcome, Any, bool]:
        """Detects the bad release from delayed labels and rolls it back.

        The delayed labels are the good model's answers with 5% noise.

        Args:
            known: The answers of the good release.

        Returns:
            The labelled cases served at detection (or None), the seconds
            from detection to the confirmed rollback (or None), the rollback
            outcome, the predictions served afterwards, and whether registry,
            ledger and runtime agree.
        """
        rng = numpy.random.default_rng(3)
        watch = signals.Monitor(
            signals.Window(window=1000.0, minimum=30),
            signals.Thresholds(loss=0.05, tolerance=0.05),
        )
        cases, moment = self.degradation(watch, rng, known)
        rolled = self.release.rollback(
            harness.MODEL,
            harness.ENVIRONMENT,
            self.plane,
            signing_key=demo.DEMO_SIGNING_KEY,
        )
        elapsed = time.monotonic() - moment if moment else None
        restored = self.answers()
        consistent = self.release.reconcile(
            harness.MODEL, harness.ENVIRONMENT, self.plane.observe()
        ).consistent
        return cases, elapsed, rolled, restored, consistent

    def withhold(
        self, index: int, base: pathlib.Path
    ) -> tuple[release_state.Outcome, bool, Any]:
        """Tries to promote a version whose image is broken so it never readies.

        Args:
            index: The position of the version in `versions`; its image's
                folder is replaced by a tampered copy.
            base: The scratch folder that receives the tampered copy.

        Returns:
            The promotion outcome, whether the release registry read the same
            before and after it, and the predictions served afterwards.
        """
        image = self.images[index]
        self.plane.images[image] = self.plane.images[image].corrupt(
            base / f"img{index + 1}-broken"
        )
        before = json.dumps(self.release.read(), sort_keys=True)
        unready = self.promote(index)
        after = json.dumps(self.release.read(), sort_keys=True)
        return unready, before == after, self.answers()


class Restore(harness.Scenario):
    """Promotes a wrong release, detects it from labels and rolls it back.

    A good and an inverted-coefficient version are promoted in turn. Noisy
    labels taken from the good model's answers are fed to a signal monitor
    until the loss is classified as model performance, then the release is
    rolled back and the registry, ledger and runtime are reconciled. A third
    release whose image cannot become ready must then be refused, leave the
    registry unchanged and leave the previous revision serving.
    """

    fault = "bad_release"
    prefix = "release"
    environment = "local processes"

    def play(
        self, fleet: harness.Fleet, base: pathlib.Path, result: recovery.Outcome
    ) -> None:
        """Promotes, detects, rolls back and refuses an unready release.

        Args:
            fleet: The fleet that owns what the scenario starts.
            base: The scenario's scratch folder.
            result: The result to fill in.
        """
        rig = Rig.assemble(fleet, base)
        first = rig.promote(0)
        known = rig.answers()
        promoted = rig.promote(1)
        wrong = rig.answers()
        cases, elapsed, rolled, restored, consistent = rig.recover(known)
        unready, unchanged, still = rig.withhold(2, base)
        result.checks = {
            "the first and the bad release were promoted": first.done
            and promoted.done,
            "the known good release answered the labelling requests": bool(
                known
            ),
            "the bad release served different answers": wrong != known,
            "the loss signal classified it as model performance": (
                cases is not None
            ),
            "the rollback was confirmed by the platform": rolled.done,
            "the rolled-back service answers as before": restored == known,
            "registry, ledger and runtime agree after the rollback": consistent,
            "a release that never becomes ready was not promoted": (
                not unready.done and unready.restored is True
            ),
            "the refused release changed nothing in the registry": unchanged,
            "the previous revision still serves": still == known,
        }
        result.measurements = [
            recovery.Measurement(
                component="service",
                rto=elapsed,
                lost=0,
                method="from the labelled-outcome window classifying the "
                "release as model performance to the platform confirming the "
                "previous revision with all traffic (rollback and read-back). "
                "Detection delay is reported separately. "
                + harness.METHOD_CLOCK,
            )
        ]
        result.detail = {
            "detected_after_labelled_cases": cases,
            "rollback": rolled.encode(),
            "unready_release": unready.encode(),
            "control_plane": "Processes: revisions are local processes",
        }
