"""Lifecycle automation: monitor, retrain a challenger, compare, promote."""

import dataclasses
import hashlib
import json
import logging
import pathlib
from typing import Any

import pandas

from scmle import durability
import scmle.api.project
from scmle.artifacts import bundle
from scmle.artifacts import results
from scmle.contracts import errors
import scmle.governance.registry
from scmle.monitoring import champion
from scmle.monitoring import monitor

logger = logging.getLogger(__name__)

STATE_SUFFIX = ".lifecycle.json"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Cadence:
    """When a drifting model may be retrained, so checks do not pile up.

    Attributes:
        rows: Labeled rows needed to train a challenger and compare it.
        cooldown: After an attempt, fresh rows that must have arrived
            since (counting those offered now) before the next one (a
            rejected challenger is not retried on every check).
        holdout: Share of the fresh rows held out to compare the
            challenger with the champion.
    """

    rows: int = 200
    cooldown: int = 500
    holdout: float = 0.3

    def bisect(
        self, fresh: pandas.DataFrame, schema: Any
    ) -> tuple[pandas.DataFrame, pandas.DataFrame]:
        """Splits fresh rows into training and holdout rows.

        Data with a time column (named by the schema and present in `fresh`)
        are split out of time: the rows are ordered by that column and the
        newest ones after the first ``int(n * (1 - holdout))`` are the
        holdout. Otherwise data with a group column are split by whole
        groups (about `holdout` of the groups, chosen by a seeded shuffle,
        form the holdout), unless that would leave one side empty, as with a
        single group. All other data, and that case, are split by a seeded
        shuffle of the rows. A random shuffle of temporal or grouped rows
        would leak the holdout into training and overstate the challenger.

        Args:
            fresh: The labelled fresh rows.
            schema: The champion's schema; only its `time_column` and
                `group_column` attributes are read, and either may be absent.

        Returns:
            The training and holdout frames.
        """
        kept = 1 - self.holdout
        time_name = getattr(schema, "time_column", None)
        group_name = getattr(schema, "group_column", None)
        if time_name and time_name in fresh.columns:
            order = pandas.to_datetime(fresh[time_name], errors="coerce")
            ordered = fresh.iloc[order.argsort(kind="stable")].reset_index(
                drop=True
            )
            cut = int(len(ordered) * kept)
            return ordered.iloc[:cut], ordered.iloc[cut:]
        if group_name and group_name in fresh.columns:
            names = pandas.Series(fresh[group_name].astype(str).unique())
            names = names.sample(frac=1.0, random_state=0).reset_index(
                drop=True
            )
            held = set(names.iloc[int(len(names) * kept) :])
            mask = fresh[group_name].astype(str).isin(held)
            if mask.any() and not mask.all():
                return fresh[~mask].reset_index(drop=True), fresh[
                    mask
                ].reset_index(drop=True)
        shuffled = fresh.sample(frac=1.0, random_state=0).reset_index(drop=True)
        cut = int(len(shuffled) * kept)
        return shuffled.iloc[:cut], shuffled.iloc[cut:]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Trigger:
    """When a promoted model must be taken back.

    Attributes:
        rows: Labeled rows needed to judge a promotion.
        tolerance: Score the new champion may lose to the previous one, in
            the metric's units, before the loss counts. The rollback
            happens only when the whole 95% interval of its advantage lies
            below minus this tolerance. The default 0.01 keeps routine
            retraining noise (a model refit on a new sample nearly always
            differs by a little) from undoing promotions; set it to the
            smallest loss you would actually act on.
    """

    rows: int = 100
    tolerance: float = 0.01


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """What a rollback check concluded and did.

    Attributes:
        reverted: Whether the previous version is champion again.
        comparison: New champion (as challenger) against the previous one;
            None when no comparison was made (no previous version or too few
            rows).
        restored: The version now serving, if rolled back.
        reason: Human-readable explanation.
    """

    reverted: bool
    comparison: champion.Comparison | None = None
    restored: int | None = None
    reason: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """What one lifecycle review concluded and did.

    Attributes:
        monitoring: Monitoring report for the current champion.
        retrained: Whether a challenger was trained.
        comparison: Champion-challenger comparison, if a challenger exists.
        promoted: Always None as `Maintainer.review` returns
            it, since `review` only stages a challenger; promotion is a
            separate call.
        notes: Human-readable explanation.
        skipped: Why a recommended retrain did not run (`already_handled`,
            `cooldown` or `too_few_rows`), if it did not.
    """

    monitoring: monitor.Assessment
    retrained: bool
    comparison: champion.Comparison | None
    promoted: int | None
    notes: list[str]
    skipped: str | None = None


class Ledger:
    """`Maintainer`'s memory of its last attempt, read by the `Cadence`."""

    registry: scmle.governance.registry.Registry
    model: str
    policy: Cadence

    @staticmethod
    def fingerprint(frame: pandas.DataFrame) -> str:
        """Short digest of the rows, to recognise data already acted on.

        Args:
            frame: The rows to digest; the index is ignored, row order is
                not.

        Returns:
            The first 16 hex characters of a SHA-256 over the row hashes.
        """
        hashes = pandas.util.hash_pandas_object(frame, index=False).to_numpy()
        return hashlib.sha256(hashes.tobytes()).hexdigest()[:16]

    @property
    def statefile(self) -> pathlib.Path:
        """Where the manager remembers its last attempt."""
        return self.registry.root / f"{self.model}{STATE_SUFFIX}"

    def recall(self) -> dict[str, Any]:
        """Reads the last attempt's data digest and the rows seen since.

        Returns:
            A dict with `last_digest`, the digest of the data of the last
            retraining attempt (None if none), and `rows_since_attempt`;
            the saved content as it is when the state file exists.
        """
        with durability.disk.latch(self.statefile):
            if not self.statefile.exists():
                return {"last_digest": None, "rows_since_attempt": 0}
            state: dict[str, Any] = json.loads(
                self.statefile.read_text(encoding="utf-8")
            )
            return state

    def persist(self, state: dict[str, Any]) -> None:
        """Saves the state atomically.

        Args:
            state: The state to save, as returned by `recall`.
        """
        durability.disk.write(self.statefile, json.dumps(state).encode("utf-8"))

    def skip(
        self, state: dict[str, Any], fresh: pandas.DataFrame
    ) -> str | None:
        """Why a recommended retrain should not run now, if any reason holds.

        Args:
            state: The saved state, as returned by `recall`.
            fresh: The fresh rows offered for retraining.

        Returns:
            `already_handled` if these rows were already acted on,
            `too_few_rows` if they are fewer than the policy's `rows`,
            `cooldown` if there was an attempt and the rows since it plus
            these are fewer than `cooldown`, else None; the checks run
            in that order.
        """
        if self.fingerprint(fresh) == state["last_digest"]:
            return "already_handled"
        if len(fresh) < self.policy.rows:
            return "too_few_rows"
        attempted = state["last_digest"] is not None
        pending = state["rows_since_attempt"] + len(fresh)
        if attempted and pending < self.policy.cooldown:
            return "cooldown"
        return None

    def tally(self, state: dict[str, Any], fresh: pandas.DataFrame) -> None:
        """Counts fresh rows toward the cooldown after an attempt.

        Does nothing if there was no attempt or these rows are the ones last
        acted on.

        Args:
            state: The saved state, updated in place and written.
            fresh: The fresh rows seen.
        """
        if (
            state["last_digest"] is None
            or self.fingerprint(fresh) == (state["last_digest"])
        ):
            return
        state["rows_since_attempt"] += len(fresh)
        self.persist(state)


class Rollback:
    """Takes a clearly worse champion back; a mixin of `Maintainer`."""

    registry: scmle.governance.registry.Registry
    model: str
    decides: bool

    def revertible(
        self,
        fresh: pandas.DataFrame,
        target: str,
        policy: Trigger | None = None,
        approval: scmle.governance.registry.Sanction | None = None,
        signing_key: str | bytes | None = None,
    ) -> Outcome:
        """Takes the previous champion back if the new one is clearly worse.

        With a charter rollout bound (`delegate`) this is a
        descriptive diagnostic: it audits the comparison and never moves the
        alias or asks for approval.

        Both versions score the same fresh labeled rows. The previous version
        returns only when the whole 95% interval of the new champion's
        advantage over it lies below minus the policy's tolerance; anything
        less clear leaves the new champion in place. Once there is a previous
        version and enough rows, the evidence goes to the audit trail either
        way.

        With a guarded registry the rollback also needs a human attestation
        naming this rollback; without one `AttestationRequired` is raised
        after the evidence is audited and the champion stays. An invalid
        approval raises `ArtifactError` the same way.

        Args:
            fresh: Recent served rows including the true target.
            target: Name of the target column.
            policy: Evidence required; defaults to `Trigger()`.
            approval: Independent approval for the rollback promotion.
            signing_key: HMAC key for the approval signature.

        Returns:
            The outcome: whether the previous version was restored, the
            comparison, the restored version and the explanation. It is not
            restored when there is no previous version, too few rows, the new
            champion holds up, no approval was given, or a rollout decides.
        """
        rule = policy or Trigger()
        aliases = self.registry.aliases(self.model)
        previous = aliases.get(scmle.governance.registry.PREVIOUS)
        if previous is None:
            return Outcome(
                reverted=False,
                reason="no previous version",
            )
        if len(fresh) < rule.rows:
            return Outcome(
                reverted=False,
                reason=f"fewer than {rule.rows} labeled rows",
            )
        current = self.registry.load(self.model)
        old = self.registry.load(self.model, previous)
        comparison = champion.Referee(old, current).compare(
            fresh.drop(columns=[target]), fresh[target]
        )
        worse = comparison.interval[1] < -rule.tolerance
        serving = aliases[scmle.governance.registry.CHAMPION]
        if self.decides:
            return self.describe(serving, previous, comparison, worse)
        return self.settle(
            serving, previous, comparison, worse, approval, signing_key
        )

    def describe(
        self,
        serving: int,
        previous: int,
        comparison: champion.Comparison,
        worse: bool,
    ) -> Outcome:
        """Audits a rollback check that a bound rollout decides instead.

        Args:
            serving: The champion version.
            previous: The version a rollback would restore.
            comparison: New champion (as challenger) against the previous.
            worse: Whether the interval lies below minus the tolerance.

        Returns:
            The descriptive outcome; nothing moved.
        """
        self.registry.audit(
            "lifecycle.rollback_check",
            model=self.model,
            current=serving,
            previous=previous,
            rollback_required=worse,
            rolled_back=False,
            descriptive=True,
            decides=False,
            **dataclasses.asdict(comparison),
        )
        return Outcome(
            reverted=False,
            comparison=comparison,
            reason="descriptive: the bootstrap interval "
            f"[{comparison.interval[0]:.4f}, {comparison.interval[1]:.4f}]"
            f" {'is' if worse else 'is not'} below the tolerance; "
            "nothing moved, the rollback e-process decides",
        )

    def settle(
        self,
        serving: int,
        previous: int,
        comparison: champion.Comparison,
        worse: bool,
        approval: scmle.governance.registry.Sanction | None,
        signing_key: str | bytes | None,
    ) -> Outcome:
        """Restores the previous version when it is due and approved.

        The check is audited whether or not the restore succeeds.

        Args:
            serving: The champion version.
            previous: The version a rollback would restore.
            comparison: New champion (as challenger) against the previous.
            worse: Whether the interval lies below minus the tolerance.
            approval: Independent approval for the rollback promotion.
            signing_key: HMAC key for the approval signature.

        Returns:
            The outcome of the check.
        """
        restore = worse and approval is not None
        restored = False
        try:
            if restore and approval is not None:
                self.revert(approval, signing_key, serving, previous)
                restored = True
        finally:
            self.registry.audit(
                "lifecycle.rollback_check",
                model=self.model,
                current=serving,
                previous=previous,
                rollback_required=worse,
                rolled_back=restored,
                **dataclasses.asdict(comparison),
            )
        if not worse:
            return Outcome(
                reverted=False,
                comparison=comparison,
                reason="the new champion holds up",
            )
        if not restore:
            self.registry.audit(
                "lifecycle.rollback_pending_approval",
                model=self.model,
                version=previous,
                reason="new champion is clearly worse",
            )
            return Outcome(
                reverted=False,
                comparison=comparison,
                reason="rollback requires independent approval",
            )
        return Outcome(
            reverted=True,
            comparison=comparison,
            restored=previous,
            reason=f"restored v{previous}: the new champion trails it by "
            f"{-comparison.advantage:.4f} (interval "
            f"[{comparison.interval[0]:.4f}, {comparison.interval[1]:.4f}])",
        )

    def revert(
        self,
        approval: scmle.governance.registry.Sanction,
        signing_key: str | bytes | None = None,
        current: int | None = None,
        previous: int | None = None,
    ) -> int:
        """Points the champion alias back at the previous version.

        The decision to do so (the bootstrap interval of `revertible` or
        the rollback e-process of `scmle.operations.rollout_hook`) is made by
        the caller; this is the one place the alias moves, with the same
        independent approval and the guarded registry's attestation naming
        this rollback.

        Args:
            approval: Independent approval for the previous version.
            signing_key: HMAC key for the approval signature.
            current: The version being replaced (read when omitted).
            previous: The version restored (read when omitted).

        Returns:
            The restored version.

        Raises:
            ArtifactError: If there is no previous version or the approval
                is invalid.
        """
        aliases = self.registry.aliases(self.model)
        target = (
            previous
            if previous is not None
            else aliases.get(scmle.governance.registry.PREVIOUS)
        )
        if target is None:
            raise errors.ArtifactError("no previous version to restore")
        replaced = (
            current
            if current is not None
            else aliases.get(scmle.governance.registry.CHAMPION)
        )
        self.registry.promote(
            self.model,
            target,
            approval=approval,
            signing_key=signing_key,
            guard_detail={
                "rollback": {
                    "model": self.model,
                    "from_version": replaced,
                    "to_version": target,
                }
            },
        )
        return int(target)


class Staging:
    """Registers runs and stages challengers; a mixin of `Maintainer`."""

    registry: scmle.governance.registry.Registry
    model: str
    workspace: str
    decides: bool
    policy: Cadence

    def enlist(
        self,
        result: results.Run,
        promote: bool = False,
        approval: scmle.governance.registry.Sanction | None = None,
        signing_key: str | bytes | None = None,
    ) -> scmle.governance.registry.Release:
        """Registers a finished run and optionally makes it the champion.

        The run's bundle is first exported to ``export`` in its run
        directory. With `promote` the registry refuses (with an
        `ArtifactError`) a missing or invalid approval.

        Args:
            result: A completed run.
            promote: Whether to also point the champion alias at it. By
                default the version is only registered and no alias moves.
            approval: Independent approval for champion promotion.
            signing_key: HMAC key for the approval signature.

        Returns:
            The registered version.

        Raises:
            ArtifactError: If the run has no `config.json`.
        """
        bundle_dir = result.bundle.save(result.directory / "export")
        config_path = result.directory / "config.json"
        if not config_path.exists():
            raise errors.ArtifactError("run has no config.json")
        project: dict[str, Any] = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        record = self.registry.register(
            self.model,
            bundle_dir,
            metrics=result.evaluation["metrics"],
            config=result.plan.encode() | {"project": project},
            run_id=result.identifier,
            trusted=True,  # exported moments ago by this very process
        )
        if promote:
            self.registry.promote(
                self.model,
                record.version,
                approval=approval,
                signing_key=signing_key,
            )
        return record

    def challenge(
        self,
        current: bundle.Bundle,
        fresh: pandas.DataFrame,
        target: str,
        notes: list[str],
        **options: Any,
    ) -> champion.Comparison:
        """Trains a challenger, compares it on a holdout and maybe stages it.

        A challenger the bootstrap comparison does not promote is rejected
        unless a bound rollout decides.

        Args:
            current: The champion bundle.
            fresh: Fresh labelled rows, including the target.
            target: Name of the target column.
            notes: The review's notes, extended in place.
            **options: Options for the retraining project.

        Returns:
            The champion-challenger comparison.
        """
        train, holdout = self.policy.bisect(fresh, current.schema)
        options.setdefault("task", current.schema.task)
        options.setdefault("metric", current.info.metric)
        challenger_run = scmle.api.project.Project(
            data=train, target=target, directory=self.workspace, **options
        ).run()
        comparison = champion.Referee(current, challenger_run.bundle).compare(
            holdout.drop(columns=[target]), holdout[target]
        )
        evidence = dataclasses.asdict(comparison)
        if self.decides:
            self.registry.audit(
                "lifecycle.bootstrap_diagnostic",
                model=self.model,
                stage="review",
                descriptive=True,
                decides=False,
                **evidence,
            )
        if comparison.decision != "promote" and not self.decides:
            self.registry.audit(
                "lifecycle.challenger_rejected",
                model=self.model,
                champion_version=self.registry.resolve(self.model).version,
                **evidence,
            )
            notes.append("challenger was not clearly better; champion kept")
            return comparison
        record = self.enlist(challenger_run)
        self.registry.promote(
            self.model, record.version, scmle.governance.registry.CHALLENGER
        )
        self.registry.audit(
            "lifecycle.challenger_staged",
            model=self.model,
            version=record.version,
            **evidence,
        )
        if self.decides:
            notes.append(
                f"bootstrap comparison says {comparison.decision!r} "
                "(descriptive only); the rollout e-process decides promotion"
            )
        notes.append(
            f"staged challenger as v{record.version}; independent approval "
            "required before champion promotion"
        )
        return comparison


class Maintainer(Ledger, Staging, Rollback):
    """Keeps a registered model fresh and safe to serve."""

    def __init__(
        self,
        registry: scmle.governance.registry.Registry,
        model: str,
        work_dir: str,
        policy: Cadence | None = None,
    ) -> None:
        """Initializes the manager.

        Args:
            registry: Model registry.
            model: Registered model name.
            work_dir: Directory for challenger training runs.
            policy: When a recommended retrain may actually run.
        """
        self.registry = registry
        self.model = model
        self.workspace = work_dir
        self.policy = policy or Cadence()
        self.decides = False

    def delegate(self) -> None:
        """Makes the bootstrap promotion and rollback rules descriptive.

        Once a charter rollout is bound to this manager (`Hook` calls
        this on construction), the e-processes of `scmle.decision.rollout`
        are the only deciders. `review` then stages the retrained challenger
        whatever its bootstrap comparison says, so the e-process can test
        it, and `revertible` never moves the alias; both audit the
        bootstrap result as a descriptive diagnostic (`descriptive: true`,
        `decides: false`). Without a bound rollout nothing changes.
        """
        self.decides = True

    def elevate(
        self,
        approval: scmle.governance.registry.Sanction,
        signing_key: str | bytes | None = None,
    ) -> scmle.governance.registry.Release:
        """Promotes the staged challenger after independent review.

        With a guarded registry (`ModelRegistryStore.attach`, e.g. via
        `Loop.intercept`) it also needs a human attestation for the exact
        model and version, else `AttestationRequired` is raised and nothing
        moves. An `ArtifactError` is raised if there is no staged challenger
        or the approval is invalid.

        Args:
            approval: The independent approval of the challenger bundle.
            signing_key: HMAC key for the approval signature.

        Returns:
            The record of the version now champion.
        """
        record = self.registry.resolve(
            self.model, scmle.governance.registry.CHALLENGER
        )
        self.registry.promote(
            self.model,
            record.version,
            approval=approval,
            signing_key=signing_key,
        )
        self.registry.audit(
            "lifecycle.challenger_promoted",
            model=self.model,
            version=record.version,
            reviewer=approval.reviewer,
            approval_evidence=list(approval.evidence),
        )
        return record

    def review(
        self,
        fresh: pandas.DataFrame,
        target: str,
        retrain: bool = True,
        configure: dict[str, Any] | None = None,
    ) -> Verdict:
        """Monitors the champion on fresh labeled data and acts on advice.

        If monitoring recommends retraining, a challenger is trained on part
        of the fresh data and compared with the champion on the held-out
        remainder. A challenger whose bootstrap comparison says `promote` is
        staged (the `challenger` alias), but champion promotion requires a
        separate call to `elevate`. A recommended retrain is
        skipped, and noted in the outcome, when the rows were already acted
        on, are too few or arrive within the cooldown. When a charter
        rollout is bound (`delegate`) the challenger is staged
        whatever the comparison says. The attempt is recorded in the state
        file and the audit trail.

        Args:
            fresh: Recent served rows including the true target column.
            target: Name of the target column.
            retrain: Whether a recommended retrain may run; when False the
                champion is only monitored.
            configure: Extra `Project` options for the challenger.

        Returns:
            The outcome.
        """
        with durability.disk.latch(self.statefile):  # One attempt at a time.
            return self.locked(fresh, target, retrain, configure)

    def locked(
        self,
        fresh: pandas.DataFrame,
        target: str,
        retrain: bool,
        configure: dict[str, Any] | None,
    ) -> Verdict:
        """Does the work of `review`; the caller holds the state lock.

        Args:
            fresh: Fresh labelled rows, including the target.
            target: Name of the target column.
            retrain: Whether a recommended retrain may run.
            configure: Options for the retraining project.

        Returns:
            The outcome: the monitoring report, whether a retrain ran, the
            champion-challenger comparison if there was one, and the notes.
        """
        current = self.registry.load(self.model)
        features = fresh.drop(columns=[target])
        report = monitor.Watcher(current).assess(features, fresh[target])
        notes = list(report.recommendation.reasons)
        state = self.recall()
        self.registry.audit(
            "lifecycle.review",
            model=self.model,
            advice=report.recommendation.action,
            reasons=notes,
            rows=len(fresh),
        )
        wanted = report.recommendation.action == "retrain" and retrain
        skip = self.skip(state, fresh) if wanted else None
        if not wanted or skip is not None:
            if skip is not None:
                logger.info("skipped a recommended retrain: %s", skip)
                self.registry.audit(
                    "lifecycle.retrain_skipped",
                    model=self.model,
                    reason=skip,
                    rows=len(fresh),
                )
                notes.append(f"retraining skipped: {skip}")
            self.tally(state, fresh)
            return Verdict(
                monitoring=report,
                retrained=False,
                comparison=None,
                promoted=None,
                notes=notes or ["healthy"],
                skipped=skip,
            )
        digest = self.fingerprint(fresh)
        self.registry.audit(
            "lifecycle.retrain_started",
            model=self.model,
            rows=len(fresh),
            data_digest=digest,
            reasons=notes,
        )
        logger.info("retraining a challenger on %d fresh rows", len(fresh))
        self.persist({"last_digest": digest, "rows_since_attempt": 0})
        comparison = self.challenge(
            current, fresh, target, notes, **(configure or {})
        )
        return Verdict(
            monitoring=report,
            retrained=True,
            comparison=comparison,
            promoted=None,
            notes=notes,
        )
