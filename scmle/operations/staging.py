"""Registers finished runs and stages challengers for `lifecycle.Maintainer`.

`Staging` is the mixin of `lifecycle.Maintainer` that turns a run into a
registered version and trains, compares and stages a challenger.
"""

import dataclasses
import json
import logging
from typing import Any
from typing import TYPE_CHECKING

import pandas

import scmle.api.project
from scmle.artifacts import bundle
from scmle.artifacts import results
from scmle.contracts import errors
import scmle.governance.registry
from scmle.monitoring import champion

if TYPE_CHECKING:
    from scmle.operations import lifecycle

logger = logging.getLogger(__name__)


class Staging:
    """Registers runs and stages challengers; a mixin of `Maintainer`."""

    registry: scmle.governance.registry.Registry
    model: str
    workspace: str
    decides: bool
    policy: "lifecycle.Cadence"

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
