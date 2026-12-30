"""The release steps of a trail: approval and deployment."""

from collections.abc import Mapping
import dataclasses
import logging
from typing import Any

from scmle.contracts import errors
from scmle.deploy.release_state import status
from scmle.governance import deployment_ledger
from scmle.governance import registry
from scmle.trail import records
from scmle.trail.trace import finding
from scmle.trail.trace import reader

logger = logging.getLogger(__name__)


class Release(reader.Reader):
    """Derives the approved release and the production deployment."""

    @staticmethod
    def sanction(record: Mapping[str, Any]) -> registry.Sanction:
        """Rebuilds a stored approval, requiring every signed field.

        `registry.Sanction.decode` would default a missing `independent` to
        True; a trail reads only what was signed.

        Args:
            record: The approval as `Sanction.encode` stored it.

        Returns:
            The approval.

        Raises:
            KeyError: If a signed field is missing.
            TypeError: If the record is not a mapping.
            ArtifactError: If a field is invalid (`Sanction.decode`).
        """
        missing = [
            field
            for field in dataclasses.fields(registry.Sanction)
            if field.name != "signature" and field.name not in record
        ]
        if missing:
            raise KeyError(missing[0].name)
        return registry.Sanction.decode(record)

    def approval(self) -> None:
        """Derives the registered version, its approval and release state.

        The registry entry is read through `registry.Release` and the
        approval through `sanction`, so a stored layout other than the
        current one is a finding.
        """
        name = "approval"
        facts: dict[str, Any] = {}
        index = self.json("registry/registry.json", name)
        audit = self.rows("registry/audit.jsonl", name)
        model, version = self.inputs.get("model"), self.inputs.get("version")
        entry = None
        if isinstance(index, dict):
            stored = (
                index.get("models", {})
                .get(str(model), {})
                .get("versions", {})
                .get(str(version))
            )
            if stored is None:
                self.problem(
                    finding.MISSING_LINK,
                    name,
                    f"{model} v{version} is not in the retained registry",
                )
            else:
                entry = self.decode(
                    "registry/registry.json",
                    name,
                    lambda value: registry.Release(**value),
                    stored,
                )
        if entry is not None:
            facts.update(
                model=model,
                version=version,
                content=entry.content_id,
                signed=entry.signed,
                run=entry.run_id,
            )
            if entry.content_id != self.content:
                self.problem(
                    finding.IDENTITY,
                    name,
                    "the registered bundle is not the bundle the run wrote",
                )
            if entry.run_id != self.run:
                self.problem(
                    finding.IDENTITY, name, "the registry names another run"
                )
            aliases = index["models"][str(model)]["aliases"]
            facts["champion"] = aliases.get(registry.CHAMPION)
        approval = self.promotion(audit or [], model, version, name)
        if approval is not None:
            facts["approval"] = {
                "reviewer": approval.reviewer,
                "decision": approval.decision.value,
                "independent": approval.independent,
                "approved": approval.approved,
                "evidence": list(approval.evidence),
            }
        state = self.state(model, version, name)
        if state is not None:
            facts["state"] = state
        self.add(
            name,
            [f"registry/{n}" for n in records.REGISTRY_FILES],
            facts,
            ["selection"],
        )

    def state(self, model: Any, version: Any, step: str) -> str | None:
        """Reads the version's release state from the retained state file.

        Args:
            model: Model name.
            version: Model version.
            step: The step kind findings are recorded against.

        Returns:
            The release state, None when the version has none, or None when
            the file is absent or unreadable (already recorded). A file of
            another format than `status.STATE_FORMAT` is recorded as
            tampered.
        """
        release = self.json("registry/release_state.json", step)
        if not isinstance(release, dict):
            return None
        if release.get("format") != status.STATE_FORMAT:
            self.problem(
                finding.TAMPERED,
                step,
                "retained/registry/release_state.json has format "
                f"{release.get('format')!r}, not {status.STATE_FORMAT}",
            )
        held = (
            release.get("models", {})
            .get(str(model), {})
            .get("versions", {})
            .get(str(version), {})
        )
        state = held.get("state")
        return None if state is None else str(state)

    def promotion(
        self,
        audit: list[dict[str, Any]],
        model: Any,
        version: Any,
        step: str,
    ) -> registry.Sanction | None:
        """Checks the approval row of the champion promotion.

        Args:
            audit: Rows of the registry's audit log.
            model: Model name.
            version: Model version.
            step: The step kind findings are recorded against.

        Returns:
            The approval of the last audit row promoting this version to
            champion, or None if there is no such row, it carries no approval
            record, or the record cannot be read. The approval is returned
            even when findings are recorded against it: an unsigned or
            unverifiable signature, an approval that names another bundle,
            was rejected or was not independent, and an approver who is the
            person who built the model.
        """
        rows = [
            r
            for r in audit
            if r.get("action") == "promote"
            and r.get("alias") == registry.CHAMPION
            and r.get("model") == model
            and r.get("version") == version
        ]
        if not rows or not rows[-1].get("approval_record"):
            self.problem(
                finding.UNAPPROVED,
                step,
                "no signed approval promoted this version to champion",
            )
            return None
        key = self.keys.get("reviewer")
        try:
            held = self.sanction(rows[-1]["approval_record"])
        except (KeyError, TypeError, errors.ArtifactError) as error:
            # handled: recorded as trace problem
            self.problem(
                finding.UNAPPROVED, step, f"approval record unusable: {error}"
            )
            return None
        if not held.signature:
            self.problem(
                finding.UNSIGNED, step, "the approval carries no signature"
            )
        elif key is None or not held.verify(key):
            self.problem(
                finding.UNSIGNED, step, "the approval signature does not verify"
            )
        try:
            held.validate(str(model), int(version), self.content, key)
        except (ValueError, TypeError) as error:
            # handled: recorded as trace problem
            self.problem(finding.UNAPPROVED, step, str(error))
        if held.reviewer == self.inputs.get("builder"):
            self.problem(
                finding.UNAPPROVED,
                step,
                "the approver is the person who built the model",
            )
        return held

    def deployment(self) -> None:
        """Derives the deployment ledger: chain, charter, model and feed."""
        name = "deployment"
        path = self.need("deployment/deployment_ledger.jsonl", name)
        facts: dict[str, Any] = {}
        ledger = None
        if path is not None:
            try:
                ledger = deployment_ledger.Ledger.load(path)
            except errors.ScmleError as error:
                # handled: recorded as trace problem
                self.problem(
                    finding.BROKEN_CHAIN, name, f"deployment ledger: {error}"
                )
        if ledger is not None:
            header = ledger.header
            if header["charter_hash"] != self.charter:
                self.problem(
                    finding.IDENTITY,
                    name,
                    "the ledger belongs to another charter",
                )
            scope = str(header["policy"].get("scope", ""))
            if not scope.startswith(self.content):
                self.problem(
                    finding.IDENTITY,
                    name,
                    "the loop's scope does not name the approved bundle",
                )
            summaries = [
                r["body"]
                for r in ledger.rows
                if r["kind"] == deployment_ledger.OBSERVE_SUMMARY
            ]
            counts: dict[str, int] = {}
            for row in ledger.rows:
                counts[row["kind"]] = counts.get(row["kind"], 0) + 1
            facts.update(
                ledger_head=ledger.head,
                ledger_rows=len(ledger.rows),
                row_kinds=dict(sorted(counts.items())),
                batches=len(summaries),
                cases=sum(int(s["cases"]) for s in summaries),
                escalated=sum(int(s["escalated"]) for s in summaries),
                answered=sum(int(s["answered"]) for s in summaries),
                halted=any(r["kind"] == "halt" for r in ledger.rows),
                scope=scope,
                charter_hash=header["charter_hash"],
            )
            self.reconcile(summaries, name)
        self.add(
            name,
            [f"deployment/{n}" for n in records.DEPLOYMENT_FILES],
            facts,
            ["approval"],
        )

    def reconcile(self, summaries: list[dict[str, Any]], step: str) -> None:
        """Records a mismatch unless the feed matches the ledger's cases.

        The feed's per-batch case counts (length of each `label` list) must
        equal the ledger's per-observation `cases`, in order. Nothing is
        checked when the feed is absent or not an object; reading it has
        already recorded a finding.

        Args:
            summaries: The ledger's observation summaries.
            step: The step kind findings are recorded against.
        """
        feed = self.json("deployment/observed_outcomes.json", step)
        if not isinstance(feed, dict):
            return
        sizes = [len(b["label"]) for b in feed.get("batches", [])]
        seen = [int(s["cases"]) for s in summaries]
        if sizes != seen:
            self.problem(
                finding.MISMATCH,
                step,
                "the outcome feed does not match the cases the ledger "
                f"recorded (feed {sizes}, ledger {seen})",
            )
