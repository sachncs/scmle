"""Commands that govern a model's life: loop, claims and trail."""

import abc
import argparse
import json
import logging
import os
import pathlib
import types

import pandas

from scmle.artifacts import claims_audit
from scmle.cli import command
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.governance import deployment_ledger
import scmle.governance.loop.cycle
import scmle.governance.loop.terms
from scmle.trail import builder
from scmle.trail import chain
import scmle.trail.show

logger = logging.getLogger(__name__)


class Loop(command.Group):
    """Drives the closed loop of a deployment (observe, step, ask, reply)."""

    name = "loop"
    help = "observe batches, step the closed loop, list and answer escalations"
    dest = "loop_action"


class Init(command.Action, group=Loop):
    """Creates the deployment ledger."""

    name = "init"
    help = "create the deployment ledger"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the policy and the charter hash.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("--policy", required=True, help="policy JSON file")
        parser.add_argument("--charter-hash", required=True)

    def execute(self, args: argparse.Namespace) -> int:
        """Opens the deployment, creating its ledger on first use.

        The ledger is created from the policy file and the charter hash.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        policy = scmle.governance.loop.terms.Preregistration.decode(
            json.loads(pathlib.Path(args.policy).read_text(encoding="utf-8"))
        )
        charter = types.SimpleNamespace(charter_hash=args.charter_hash)
        scmle.governance.loop.cycle.Loop.open(args.deploy_dir, charter, policy)
        logger.info("opened deployment ledger in %s", args.deploy_dir)
        return command.EXIT_OK


class Observe(command.Action, group=Loop):
    """Routes a batch of cases."""

    name = "observe"
    help = "route a batch of cases"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the batch and its columns.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("--batch", required=True, help="CSV of cases")
        parser.add_argument("--predictions-column", default="prediction")
        parser.add_argument("--decisions-column", default="decision")

    def execute(self, args: argparse.Namespace) -> int:
        """Routes one batch and prints how many cases went where.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        loop = scmle.governance.loop.cycle.Loop.resume(args.deploy_dir)
        frame = pandas.read_csv(args.batch)
        outcome = loop.observe(
            frame,
            frame[args.predictions_column].tolist(),
            frame[args.decisions_column].tolist(),
        )
        counts = pandas.Series(outcome.routing.status).value_counts().to_dict()
        print(json.dumps({"batch": outcome.batch, "routing": counts}))
        return command.EXIT_OK


class Mature(command.Action, group=Loop):
    """Records arrived losses."""

    name = "mature"
    help = "record arrived losses"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder and the labels file.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument(
            "--labels", required=True, help="CSV with case_id and loss"
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Stores arrived losses by case id.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        loop = scmle.governance.loop.cycle.Loop.resume(args.deploy_dir)
        frame = pandas.read_csv(args.labels)
        matched = loop.mature(
            dict(zip(frame["case_id"].astype(str), frame["loss"], strict=True))
        )
        print(json.dumps({"matched": matched}))
        return command.EXIT_OK


class Step(command.Action, group=Loop):
    """Applies the decision map."""

    name = "step"
    help = "apply the decision map"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")

    def execute(self, args: argparse.Namespace) -> int:
        """Steps the loop and prints what it found.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        loop = scmle.governance.loop.cycle.Loop.resume(args.deploy_dir)
        result = loop.step()
        print(
            json.dumps(
                {
                    "status": result.status,
                    "mechanism": result.mechanism.value,
                    "events": [list(event) for event in result.events],
                    "escalation": (
                        None
                        if result.escalation is None
                        else result.escalation.id
                    ),
                }
            )
        )
        return command.EXIT_OK


class Pending(command.Action, group=Loop):
    """Lists open escalations."""

    name = "pending"
    help = "list open escalations"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")

    def execute(self, args: argparse.Namespace) -> int:
        """Lists open escalations with their questions.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        loop = scmle.governance.loop.cycle.Loop.resume(args.deploy_dir)
        print(
            json.dumps(
                [
                    {
                        "id": e.id,
                        "question": e.question,
                        "question_hash": e.digest,
                        "evidence": list(e.evidence),
                        "proposed_default": e.fallback,
                    }
                    for e in loop.survey()
                ],
                indent=2,
            )
        )
        return command.EXIT_OK


class Reply(command.Action, group=Loop):
    """Records a signed reply to an escalation."""

    name = "reply"
    help = "record a signed reply"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the escalation and the attestation.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("escalation_id")
        parser.add_argument(
            "--attestation", required=True, help="attestation JSON file"
        )
        parser.add_argument(
            "--key-file",
            required=True,
            help="file with the key that verifies the reply (the person's)",
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Records a person's signed reply; refused replies fail.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ConfigError: If the reply is refused.
        """
        loop = scmle.governance.loop.cycle.Loop.resume(args.deploy_dir)
        reply = deployment_ledger.Attestation.decode(
            json.loads(
                pathlib.Path(args.attestation).read_text(encoding="utf-8")
            )
        )
        key = pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
        try:
            outcome = loop.reply(args.escalation_id, reply, key)
        except scmle.governance.loop.terms.RefusalError as error:
            raise errors.ConfigError(f"reply refused: {error}") from error
        print(
            json.dumps(
                {
                    "tier": outcome.tier.value,
                    "decision": outcome.decision.value,
                    "safe_default_applies": outcome.safe_default_applies,
                }
            )
        )
        return command.EXIT_OK


class Ledger(command.Action, group=Loop):
    """Verifies the deployment ledger chain."""

    name = "verify"
    help = "verify the ledger chain"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")

    def execute(self, args: argparse.Namespace) -> int:
        """Verifies the ledger chain and the e-LOND replay.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ArtifactError: If the ledger fails verification.
        """
        path = pathlib.Path(args.deploy_dir) / deployment_ledger.FILE_NAME
        try:
            ledger = deployment_ledger.Ledger.load(path)
        except deployment_ledger.MisuseError as error:
            raise errors.ArtifactError(
                f"ledger verification failed: {error}"
            ) from error
        print(
            json.dumps(
                {"ok": True, "rows": len(ledger.rows), "head": ledger.head}
            )
        )
        return command.EXIT_OK


class Claims(command.Group):
    """Lists, shows and verifies the claims of a charter run."""

    name = "claims"
    help = "list, show or verify the claims and ledger of a charter run"
    dest = "claims_action"


class Tabulate(command.Action, group=Claims):
    """Lists the claims of a run, one row per claim."""

    name = "list"
    help = "one row per claim"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the run folder, the tier filter and the JSON switch.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("run_dir")
        parser.add_argument("--tier", choices=["confirmed", "unverified"])
        parser.add_argument("--json", action="store_true")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the claims of a run, optionally only those of one tier.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        rows = claims_audit.Audit(args.run_dir).inventory()
        if args.tier:
            rows = [r for r in rows if r["tier"] == args.tier]
        if args.json:
            print(json.dumps(rows, indent=2))
            return command.EXIT_OK
        for row in rows:
            if row.get("kind"):
                print(
                    f"{row['claim_id']}  {row['tier']:<10}  "
                    f"registered {row['kind']}  status={row['status']}"
                    + (
                        f"  identification={row['identification']}"
                        if row["identification"]
                        else ""
                    )
                )
                continue
            adjusted = row["adjusted_p_value"]
            print(
                f"{row['claim_id']}  {row['tier']:<10}  "
                f"{row['feature']!s:<24}  "
                f"adj.p={'-' if adjusted is None else f'{adjusted:.4g}'}  "
                f"effect={row['effect']:.4g}"
                + ("  withdrawn before C" if row["withdrawn"] else "")
            )
        print(f"{len(rows)} claim(s)")
        return command.EXIT_OK


class Inspect(command.Action, group=Claims):
    """Shows everything about one claim."""

    name = "show"
    help = "everything about one claim"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the run folder and the claim.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("run_dir")
        parser.add_argument("claim_id")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints one claim with its hypothesis and checks.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        print(
            json.dumps(
                claims_audit.Audit(args.run_dir).inspect(args.claim_id),
                indent=2,
                sort_keys=True,
            )
        )
        return command.EXIT_OK


class Attest(command.Action, group=Claims):
    """Verifies the ledger, the claims and the custody of a charter run."""

    name = "verify"
    help = (
        "check the ledger chain and replay, the claims file, the "
        "second-stage accounting, the custody log and the charter"
    )

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the run folder, the JSON switch and the key file.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("run_dir")
        parser.add_argument("--json", action="store_true")
        parser.add_argument(
            "--key-file",
            help="file holding the signing key; default: SCMLE_SIGNING_KEY",
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Verifies the run's artifacts and prints each step.

        A failed step raises, which `Registry.main` turns into exit status 1.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0) if every step passed.

        Raises:
            ArtifactError: If any verification step failed.
        """
        key = (
            pathlib.Path(args.key_file).read_text(encoding="utf-8").strip()
            if args.key_file
            else None
        )
        result = claims_audit.Audit(args.run_dir, key=key).verify()
        if args.json:
            print(json.dumps(result.encode(), indent=2))
        else:
            for found in result.findings:
                print(f"{found.status.upper():<8}{found.name}: {found.detail}")
            print(
                f"{result.verified} of {len(result.findings)} steps passed"
                + ("" if result.ok else "; verification FAILED")
            )
        if not result.ok:
            raise errors.ArtifactError("claims verification failed")
        return command.EXIT_OK


class Trail(command.Group):
    """Builds, verifies and prints the trail of one deployed model."""

    name = "trail"
    help = "build, verify or show the business trail of a deployed model"
    dest = "trail_action"


class Seal(command.Action):
    """The shared shape of the actions that check a trail against its keys.

    Each adds its own arguments and the keys and JSON options, produces a
    verification report, prints it, and fails when it does not verify.
    """

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds this action's arguments, then the keys and JSON options.

        Args:
            parser: The argument parser of this action.
        """
        self.arguments(parser)
        parser.add_argument(
            "--keys",
            help="JSON file mapping analyst, stakeholder and reviewer "
            "to keys; default: SCMLE_SIGNING_KEY for the analyst only",
        )
        parser.add_argument("--json", action="store_true")

    @abc.abstractmethod
    def arguments(self, parser: argparse.ArgumentParser) -> None:
        """Adds the arguments naming the trail.

        Args:
            parser: The argument parser of this action.
        """

    @abc.abstractmethod
    def produce(
        self, args: argparse.Namespace, keys: dict[str, str | None]
    ) -> chain.Verification:
        """Builds or verifies the trail and returns the report.

        Args:
            args: The parsed command-line arguments.
            keys: The signing keys by role.

        Returns:
            The verification report.
        """

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the report; a trail that does not verify fails.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ArtifactError: If the built or verified trail does not verify.
        """
        report = self.produce(args, self.keys(args.keys))
        if args.json:
            print(json.dumps(report.encode(), indent=2))
        else:
            for found in report.findings:
                print(f"{found.kind:<30}{found.step}: {found.detail}")
            print(
                f"{report.steps} steps, head {report.head[:12]}; "
                + ("verified" if report.ok else "NOT verified")
            )
        if not report.ok:
            raise errors.ArtifactError("trail verification failed")
        return command.EXIT_OK

    @staticmethod
    def keys(path: str | None) -> dict[str, str | None]:
        """Returns the signing keys by role.

        The keys come from the file if one is given, else only the analyst's
        key comes from the environment.

        Args:
            path: A JSON file mapping role to key, or None.

        Returns:
            The keys by role; with no file, only the analyst's key from the
            environment (None if it is not set).
        """
        if path:
            loaded = json.loads(pathlib.Path(path).read_text("utf-8"))
            return {str(k): str(v) for k, v in loaded.items()}
        configured = signing.Signer.lookup(os.environ)
        return {"analyst": configured}


class Build(Seal, group=Trail):
    """Copies the retained records and seals the trail."""

    name = "build"
    help = "copy the retained records and seal the trail"

    def arguments(self, parser: argparse.ArgumentParser) -> None:
        """Adds the output folder and the record sources.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("output", help="trail folder to write")
        parser.add_argument("--run", required=True, help="charter run folder")
        parser.add_argument("--framing", required=True, help="frame output")
        parser.add_argument("--registry", required=True, help="registry root")
        parser.add_argument(
            "--deployment",
            required=True,
            help="loop folder with observed_outcomes.json",
        )
        parser.add_argument("--inputs", required=True, help="signed inputs")

    def produce(
        self, args: argparse.Namespace, keys: dict[str, str | None]
    ) -> chain.Verification:
        """Builds the trail and returns its verification report.

        Args:
            args: The parsed command-line arguments.
            keys: The signing keys by role.

        Returns:
            The verification report of the built trail.
        """
        return builder.Builder(
            run=pathlib.Path(args.run),
            framing=pathlib.Path(args.framing),
            registry=pathlib.Path(args.registry),
            deployment=pathlib.Path(args.deployment),
            inputs=pathlib.Path(args.inputs),
        ).build(args.output, keys)


class Verify(Seal, group=Trail):
    """Checks a trail folder against its own records."""

    name = "verify"
    help = "check a trail folder against its own records"

    def arguments(self, parser: argparse.ArgumentParser) -> None:
        """Adds the trail folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("trail_dir")

    def produce(
        self, args: argparse.Namespace, keys: dict[str, str | None]
    ) -> chain.Verification:
        """Verifies the trail.

        Args:
            args: The parsed command-line arguments.
            keys: The signing keys by role.

        Returns:
            The verification report.
        """
        return chain.Chain(args.trail_dir, keys).verify()


class Show(command.Action, group=Trail):
    """Prints the trail."""

    name = "show"
    help = "print the trail"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the trail folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("trail_dir")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the trail page.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        print(scmle.trail.show.Page.read(args.trail_dir).render())
        return command.EXIT_OK
