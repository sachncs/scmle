"""Commands that operate and deploy a release: operate and deploy."""

import argparse
import json
import logging
import pathlib

from scmle.cli import command
from scmle.contracts import errors
from scmle.deploy import gate
from scmle.deploy import livetests
from scmle.deploy import parity
from scmle.deploy import release
from scmle.deploy import release_state
import scmle.deploy.record
from scmle.governance import deployment_ledger
from scmle.governance import registry
import scmle.governance.envelope
import scmle.operations.controller

logger = logging.getLogger(__name__)


class Operation(command.Group):
    """Runs the unattended controller: ticks, envelopes, status and halt."""

    name = "operate"
    help = (
        "run the unattended controller on an inbox; grant or revoke authority"
    )
    dest = "operate_action"


class Control(command.Action):
    """The shared opening of the controller by the `operate` actions."""

    @staticmethod
    def open(
        folder: str, keys: dict[str, str] | None = None
    ) -> scmle.operations.controller.Controller:
        """Opens the controller of a deployment, mapping ledger faults.

        Args:
            folder: Directory of the deployment.
            keys: Verification keys by key id, or None.

        Returns:
            The controller.

        Raises:
            ArtifactError: If the deployment ledger cannot be opened.
        """
        try:
            return scmle.operations.controller.Controller(
                folder, verification_keys=keys
            )
        except deployment_ledger.MisuseError as error:
            raise errors.ArtifactError(
                f"cannot open the deployment: {error}"
            ) from error


class Tick(Control, group=Operation):
    """Applies new inbox files once and steps the loop."""

    name = "tick"
    help = "apply new inbox files once and step the loop"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the inbox and the keys file.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument(
            "--inbox",
            required=True,
            help="folder with batches/*.csv and labels/*.csv",
        )
        parser.add_argument(
            "--keys-file",
            help="JSON map from key id to the key that verifies it",
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Applies the inbox once and prints what happened.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        keys = (
            json.loads(pathlib.Path(args.keys_file).read_text(encoding="utf-8"))
            if args.keys_file
            else None
        )
        result = self.open(args.deploy_dir, keys).tick(args.inbox)
        print(json.dumps(result.encode()))
        return command.EXIT_OK


class Status(Control, group=Operation):
    """Shows the controller state."""

    name = "status"
    help = "show the controller state"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the controller's state.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        print(json.dumps(self.open(args.deploy_dir).status(), indent=2))
        return command.EXIT_OK


class Grant(Control, group=Operation):
    """Records a person's signed envelope."""

    name = "grant"
    help = "record a person's signed envelope"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the envelope and the key file.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("--envelope", required=True, help="envelope JSON")
        parser.add_argument(
            "--key-file",
            required=True,
            help="file with the key that verifies it (the person's)",
        )

    def execute(self, args: argparse.Namespace) -> int:
        """Records an envelope after verifying its signature.

        The signature is verified under the key from the key file.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ConfigError: If the key file cannot be read or holds no key, or
                the envelope is refused.
        """
        key = self.secret(args.key_file)
        envelope = deployment_ledger.Envelope.decode(
            json.loads(pathlib.Path(args.envelope).read_text(encoding="utf-8"))
        )
        controller = self.open(
            args.deploy_dir, {deployment_ledger.Grant.thumbprint(key): key}
        )
        try:
            controller.envelopes.grant(envelope)
        except (
            scmle.governance.envelope.RefusedError,
            deployment_ledger.MisuseError,
        ) as error:
            raise errors.ConfigError(f"envelope refused: {error}") from error
        print(json.dumps(controller.status()["envelopes"]))
        return command.EXIT_OK


class Revoke(Control, group=Operation):
    """Removes an envelope."""

    name = "revoke"
    help = "remove an envelope"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder, the envelope and the reason.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("envelope_id")
        parser.add_argument("--reason", required=True)

    def execute(self, args: argparse.Namespace) -> int:
        """Removes an envelope's authority.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).

        Raises:
            ConfigError: If the revocation is refused.
        """
        controller = self.open(args.deploy_dir)
        try:
            controller.envelopes.revoke(args.envelope_id, args.reason)
        except deployment_ledger.MisuseError as error:
            raise errors.ConfigError(f"revoke refused: {error}") from error
        print(json.dumps(controller.status()["envelopes"]))
        return command.EXIT_OK


class Halt(Control, group=Operation):
    """Stops the loop; every case is escalated."""

    name = "halt"
    help = "stop the loop; every case is escalated"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the deployment folder and the reason.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("deploy_dir")
        parser.add_argument("--reason", required=True)

    def execute(self, args: argparse.Namespace) -> int:
        """Halts the loop and prints the controller state.

        Nothing is recorded again if the loop is already halted. Only a
        recalibration that passes releases the halt.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        controller = self.open(args.deploy_dir)
        controller.loop.suspend("operator_halt", {"reason": args.reason})
        controller.loop.save()
        print(json.dumps(controller.status()))
        return command.EXIT_OK


class Deployment(command.Group):
    """Release evidence: live checks, the promotion gate, deployment records."""

    name = "deploy"
    help = "live checks of a service, the promotion gate, deployment records"
    dest = "deploy_action"


class Live(command.Action, group=Deployment):
    """Runs the health, schema, inference and security checks."""

    name = "live"
    help = "health, schema, inference and security checks"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the service, its tokens, the goldens and the identity.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("--url", required=True, help="base URL (https)")
        parser.add_argument("--token-file", required=True)
        parser.add_argument("--read-only-token-file")
        parser.add_argument("--golden", default="deploy/local/golden")
        parser.add_argument("--environment", required=True)
        parser.add_argument("--commit", required=True)
        parser.add_argument("--container-digest", required=True)
        parser.add_argument("--model-digest", required=True)
        parser.add_argument("--timeout", type=float, default=30.0)
        parser.add_argument("--output", required=True, help="results JSON")

    def execute(self, args: argparse.Namespace) -> int:
        """Runs the four live checks and writes their results JSON.

        The checks are health, schema, inference and security. The results go
        to `--output` and a name-to-passed map is printed.

        Args:
            args: The parsed command-line arguments.

        Returns:
            EXIT_OK (0) if every check passed, else EXIT_FAILED (1).
        """
        restricted = (
            self.secret(args.read_only_token_file)
            if args.read_only_token_file
            else None
        )
        target = livetests.Target(
            environment=args.environment,
            source_commit=args.commit,
            container_digest=args.container_digest,
            model_digest=args.model_digest,
            token=self.secret(args.token_file),
            base_url=args.url,
            read_only_token=restricted,
        )
        golden = parity.Goldens.load(args.golden)
        expected = parity.Goldens.read(
            pathlib.Path(args.golden) / "expected.json"
        )
        session = livetests.Session(
            fetch=livetests.Transport.open(args.url, args.timeout),
            target=target,
        )
        results = session.check(golden, expected)
        payload = [item.encode() for item in results]
        pathlib.Path(args.output).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(json.dumps({item.name: item.passed for item in results}))
        return (
            command.EXIT_OK
            if all(item.passed for item in results)
            else command.EXIT_FAILED
        )


class Gate(command.Action, group=Deployment):
    """Allows or refuses a release from its evidence."""

    name = "gate"
    help = "allow or refuse a release from its evidence"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the stage, the manifest, the key file and the output.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("stage", choices=["admit", "certify"])
        parser.add_argument("manifest", help="release manifest JSON")
        parser.add_argument("--key-file", required=True)
        parser.add_argument("--output", help="signed record (certify)")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the gate decision; a refusal returns the blocked status.

        When the decision allows the release and carries a signed record, the
        record is written to `--output` if that is given.

        Args:
            args: The parsed command-line arguments.

        Returns:
            EXIT_BLOCKED (2) if the gate refuses, else EXIT_OK (0).
        """
        key = self.secret(args.key_file)
        candidate = release.Manifest.read(args.manifest).candidate()
        # `stage` is limited by the parser to `admit` or `certify`, the two
        # constructors of a gate decision.
        decision = getattr(gate.Decision, args.stage)(candidate, key)
        print(json.dumps(decision.encode(), indent=2, sort_keys=True))
        if not decision.allowed:
            return command.EXIT_BLOCKED
        if decision.record is not None and args.output:
            decision.record.write(args.output)
        return command.EXIT_OK


class Digest(command.Action, group=Deployment):
    """Prints the digest a service reports for a version."""

    name = "model-digest"
    help = "digest a service reports for a version"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the registry, the model and the version.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("registry", help="registry directory")
        parser.add_argument("--model", required=True)
        parser.add_argument("--version", type=int, required=True)

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the digest a service running this version reports.

        Args:
            args: The parsed command-line arguments.

        Returns:
            The exit status, EXIT_OK (0).
        """
        store = registry.Registry(args.registry)
        version = store.resolve(args.model, args.version)
        print(gate.Candidate.fingerprint(store, version))
        return command.EXIT_OK


class Reconcile(command.Action, group=Deployment):
    """Compares the registry and ledger with the runtime report."""

    name = "reconcile"
    help = "compare the registry and ledger with the runtime report"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the registry, the model, the environment and the sources.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("registry", help="registry directory")
        parser.add_argument("--model", required=True)
        parser.add_argument("--environment", required=True)
        parser.add_argument(
            "--observation",
            required=True,
            help="observation JSON (Observation.encode)",
        )
        parser.add_argument(
            "--ledger", help="deployment ledger file (deployment_ledger.jsonl)"
        )
        parser.add_argument("--output", help="write the report here")

    def execute(self, args: argparse.Namespace) -> int:
        """Prints the reconciliation report; status 1 if the sources disagree.

        The report is also written to `--output` when that is given.

        Args:
            args: The parsed command-line arguments.

        Returns:
            EXIT_OK (0) if they agree, else EXIT_FAILED (1).
        """
        store = registry.Registry(args.registry)
        ledger = (
            deployment_ledger.Ledger.load(args.ledger) if args.ledger else None
        )
        seen = release.Evidence.rebuild(
            release.Evidence(path=pathlib.Path(args.observation)).load()
        )
        report = release_state.Registry(store, ledger).reconcile(
            args.model, args.environment, seen
        )
        text = json.dumps(report.encode(), indent=2, sort_keys=True)
        if args.output:
            pathlib.Path(args.output).write_text(
                text + "\n", encoding="utf-8", newline="\n"
            )
        print(text)
        return command.EXIT_OK if report.consistent else command.EXIT_FAILED


class Audit(command.Action, group=Deployment):
    """Checks a deployment record's signature."""

    name = "verify-record"
    help = "check a deployment record's signature"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the record and the key file.

        Args:
            parser: The argument parser of this action.
        """
        parser.add_argument("record")
        parser.add_argument("--key-file", required=True)

    def execute(self, args: argparse.Namespace) -> int:
        """Prints whether the record's signature verifies, with its digest.

        Args:
            args: The parsed command-line arguments.

        Returns:
            EXIT_OK (0) if the signature verifies, else EXIT_FAILED (1).
        """
        record = scmle.deploy.record.Record.read(args.record)
        valid = record.verify(self.secret(args.key_file))
        print(json.dumps({"valid": valid, "digest": record.digest()}))
        return command.EXIT_OK if valid else command.EXIT_FAILED
