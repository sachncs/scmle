"""The causal estimate on `C` as a registered claim of the ledger.

This glue lives outside `scmle.causal.identification` on purpose: that package
may not import the custody or confirmation APIs (an import test enforces it),
so the estimator code cannot reach `C` by itself.

The primary hypothesis is `theta = 0` for the charter's estimand, with the
strategy the selector chose from the charter and the declared DAG. It is
registered in the ledger by the hash of the charter's causal block, the
strategy, the DAG hash, the confirmation level and the exploration row count,
before the survivors are frozen. The runner receives the one frame the
confirmation releases and calls `Identification.identify` on it, so the
estimate, the falsification battery, the replication and the tier are computed
from the same opening that tests the bivariate family; nothing here opens `C`.

The five report files returned by `identify` are handed back to the ledger,
which writes their hashes into the confirmation row and so into the ledger
head. Subgroup hypotheses (charter format 9) are part of the registration:
the hash of the charter's causal block, which lists the declared levels, is
fixed before `C` opens. `identify` estimates the effect in each declared
subgroup on the released rows and adjusts the family by Holm's step-down at
the primary level; the result is reported in `identification_report.json`
and summarised in `causal_claims.json`, and it does not change the tier. The
replication over `strata` stays a falsifier that can only lower the tier.

Attestors (charter format 9) are named in the causal block, and the signed
attestations are read from the file it names before `C` opens. An attestation
counts only if its attestor is listed for that assumption, its scope is this
charter's hash, it is valid today and its signature verifies under the
signing key (`scmle.causal.identification.attest`); what was accepted and why
the rest was not goes into `causal_claims.json`. A charter that names no
attestors still reports `unverified` ("no named attestor"), and so does one
whose attestations do not verify; the estimate and its interval are reported
either way.
"""

from collections.abc import Mapping
import dataclasses
import datetime
import json
import logging
from pathlib import Path
from typing import Any
from typing import Self

import pandas

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.causal.identification import attest
from scmle.causal.identification import select
from scmle.causal.identification.run import analysis
from scmle.contracts import errors
from scmle.contracts import signing

logger = logging.getLogger(__name__)

KIND = "causal_primary"
IDENTIFIER = "causal_primary_theta_zero"
FILE = "causal_claims.json"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Claim:
    """The charter's primary causal claim, as it is fixed before `C` opens.

    Attributes:
        spec: The charter's causal block.
        plan: The identification plan; its primary strategy is part of the
            claim.
        alpha: The charter's error budget; its confirmation alpha is
            registered.
        dag: The declared DAG, or None; only its digest is registered.
    """

    spec: causal.Question
    plan: select.Plan
    alpha: budget.Alpha
    dag: scmle.assurance.admissibility.dag.Dag | None = None

    @staticmethod
    def unseal(
        path: str | None,
    ) -> scmle.assurance.admissibility.dag.Dag | None:
        """Loads the DAG hypothesis a causal block declares, verifying its hash.

        Args:
            path: Path of the stored DAG document, or None or empty if the
                block declares none.

        Returns:
            The loaded DAG, or None if no path is given.

        Raises:
            ConfigError: If the file cannot be read, is not valid JSON, is not
                a stored DAG, or its stored hash does not match its content.
        """
        if not path:
            return None
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            return scmle.assurance.admissibility.dag.Dag.restore(document)
        except (OSError, ValueError, TypeError) as error:
            logger.debug("the declared DAG could not be loaded: refused")
            raise errors.ConfigError(
                f"cannot load the declared DAG {path}: {error}"
            ) from error

    @classmethod
    def identified(
        cls,
        spec: causal.Question,
        alpha: budget.Alpha,
        dag: scmle.assurance.admissibility.dag.Dag | None = None,
    ) -> Self | None:
        """Returns the claim the charter identifies, if any strategy does.

        Args:
            spec: The charter's causal block.
            alpha: The charter's error budget.
            dag: The declared DAG, if any.

        Returns:
            The claim with the selector's plan, or None for a charter nothing
            identifies: no estimate can exist and `C` is not opened for it.
        """
        plan = select.Plan.select(spec, dag)
        if plan.primary is None:
            logger.info("no strategy identifies the causal claim")
            return None
        logger.info("causal claim identified by %s", plan.primary)
        return cls(spec=spec, plan=plan, alpha=alpha, dag=dag)

    def commitment(self, rows: int) -> confirm.Commitment:
        """Returns the claim as it is registered before `C` is opened.

        Args:
            rows: Number of exploration rows the claim was formed on.

        Returns:
            The registered claim, whose digest covers the hypothesis, the
            causal block, the strategy, the DAG digest, the confirmation alpha
            and the exploration row count.
        """
        spec = self.spec
        body = {
            "hypothesis": f"{spec.estimand} of {spec.treatment} on "
            f"{spec.outcome} = 0",
            "causal": spec.encode(),
            "strategy": self.plan.primary,
            "dag": None if self.dag is None else self.dag.digest(),
            "alpha_confirm": str(self.alpha.confirmation.alpha),
            "exploration_rows": rows,
        }
        return confirm.Commitment(
            identifier=IDENTIFIER,
            kind=KIND,
            statement=(
                f"{spec.estimand} of {spec.treatment} on {spec.outcome} "
                f"differs from zero, by {self.plan.primary}, under the "
                "attested assumptions"
            ),
            sha256=signing.Signer.digest(body),
        )

    def credit(self, scope: str, key: str | bytes | None) -> attest.Applied:
        """Returns which attestations count for the strategy's assumptions.

        Args:
            scope: The charter's hash, the scope the attestations must carry.
            key: Key the attestations are verified with, or None for the
                configured default.

        Returns:
            The attestations accepted and rejected for the needed assumptions,
            as checked against today's date.

        Raises:
            ConfigError: If the identification plan has no primary strategy,
                the block names no attestations file, or the attestations file
                cannot be read or is malformed (wrong format version, bad
                record or two records for one assumption).
        """
        spec = self.spec
        primary = self.plan.primary
        if primary is None or spec.attestations is None:
            logger.debug("no attestations file is declared: refused")
            raise errors.ConfigError(
                "the charter declares no attestations file"
            )
        try:
            given = attest.Attestation.load(spec.attestations)
        except ValueError as error:
            logger.debug("the attestations file is malformed: refused")
            raise errors.ConfigError(str(error)) from error
        return attest.Applied.apply(
            spec.attestors,
            given,
            select.STRATEGIES[primary].prerequisites(spec),
            scope,
            datetime.datetime.now().astimezone().date().isoformat(),
            key,
        )

    def docket(
        self,
        x: pandas.DataFrame,
        column: str,
        *,
        attestors: Mapping[str, str] | None = None,
        seed: int = 0,
        checks: Mapping[str, Any] | None = None,
        scope: str | None = None,
        key: str | bytes | None = None,
    ) -> confirm.Docket:
        """Returns the runner for the registered claim.

        Args:
            x: Exploration rows with the outcome column (design, nuisances).
            column: The outcome column's name in the released frame.
            attestors: Assumption to named attestor; None credits the signed
                attestations the block names.
            seed: Learner seed.
            checks: What the admissibility stage found about the DAG on `X`,
                copied into the identification report.
            scope: The charter's hash, the scope attestations must carry;
                needed when the block names attestors.
            key: Key the attestations are verified with; defaults to the
                configured `SCMLE_SIGNING_KEY`.

        Returns:
            A claim runner holding the registered claim and a function that
            estimates it on the frame the confirmation releases.

        Raises:
            ConfigError: If the block names attestors, none were supplied, and
                no charter hash was given to verify attestations against, or
                verifying them fails as in `credit`.
        """
        attestations: Mapping[str, Any] | None = None
        if self.spec.attestors and attestors is None:
            if scope is None:
                logger.debug("attestors named without a charter hash: refused")
                raise errors.ConfigError("attestors need the charter hash")
            applied = self.credit(scope, key)
            attestors = applied.accepted
            attestations = applied.encode()
        runner = Runner(
            claim=self,
            x=x,
            column=column,
            attestors=attestors,
            seed=seed,
            checks=checks,
            attestations=attestations,
        )
        return confirm.Docket(registered=(self.commitment(len(x)),), run=runner)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Runner:
    """Estimates a registered claim on the frame the confirmation releases.

    Attributes:
        claim: The registered claim.
        x: Exploration rows with the outcome column.
        column: The outcome column's name in the released frame.
        attestors: Assumption to the accepted attestor, or None.
        seed: Learner seed.
        checks: What the admissibility stage found about the DAG on `X`.
        attestations: The encoded attestation decision, or None.
    """

    claim: Claim
    x: pandas.DataFrame
    column: str
    attestors: Mapping[str, str] | None
    seed: int
    checks: Mapping[str, Any] | None
    attestations: Mapping[str, Any] | None

    @staticmethod
    def jsonable(document: Mapping[str, Any]) -> dict[str, Any]:
        """Returns a JSON round trip, so the hashed document is the written one.

        Args:
            document: The document to normalize; values that JSON cannot
                encode are converted with `str`.

        Returns:
            A plain dict holding exactly what a JSON file written from the
            document would contain.
        """
        return dict(json.loads(json.dumps(document, default=str)))

    def __call__(
        self, features: pandas.DataFrame, target: pandas.Series
    ) -> confirm.Output:
        """Estimates the claim on the released rows.

        Args:
            features: The released feature columns.
            target: The released outcome.

        Returns:
            The claim's status and the five report documents.
        """
        released = features.copy()
        released[self.column] = target
        claim = self.claim
        outcome = analysis.Identification(
            spec=claim.spec,
            x=self.x,
            budget=claim.alpha,
            dag=claim.dag,
            seed=self.seed,
            checks=self.checks,
        ).identify(
            released,
            attestors=self.attestors,
            attestations=self.attestations,
        )
        documents = {k: self.jsonable(v) for k, v in outcome.documents.items()}
        logger.info("causal claim estimated on the released rows")
        return confirm.Output(
            statuses={IDENTIFIER: str(documents[FILE]["status"])},
            documents=documents,
        )
