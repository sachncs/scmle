"""The causal estimate on `C` as a registered claim of the ledger.

This glue lives outside `scmle.causal.identification` on purpose: that package
may not import the custody or confirmation APIs (an import test enforces it),
so the estimator code cannot reach `C` by itself.

The primary hypothesis is `theta = 0` for the charter's estimand, with the
strategy the selector chose from the charter and the declared DAG. It is
registered in the ledger by the hash of the charter's causal block, the
strategy, the DAG hash, the confirmation level and the exploration row count,
before the survivors are frozen. The runner receives the one frame the
confirmation releases and calls `run.identify` on it, so the estimate, the
falsification battery, the replication and the tier are computed from the same
opening that tests the bivariate family; nothing here opens `C`.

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
import datetime
import json
from pathlib import Path
from typing import Any

import pandas

import scmle.assurance.admissibility.dag
from scmle.assurance.charter import causal
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.causal.identification import attest
from scmle.causal.identification import run
from scmle.causal.identification import select
from scmle.contracts import errors
from scmle.contracts import signing

KIND = "causal_primary"
CLAIM_ID = "causal_primary_theta_zero"
CLAIM_FILE = "causal_claims.json"


def unseal(path: str | None) -> scmle.assurance.admissibility.dag.Dag | None:
    """Loads the DAG hypothesis a causal block declares, verifying its hash.

    Args:
        path: Path of the stored DAG document, or None or empty if the block
            declares none.

    Returns:
        The loaded DAG, or None if no path is given.

    Raises:
        ConfigError: If the file cannot be read, is not valid JSON, is not a
            stored DAG, or its stored hash does not match its content.
    """
    if not path:
        return None
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        return scmle.assurance.admissibility.dag.Dag.restore(document)
    except (OSError, ValueError, TypeError) as error:
        raise errors.ConfigError(
            f"cannot load the declared DAG {path}: {error}"
        ) from error


def registration(
    spec: causal.Question,
    plan: select.Plan,
    dag: scmle.assurance.admissibility.dag.Dag | None,
    error_budget: budget.Alpha,
    exploration_rows: int,
) -> confirm.Commitment:
    """Returns the claim as it is fixed before `C` is opened.

    Args:
        spec: The charter's causal block.
        plan: The identification plan; its primary strategy is part of the
            claim.
        dag: The declared DAG, or None; only its digest is registered.
        error_budget: The charter's error budget; its confirmation alpha is
            registered.
        exploration_rows: Number of exploration rows the claim was formed on.

    Returns:
        The registered claim, whose digest covers the hypothesis, the causal
        block, the strategy, the DAG digest, the confirmation alpha and the
        exploration row count.
    """
    body = {
        "hypothesis": f"{spec.estimand} of {spec.treatment} on "
        f"{spec.outcome} = 0",
        "causal": spec.encode(),
        "strategy": plan.primary,
        "dag": None if dag is None else dag.digest(),
        "alpha_confirm": str(error_budget.confirmation.alpha),
        "exploration_rows": exploration_rows,
    }
    return confirm.Commitment(
        identifier=CLAIM_ID,
        kind=KIND,
        statement=(
            f"{spec.estimand} of {spec.treatment} on {spec.outcome} differs "
            f"from zero, by {plan.primary}, under the attested assumptions"
        ),
        sha256=signing.Signer.digest(body),
    )


def jsonable(document: Mapping[str, Any]) -> dict[str, Any]:
    """Returns a JSON round trip, so the hashed document is the written one.

    Args:
        document: The document to normalize; values that JSON cannot encode
            are converted with `str`.

    Returns:
        A plain dict holding exactly what a JSON file written from the
        document would contain.
    """
    return dict(json.loads(json.dumps(document, default=str)))


def credit(
    spec: causal.Question,
    plan: select.Plan,
    charter_hash: str,
    signing_key: str | bytes | None,
) -> attest.Applied:
    """Returns which attestations count for the strategy's assumptions.

    Args:
        spec: The charter's causal block, naming the attestors and the
            attestations file.
        plan: The identification plan; its primary strategy decides which
            assumptions need attestation.
        charter_hash: The charter's hash, the scope the attestations must
            carry.
        signing_key: Key the attestations are verified with, or None for the
            configured default.

    Returns:
        The attestations accepted and rejected for the needed assumptions,
        as checked against today's date.

    Raises:
        ConfigError: If the identification plan has no primary strategy, the
            block names no attestations file, or the attestations file
            cannot be read or is malformed (wrong format version, bad
            record or two records for one assumption).
    """
    if plan.primary is None or spec.attestations is None:
        raise errors.ConfigError("the charter declares no attestations file")
    try:
        given = attest.load(spec.attestations)
    except ValueError as error:
        raise errors.ConfigError(str(error)) from error
    return attest.apply(
        spec.attestors,
        given,
        run.prerequisites(plan.primary, spec),
        charter_hash,
        datetime.datetime.now().astimezone().date().isoformat(),
        signing_key,
    )


def rig(
    spec: causal.Question,
    x: pandas.DataFrame,
    target_name: str,
    error_budget: budget.Alpha,
    *,
    dag: scmle.assurance.admissibility.dag.Dag | None = None,
    attestors: Mapping[str, str] | None = None,
    seed: int = 0,
    dag_report: Mapping[str, Any] | None = None,
    charter_hash: str | None = None,
    signing_key: str | bytes | None = None,
) -> confirm.Docket | None:
    """Returns the runner for the registered primary claim, if identified.

    Args:
        spec: The charter's causal block.
        x: Exploration rows with the outcome column (design, nuisances).
        target_name: The outcome column's name in the released frame.
        error_budget: The charter's error budget.
        dag: The declared DAG, if any.
        attestors: Assumption to named attestor.
        seed: Learner seed.
        dag_report: What the admissibility stage found about the DAG on `X`,
            copied into the identification report.
        charter_hash: The charter's hash, the scope attestations must carry;
            needed when the block names attestors.
        signing_key: Key the attestations are verified with; defaults to the
            configured `SCMLE_SIGNING_KEY`.

    Returns:
        A claim runner holding the registered primary claim and a function
        that estimates it on the frame the confirmation releases; or None
        for a charter nothing identifies: no estimate can exist, `C` is not
        opened for it, and the stage writes the refusal from `X`.

    Raises:
        ConfigError: If the block names attestors, none were supplied, and
            no charter hash was given to verify attestations against, or
            verifying them fails as in `credit`.
    """
    plan = select.select(spec, dag)
    if plan.primary is None:
        return None
    claim = registration(spec, plan, dag, error_budget, len(x))
    attestation_report: Mapping[str, Any] | None = None
    if spec.attestors and attestors is None:
        if charter_hash is None:
            raise errors.ConfigError("attestors need the charter hash")
        applied = credit(spec, plan, charter_hash, signing_key)
        attestors = applied.accepted
        attestation_report = applied.encode()

    def evaluate(
        features: pandas.DataFrame, target: pandas.Series
    ) -> confirm.Output:
        released = features.copy()
        released[target_name] = target
        outcome = run.identify(
            spec,
            x,
            released,
            error_budget,
            attestors=attestors,
            dag=dag,
            seed=seed,
            dag_checks=dag_report,
            attestation_report=attestation_report,
        )
        documents = {k: jsonable(v) for k, v in outcome.documents.items()}
        return confirm.Output(
            statuses={CLAIM_ID: str(documents[CLAIM_FILE]["status"])},
            documents=documents,
        )

    return confirm.Docket(registered=(claim,), run=evaluate)
