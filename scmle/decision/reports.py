"""The decision layer's report files for a charter run.

Built once from the locked test set after the frozen rule exists, inside
`Assessment`:

* `policy_value.json`: off-policy value of the frozen rule from a randomized
  log in the test rows (`data.action` holds the logged 0/1
  action and `data.propensity` the recorded probability that action 1
  was taken).
  The estimator is self-normalised IPW with the charter's clip, support and
  effective-sample-size gates; the reward is the 0/1 outcome indicator of the
  positive class. Without both columns the file says `not_assessable`; no
  propensity is ever estimated here.
* the fairness satisfaction test for every declared constraint, once, on the
  same rows (`satisfy`, upper bound of the gap against `max_gap`).
* `rollout_design.json`: the rollout plan, its hash, the fixed-horizon
  sample size for the planned improvement, the expected sample number of
  the anytime-valid test by simulation, and the level the decision budget
  would assign to the first experiment. No experiment ran, so there is no
  assignment or decision to log.
* `rollout_decisions.jsonl`: the hash-chained decision log, holding one row,
  the registration of the rollout plan. Experiment assignments and e-process
  snapshots are written to it by whoever runs the rollout, not by this run.
* `decision_threshold.json` and `net_benefit.json`: the frozen threshold rule
  and the net benefit of the rule on the locked rows, as their own files.
* `decision_report.json`: the cost model hash, the threshold and net benefit
  already computed, the three results above and what each does not show.

The hashes of the four files that carry a result (threshold, net benefit,
policy value, rollout design) are appended to the custody log as one
`decision_files` event right after they are written, so `claims verify` can
tell an edited, removed or added file from the registration. A file that does
not exist (no rollout plan, say) is registered as absent.

Costs, margins and propensities are inputs. Nothing here is gated on a file
that did not pass its own declared gates.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy
import pandas

from scmle.assurance.charter import contracts
import scmle.assurance.charter.decision
from scmle.contracts import errors
from scmle.contracts import signing
from scmle.decision import design
from scmle.decision import ope
from scmle.decision import rollout
from scmle.decision.constraints import satisfaction

logger = logging.getLogger(__name__)

NOT_ASSESSABLE = "not_assessable"
ESTIMATOR = "snips"
SIMULATION_RUNS = 200
FIRST_EXPERIMENT = "design-1"
THRESHOLD_FILE = "decision_threshold.json"
NET_BENEFIT_FILE = "net_benefit.json"
POLICY_FILE = "policy_value.json"
DESIGN_FILE = "rollout_design.json"
DECISION_FILES = (THRESHOLD_FILE, NET_BENEFIT_FILE, POLICY_FILE, DESIGN_FILE)
REPORT_VERSION = 2
"""Layout of `decision_report.json`. Version 2 writes the single-word keys of
the net benefit (`everyone`, `useful`) and satisfaction (`gap`, `estimate`,
`upper`, `small`) records it holds."""
REGISTRATION_EVENT = "decision_files"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Folder:
    """The directory holding a run's decision files.

    Attributes:
        path: The directory.
    """

    path: Path

    def digest(self, name: str) -> str | None:
        """Hash of a JSON file's canonical content, None if absent.

        The same SHA-256 of the canonical JSON as the claim ledger's `digest`;
        the decision package does not import the ledger (f11 gate B10).

        Args:
            name: The JSON file's name in the folder.

        Returns:
            The content digest, or None if the file does not exist.

        Raises:
            ValueError: If the file is not a JSON object.
        """
        path = Path(self.path) / name
        if not path.exists():
            return None
        body = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            raise errors.InputError(f"{path.name} is not a JSON object")
        return hashlib.sha256(signing.Signer.canonicalise(body)).hexdigest()

    def hashsums(self) -> dict[str, str | None]:
        """The hash of each of the four decision files, None where absent.

        Returns:
            A mapping from decision file name to its content digest, or None
            for a file that does not exist.
        """
        return {name: self.digest(name) for name in DECISION_FILES}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Analysis:
    """The one-shot tests of a charter's decision layer on the test rows.

    Attributes:
        layer: The charter's decision layer, whose off-policy rules and
            fairness constraints apply.
    """

    layer: scmle.assurance.charter.decision.Layer

    def value(
        self,
        actions: numpy.ndarray,
        outcome: numpy.ndarray,
        logged: numpy.ndarray | None,
        propensity: numpy.ndarray | None,
    ) -> dict[str, Any]:
        """Off-policy value of the frozen rule, or why there is none.

        Args:
            actions: The probability that the rule takes action 1, one per
                row.
            outcome: The observed outcome, one per row.
            logged: The action taken in the log (0 or 1), or None if there is
                no randomized log.
            propensity: The probability with which the logged action was
                taken, or None.

        Returns:
            The estimate (a refused one, without value or interval, when the
            support or effective-sample-size gate fails) with its row count,
            reward definition and assumptions, or a record whose status is
            not assessable and says why when the log is missing or its
            propensities and actions are invalid.
        """
        if logged is None or propensity is None:
            return {
                "status": NOT_ASSESSABLE,
                "reason": "no randomized log: data.action and "
                "data.propensity are both needed; propensities are never "
                "estimated here",
            }
        p = numpy.asarray(propensity, dtype=float)
        a = numpy.asarray(logged, dtype=float)
        if (
            not numpy.isfinite(p).all()
            or ((p <= 0) | (p >= 1)).any()
            or not numpy.isin(a, (0.0, 1.0)).all()
        ):
            return {
                "status": NOT_ASSESSABLE,
                "reason": "propensities must lie strictly between 0 and 1 "
                "and the logged action must be 0 or 1",
            }
        log = ope.Bandits(
            actions=a.astype(numpy.intp),
            rewards=numpy.asarray(outcome, dtype=float),
            behaviour=numpy.column_stack([1.0 - p, p]),
            target=numpy.column_stack([1.0 - actions, actions]),
        )
        rules = self.layer.model.gates
        found = log.evaluate(
            ESTIMATOR,
            clip=rules.clip,
            propensity=rules.propensity,
            ess=rules.ess,
        )
        logger.info("policy value %s", found.status)
        return {
            **found.encode(),
            "rows": len(log.actions),
            "reward": "1 if the positive class occurred",
            "assumptions": [
                "the log was randomized with the recorded probabilities",
                "the rule was frozen before these outcomes were read",
            ],
        }

    def fairness(
        self,
        features: pandas.DataFrame,
        outcome: numpy.ndarray,
        actions: numpy.ndarray,
        alpha: float,
    ) -> list[dict[str, Any]]:
        """The satisfaction test for each declared constraint.

        Args:
            features: The test rows, holding each constrained attribute.
            outcome: The observed outcome, one per row.
            actions: The rule's actions (0 or 1), one per row.
            alpha: Significance level of each satisfaction test.

        Returns:
            One record per constraint, in declaration order: the test result,
            or a not-assessable status if the attribute is not a column.
        """
        out = []
        for item in self.layer.fairness:
            if item.attribute not in features.columns:
                out.append(
                    {
                        "attribute": item.attribute,
                        "status": NOT_ASSESSABLE,
                        "reason": "the attribute is not a column of the test "
                        "rows",
                    }
                )
                continue
            found = satisfaction.Satisfaction.satisfy(
                outcome,
                actions,
                features[item.attribute].to_numpy(),
                item,
                alpha,
            )
            out.append({"attribute": item.attribute, **found.encode()})
        return out


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Summary:
    """The rollout design and the summary file of a charter run.

    Attributes:
        charter: The charter, supplying the cost model, unit and plan.
    """

    charter: contracts.Charter

    def plan(
        self, rate: float
    ) -> tuple[dict[str, Any], rollout.Journal] | None:
        """The rollout plan's design record and its one-row decision log.

        Args:
            rate: The baseline rate of the positive outcome.

        Returns:
            The design record (plan hash, first experiment level, budget and,
            where the base rate leaves room for the minimum effect, the fixed
            horizon and expected sample number) with a decision log holding
            the registration, or None if the charter has no rollout plan.
        """
        layer = self.charter.decision
        plan = layer.rollout if layer is not None else None
        if layer is None or plan is None:
            return None
        digest = hashlib.sha256(
            signing.Signer.canonicalise(plan.encode())
        ).hexdigest()
        record: dict[str, Any] = {
            "plan": plan.encode(),
            "plan_hash": digest,
            "base_rate": rate,
            "first_experiment_level": float(plan.promotion) / 2.0,
            "budget": plan.budget().encode(),
            "ran": False,
            "note": "design only: no experiment has run, so there is no "
            "assignment or decision; the first level shown is illustrative",
        }
        if rate > 0.0 and rate + plan.delta < 1.0:
            control = design.Control(rate=rate)
            record["fixed_horizon_rows"] = control.size(
                plan.delta,
                alpha=float(plan.promotion),
                power=self.charter.power,
            )
            record["expected_sample_number"] = control.simulate(
                plan, plan.delta, SIMULATION_RUNS, self.charter.seed
            )
        else:
            record["fixed_horizon_rows"] = None
            record["expected_sample_number"] = None
            record["note"] += (
                "; the base rate leaves no room for delta_min, so no sample "
                "size was computed"
            )
        log = rollout.Journal()
        log.append(
            "registered",
            {"plan_hash": digest, "charter_hash": self.charter.digest},
        )
        return record, log

    def report(
        self,
        decision: Mapping[str, Any] | None,
        benefit: Mapping[str, Any] | None,
        value: Mapping[str, Any],
        fairness: list[dict[str, Any]],
        plan: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """The summary file.

        Args:
            decision: The decision record, or None.
            benefit: The net-benefit record, or None.
            value: The off-policy value record.
            fairness: The fairness records.
            plan: The rollout design record, or None.

        Returns:
            The summary document: the cost model hash, unit, threshold, the
            net benefit record, the status of the policy value (with its file
            name), the fairness records, the rollout plan hash (marked as not
            run) and the limits of the analysis.
        """
        charter = self.charter
        model = charter.costs
        return {
            "schema_version": REPORT_VERSION,
            "cost_model_hash": None if model is None else model.digest,
            "unit": None
            if charter.decision is None
            else charter.decision.model.unit,
            "threshold": None
            if decision is None
            else decision.get("threshold"),
            "net_benefit": None if benefit is None else dict(benefit),
            "policy_value": {
                "status": value.get("status"),
                "file": "policy_value.json",
            },
            "fairness": fairness,
            "rollout": None
            if plan is None
            else {"plan_hash": plan["plan_hash"], "ran": False},
            "limits": [
                "costs, margins and propensities are inputs, not findings",
                (
                    "the rule and the fairness bounds were fixed before these "
                    "rows were read; each test ran once"
                ),
                "legal admissibility of group thresholds is an attestation",
            ],
        }
