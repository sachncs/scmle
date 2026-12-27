"""Deterministic builders shared by the assurance golden tests."""

import dataclasses
from fractions import Fraction

from scmle.assurance.charter import causal
from scmle.assurance.charter import contracts
from scmle.assurance.charter import decision
from scmle.assurance.charter import ingest
from scmle.assurance.charter import rules
from scmle.assurance.charter import uncertainty
from scmle.assurance.framing import costs
from scmle.assurance.ledger import budget

HUMAN = (costs.Basis.HUMAN,) * 4


class Worlds:
    """Charters, cost models and other records used as inputs."""

    @staticmethod
    def tariff(c00=0.0, c01=5.0, c10=1.0, c11=0.0, low=0.05, high=0.5):
        return costs.Tariff(
            c_00=c00,
            c_01=c01,
            c_10=c10,
            c_11=c11,
            low=low,
            high=high,
            sources=HUMAN,
            basis=costs.Basis.HUMAN,
        )

    @staticmethod
    def charter(**overrides):
        values = {
            "question": "Which customers churn within 30 days?",
            "estimand": contracts.Estimand(
                kind="predictive",
                population="active subscribers in 2024",
                target="churned within 30 days of the prediction moment",
                moment="first day of each billing month",
                intercurrent=(
                    contracts.Event(
                        event="account closed", strategy="treat as outcome"
                    ),
                ),
                summary="ROC AUC",
            ),
            "unit": "customer-month",
            "population": "stated marginals: all active subscribers",
            "gates": ("leakage.skill",),
            "triggers": (
                contracts.Trigger(
                    check="leakage.skill",
                    trigger="lower bound above floor at the budgeted level",
                    action=contracts.Edict.QUARANTINE_COLUMN,
                    certificate="cert.leakage.skill",
                ),
            ),
            "sets": contracts.Sizes(confirmation=0.25, embargo=0),
            "effect": 0.2,
            "quota": 10,
            "power": 0.8,
            "budget": budget.Alpha.create(0.05, 0.1),
            "multiverse": (
                contracts.Choice(
                    name="imputation",
                    options=("median", "mice"),
                    default="median",
                ),
            ),
            "seed": 7,
        }
        values.update(overrides)
        return contracts.Charter(**values)

    @staticmethod
    def question(**changes):
        values = {
            "treatment": "coupon",
            "outcome": "spend",
            "estimand": "ATE",
            "assumptions": (
                "unconfoundedness_given:age,region",
                "positivity",
                "no_interference",
            ),
            "strategies": ("backdoor_aipw",),
            "controls": (causal.Control(kind="outcome", variable="prior"),),
            "strata": ("region",),
            "sensitivity": causal.Confounding(
                benchmark="strongest_observed", strength=1.0
            ),
        }
        values.update(changes)
        return causal.Question(**values)

    @staticmethod
    def experiment():
        return decision.Experiment(
            unit="user",
            primary="conversion",
            assignment=0.5,
            delta=0.005,
            tolerance=0.01,
            limit=1000,
            promotion=Fraction(1, 50),
            rollback=Fraction(1, 100),
            guardrails=(
                decision.Guardrail(
                    name="latency", margin=20.0, low=0, high=500
                ),
            ),
        )

    @staticmethod
    def layer():
        return decision.Layer(
            model=decision.Policy(
                unit="EUR per case",
                cost=2.0,
                gates=decision.Gates(clip=20.0, penalty=0.01),
            ),
            fairness=(
                decision.Constraint(
                    attribute="sex",
                    criterion="equal_opportunity",
                    gap=0.05,
                    mechanism="group_thresholds",
                    attestation="legal",
                ),
            ),
            rollout=Worlds.experiment(),
        )

    @staticmethod
    def ingestion():
        return ingest.Ingestion(
            queries=100,
            scanned=10_000,
            seconds=60.0,
            features=50,
            entity=ingest.Entity(
                fields=(
                    ingest.Attribute(name="name", fuzzy=True),
                    ingest.Attribute(name="zip"),
                ),
                passes=(ingest.Pass(field="zip"),),
            ),
            reconcile=ingest.Expectation(
                tables=(
                    ingest.Totals(
                        view="orders",
                        rows=10,
                        sums=(ingest.Total(column="amount", total=55.0),),
                    ),
                )
            ),
        )

    @staticmethod
    def full():
        base = Worlds.charter()
        estimand = dataclasses.replace(
            base.estimand, kind="causal", causal=Worlds.question()
        )
        return Worlds.charter(
            estimand=estimand,
            costs=Worlds.tariff(),
            rules=rules.Procedure(stability=True),
            decision=Worlds.layer(),
            purpose="known_entity_future",
            ingest=Worlds.ingestion(),
            uncertainty=uncertainty.Uncertainty(
                limit=5, slices=("region",), confirmatory=True
            ),
        )
