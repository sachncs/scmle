"""The fault-plan registry's refusals, word for word."""

import dataclasses

import pytest

from scmle.contracts import errors
from scmle.contracts import reliability
from tests.unit.test_reliability_contracts import ReliabilityContracts


class TestMutationReliability:
    """The mutation reliability tests."""

    def test_release_blocking_must_be_a_bool(self) -> None:
        with pytest.raises(errors.KindError, match=r"^blocking must be bool$"):
            dataclasses.replace(ReliabilityContracts.make_plan(), blocking=1)

    def test_an_unknown_schema_version_is_refused(self) -> None:
        with pytest.raises(
            errors.InputError,
            match=r"^unsupported fault-injection plan schema version 3; this build reads only version 2$",
        ):
            reliability.Registry.decode(
                {"schema_version": reliability.Registry.current + 1}
            )

    def test_only_a_plan_can_be_registered(self) -> None:
        with pytest.raises(errors.KindError, match=r"^plan must be Plan$"):
            reliability.Registry().register("not a plan")

    def test_evidence_must_hold_evidence_records(self) -> None:
        registry = reliability.Registry.prerelease()
        evidence = (
            ReliabilityContracts.make_evidence("process_termination"),
            "not evidence",
        )
        with pytest.raises(
            errors.KindError, match=r"^evidence must contain Evidence values$"
        ):
            registry.log(reliability.Contingency.PROCESS_DEATH, evidence)
