"""Capability contracts for pre-training support decisions.

The registry is deliberately independent from model adapters. A planner can
ask whether a complete capability is eligible before it constructs a model,
loads an optional dependency, or starts training.

`axes` holds what a capability is declared along, `declarations` the
family, environment and capability records, `catalog` the registered
declarations and their resource checks and `registry` the registry.
"""

import logging

from scmle.contracts.capabilities.axes import Evaluation
from scmle.contracts.capabilities.axes import Explainability
from scmle.contracts.capabilities.axes import Fairness
from scmle.contracts.capabilities.axes import Family
from scmle.contracts.capabilities.axes import Inference
from scmle.contracts.capabilities.axes import Modality
from scmle.contracts.capabilities.axes import Status
from scmle.contracts.capabilities.axes import Uncertainty
from scmle.contracts.capabilities.declarations import Capability
from scmle.contracts.capabilities.declarations import Coordinate
from scmle.contracts.capabilities.declarations import Declaration
from scmle.contracts.capabilities.declarations import Environment
from scmle.contracts.capabilities.declarations import FAMILIES
from scmle.contracts.capabilities.declarations import Reason
from scmle.contracts.capabilities.declarations import Resources
from scmle.contracts.capabilities.declarations import UnsupportedError
from scmle.contracts.capabilities.registry import Registry
from scmle.contracts.capabilities.registry import VERSION

logger = logging.getLogger(__name__)

__all__ = [
    "FAMILIES",
    "VERSION",
    "Capability",
    "Coordinate",
    "Declaration",
    "Environment",
    "Evaluation",
    "Explainability",
    "Fairness",
    "Family",
    "Inference",
    "Modality",
    "Reason",
    "Registry",
    "Resources",
    "Status",
    "Uncertainty",
    "UnsupportedError",
]
