"""Typed, versioned project specification (pydantic).

`kinds` holds the task kinds and the literal choices, `graph` the derived
feature graph, `equity` the fairness section, `holistic` the assurance
section, `sections` the other configuration sections and `config` the
configuration itself with the rules that span sections.
"""

import logging

from scmle.contracts.tasks.config import Config
from scmle.contracts.tasks.config import CONFIG_VERSION
from scmle.contracts.tasks.config import FAIRNESS_WEIGHT
from scmle.contracts.tasks.config import FAST_BUDGET_SECONDS
from scmle.contracts.tasks.config import REWEIGHING
from scmle.contracts.tasks.equity import Fairness
from scmle.contracts.tasks.graph import Derivation
from scmle.contracts.tasks.graph import GRAPH_VERSION
from scmle.contracts.tasks.graph import Node
from scmle.contracts.tasks.holistic import Assurance
from scmle.contracts.tasks.holistic import Extended
from scmle.contracts.tasks.holistic import Gates
from scmle.contracts.tasks.kinds import DatasetModality
from scmle.contracts.tasks.kinds import STANDARD_TASKS
from scmle.contracts.tasks.kinds import Task
from scmle.contracts.tasks.kinds import TaskRequest
from scmle.contracts.tasks.sections import Candidates
from scmle.contracts.tasks.sections import Dataset
from scmle.contracts.tasks.sections import Problem
from scmle.contracts.tasks.sections import Resources
from scmle.contracts.tasks.sections import Search
from scmle.contracts.tasks.sections import Section
from scmle.contracts.tasks.sections import Selection
from scmle.contracts.tasks.sections import Stacking
from scmle.contracts.tasks.sections import Strategies
from scmle.contracts.tasks.sections import Threshold
from scmle.contracts.tasks.sections import Validation

logger = logging.getLogger(__name__)

__all__ = [
    "CONFIG_VERSION",
    "FAIRNESS_WEIGHT",
    "FAST_BUDGET_SECONDS",
    "GRAPH_VERSION",
    "REWEIGHING",
    "STANDARD_TASKS",
    "Assurance",
    "Candidates",
    "Config",
    "Dataset",
    "DatasetModality",
    "Derivation",
    "Extended",
    "Fairness",
    "Gates",
    "Node",
    "Problem",
    "Resources",
    "Search",
    "Section",
    "Selection",
    "Stacking",
    "Strategies",
    "Task",
    "TaskRequest",
    "Threshold",
    "Validation",
]
