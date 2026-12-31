"""The closed loop and its escalation code cannot import custody.

Modules of the loop (`scmle.governance.loop`, `escalation`, `never_list`,
`deployment_ledger`) and its monitors (`scmle.monitoring.sequential_tests`,
`labels`) may not import the custody package, the vault, the splitters module
or the orchestrator, directly or through any scmle module they import. A
sealed set therefore reaches them only as a callable handed over by a person's
attested request (`Loop.reopen`), never through an import.
"""

import pytest
from test_exploration_imports import ExplorationImports

MODULES = (
    "scmle.governance.loop",
    "scmle.governance.escalation",
    "scmle.governance.never_list",
    "scmle.governance.deployment_ledger",
    "scmle.monitoring.sequential_tests",
    "scmle.monitoring.labels",
)


class TestLoopImports:
    """The loop imports tests."""

    @pytest.mark.parametrize("module", MODULES)
    def test_no_loop_module_imports_custody_directly(self, module):
        for name in ExplorationImports.imported_modules(
            ExplorationImports.source_of(module)
        ):
            assert not ExplorationImports.forbidden(name), (
                f"{module} imports {name}"
            )

    @pytest.mark.parametrize("module", MODULES)
    def test_no_loop_module_reaches_custody_through_its_imports(self, module):
        for name, trail in ExplorationImports.closure(module).items():
            assert not ExplorationImports.forbidden(name), " -> ".join(trail)
