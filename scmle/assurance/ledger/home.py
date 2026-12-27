"""The ledger home: where each data identity keeps its budget across runs.

The anchored exploration ledger of a data identity (`ledger.Anchor`) and
its decision streams and opened confirmation folds (the `Account` of
`scmle.pipeline.stages.modes`) live in one folder per identity under the
ledger home, ``<home>/<identity>/``. The home is independent of every
output folder, so pointing a project at another output folder, or deleting
one, does not reset the budget of the data it analyses.

Where the home is (`Home.locate`): the folder a project configures
(`Config.home`), else `$SCMLE_LEDGER_HOME`, else ``ledgers`` beside the
register of spent confirmation sets (`usage.Register.store`: under
`$SCMLE_STATE`, ``$XDG_STATE_HOME/scmle`` or ``~/.local/state/scmle`` by
default). The default is per user and per machine, like that register: the
spent confirmation sets and the spent exploration wealth are the two records
a fresh output folder must not forget, so they are kept together, and
pointing `$SCMLE_CONFIRMATIONS` at a folder of its own (as a test does) moves
the ledger home beside it.
"""

from collections.abc import Mapping
import logging
import os
from pathlib import Path

from scmle.assurance.ledger import usage

logger = logging.getLogger(__name__)

# Environment variable naming the ledger home itself.
VARIABLE = "SCMLE_LEDGER_HOME"
# The ledger home's folder beside the confirmation register.
NAME = "ledgers"


class Home:
    """Locates the ledger home (module docstring, "Where the home is")."""

    @classmethod
    def locate(
        cls,
        configured: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> Path:
        """Gives the ledger home.

        Args:
            configured: The folder the project configures, or None.
            environ: The environment variables; `os.environ` when omitted.

        Returns:
            `configured`, else `$SCMLE_LEDGER_HOME`, else `NAME` beside the
            confirmation register (`usage.Register.store`), with ``~``
            expanded.
        """
        variables = os.environ if environ is None else environ
        if configured:
            found = Path(configured).expanduser()
        elif variables.get(VARIABLE):
            found = Path(variables[VARIABLE]).expanduser()
        else:
            found = usage.Register.store(variables).parent / NAME
        logger.debug("the ledger home is %s", found)
        return found
