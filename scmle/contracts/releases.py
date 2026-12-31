"""The stored release-state file shared by its writer and its readers.

`scmle.deploy.release_state` writes the file next to the registry and
`scmle.trail` reads its retained copy back; both sit in the same layer, so
the file's name and format version live here, below them.
"""

import logging

logger = logging.getLogger(__name__)

FILE = "release_state.json"
FORMAT = 1
