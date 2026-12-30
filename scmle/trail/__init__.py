"""One traceable report from a business question to observed outcomes.

`builder.Builder.build` copies the retained records of a deployed model into
a folder and seals them as a hash-chained, signed trail; `chain.Chain.verify`
checks that folder alone; `show.Page.render` prints it. See
``docs/TRAIL.md``.
"""

import logging

logger = logging.getLogger(__name__)
