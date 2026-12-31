"""Feature synthesis through the as-of view.

A fixed grammar, Deep Feature Synthesis style: ten primitives over the rows of
a related table in declared windows, parent-attribute lookups, and depth-2
nesting (an aggregate of per-row aggregates of a grandchild table). The
grammar, the windows and the cap `B_feat` are declared; the family size is
fixed before exploration and every kept feature is registered in the ledger
as a `synthesized` hypothesis, so the multiplicity the ledger corrects for
is the multiplicity that exists.

The package never touches a table. It receives `View` objects and asks
them for the rows visible at each target row's cutoff; `tests` hold it to
that by checking its imports. Label-free filters (constant, mostly missing,
duplicate of an earlier feature) run first; they use no labels, and nothing
here reads the target.

`grammar` declares the sources, routes and proposals, `evaluation` the
primitives and the cases they are folded over, and `selection` the label-free
gates, the provenance table and the ledger registration.
"""

import logging

logger = logging.getLogger(__name__)
