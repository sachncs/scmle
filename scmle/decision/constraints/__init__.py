"""Fairness as explicit constraints on a frozen rule.

Default: no constraint. A `Constraint` in the charter bounds the gap
between the groups of one attribute in the declared criterion for the frozen
decision rule. The constraint is solved on development data (group thresholds
that match the criterion's rate across groups, picking the one that
maximises net benefit); satisfaction is a claim tested once on the final
table: the upper bound of the gap must be at most `max_gap`, a point estimate
below it is not satisfaction. The bound is the largest absolute difference
over group pairs from Newcombe's hybrid score interval (Wilson intervals for
each rate), each pair at level `alpha / pairs`. Rows are taken as
independent. Groups too small for the denominator of the rate are
`not_assessable`, never passing.

When two declared criteria cannot hold together for groups whose base rates
differ (the impossibility results of Kleinberg, Mullainathan and Raghavan,
2016 and Chouldechova, 2017, recalled and not re-read) the set is refused,
naming the pair, using the measured base rates.

`rates` holds the group rates, their intervals and the feasibility check,
`satisfaction` the tests on the final table and `cuts` the group thresholds
fitted on development data.
"""

import logging

logger = logging.getLogger(__name__)
