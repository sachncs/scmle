"""Fairness audits and mitigations on AIF360, with intervals and refusals.

Every fairness metric and mitigation AIF360 supports is AIF360's
(plan/responsible_ml_plan.md decisions L1 and L2); this package adds the
bootstrap interval, the C19 power rule, the decision against a named
threshold, and named refusals where AIF360 has no method (decision L3).
In-house code fills only AIF360's gaps (survival, intervals around AIF360
numbers, mitigation for multiclass and regression), and each such class
names its gap. Each test is a `holistic.probe.Probe` registered by its
catalogue id (plan/research/ml_testing.md section 2.3). AIF360 is imported
only through `holistic.library.Library`, so no deep-learning backend
enters the process.
"""

import logging

logger = logging.getLogger(__name__)
