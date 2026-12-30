"""Fairness audits on AIF360 metrics, with intervals, power and refusals.

Every fairness metric is AIF360's (plan/responsible_ml_plan.md decision
L2); this package adds the bootstrap interval, the C19 power rule, the
decision against a named threshold, and named refusals where AIF360 has no
method (decision L3). Each test is a `holistic.probe.Probe` registered by
its catalogue id (plan/research/ml_testing.md section 2.3). The package is
named equity only while `evaluation/fairness.py` still exists (wave R2
renames it to fairness).
"""

import logging

logger = logging.getLogger(__name__)
