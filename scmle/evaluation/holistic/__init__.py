"""Holistic evaluation: every responsible-ML test as one verdict.

Each test of plan/research/ml_testing.md section 2 (correctness, behaviour,
fairness, evasion, poisoning, extraction, privacy, explainability, shift,
calibration, data, slices, reproducibility, reporting) is a `probe.Probe`
subclass registered by catalogue id. It runs inside the existing diagnostic
suite and ends in a `verdict.Verdict`: pass, fail, unassessable, skipped,
truncated or optout, with the deciding statistic, its interval, the named
threshold, the multiplicity family and the citations. The coverage matrix,
multiplicity corrections and default release gates read these verdicts.
"""

import logging

logger = logging.getLogger(__name__)
