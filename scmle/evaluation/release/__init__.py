"""Evidence-backed release evaluation for declared task policies.

This package evaluates release evidence; it does not calculate metrics or
diagnostics. A caller supplies the outputs produced by those algorithms and
the evaluator applies the thresholds and evidence references declared by a
``Criteria``. Unknown inputs and incomplete evidence fail closed.

`verdict.Verdict.assess` applies a policy (through
`assessment.Assessment`) and the default release gate set of
plan/research/ml_testing.md section 3.2 (through `gating.Gating`, over the
holistic coverage matrix), and the `guard` classes add the independent
holistic-assessment, fault, attestation and evidence-signature gates.
"""

import logging

logger = logging.getLogger(__name__)
