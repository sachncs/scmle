"""Statistical leakage tests: suspicion, never proof.

Statistics cannot separate a leak from a strong legitimate predictor, so every
result here is a suspicion for a person (or a certified gate) to weigh against
provenance. All tests read the exploration set `X` only. Each test
returns a `Check` for the hypothesis ledger.

Tests
-----
1. Single-feature skill against a permutation null. A small tree
   (`max_leaf_nodes` leaves) is fitted on one feature, with cross-fitted
   (out-of-fold) predictions. Skill is the out-of-fold ROC AUC (macro
   one-vs-rest for more than two classes) or R^2 for a continuous target. The
   null is the same procedure on `B` permutations of the target, permuted
   within groups or consecutive time blocks when given, and the p-value is
   `(1 + #{null >= observed}) / (B + 1)`, the exact permutation p-value for
   randomly drawn permutations (Phipson and Smyth, 2010, Stat. Appl. Genet.
   Mol. Biol. 9(1): the formula was read in the arXiv version, 1603.05766).
   A one-sided lower confidence bound on the skill comes from a bootstrap of
   the out-of-fold predictions (clustered by group when groups are given).
   Folds share training rows, so the interval is approximate; its coverage is
   not claimed, only the measured size and recall of the decision rule.
   A feature is a *suspect* when the p-value is at most `alpha` AND the
   lower bound exceeds the plausibility ceiling `skill`, and only
   when there are enough rows (otherwise `low_power`, never a suspect).
2. Conditional permutation test. The feature is permuted within strata of the
   other admitted features, then the same single-feature skill is compared
   with its permuted distribution. The strata are the leaves of a small tree
   that predicts the feature from the others, a
   crude estimate of its conditional distribution. This follows the idea of
   Berrett, Wang, Barber and Samworth (2020, JRSS-B 82(1): 175-197, the
   conditional permutation test: permute the feature in a way that respects
   its dependence on the other covariates). It is a simplification: strata
   instead of their MCMC sampler of permutations, and it has not been
   validated against the paper's sampler. That the paper's abstract
   describes the method was verified; the equivalence of this
   approximation was not.
3. Missingness as leakage. When values are recorded only for some outcomes,
   the missing-value indicator is tested against the target (binned to
   quartiles when continuous) with Fisher's exact test for a 2x2 table with
   an expected count below 5, otherwise Pearson's chi-square without
   continuity correction, plus Cramer's V.

Guarantees
----------
Under exchangeability within the permutation blocks, the permutation
p-value is valid, so the rate of calling a signal-free feature a suspect is
at most `alpha`, and in practice far lower because the lower bound must also
clear the ceiling. Nothing is claimed about power against leaks weaker than
the ceiling. The measured operating characteristics are in the certificate
(`benchmarks.qualification.f4_certify`); until a current certificate passes,
`Config.adjudicate` is descriptive and decisions are demoted to warnings.
"""

import logging

from scmle.assurance.admissibility.leakage.assessment import Assessment
from scmle.assurance.admissibility.leakage.assessment import Assessments
from scmle.assurance.admissibility.leakage.conditional import Conditional
from scmle.assurance.admissibility.leakage.fitting import Blocks
from scmle.assurance.admissibility.leakage.fitting import Fitting
from scmle.assurance.admissibility.leakage.kinds import Categorical
from scmle.assurance.admissibility.leakage.kinds import Continuous
from scmle.assurance.admissibility.leakage.kinds import Target
from scmle.assurance.admissibility.leakage.missingness import Missingness
from scmle.assurance.admissibility.leakage.settings import BINARY_CLASSES
from scmle.assurance.admissibility.leakage.settings import CERTIFIED
from scmle.assurance.admissibility.leakage.settings import CONDITIONAL
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.assurance.admissibility.leakage.settings import DETECTOR_ID
from scmle.assurance.admissibility.leakage.settings import EXPECTED_FISHER
from scmle.assurance.admissibility.leakage.settings import LEAK_DEFECTS
from scmle.assurance.admissibility.leakage.settings import MAX_LEVELS
from scmle.assurance.admissibility.leakage.settings import MIN_CLASSES
from scmle.assurance.admissibility.leakage.settings import MIN_STRATUM_ROWS
from scmle.assurance.admissibility.leakage.settings import MISSING
from scmle.assurance.admissibility.leakage.settings import SKILL
from scmle.assurance.admissibility.leakage.settings import Splits
from scmle.assurance.admissibility.leakage.settings import TARGET_BINS
from scmle.assurance.admissibility.leakage.settings import TASKS
from scmle.assurance.admissibility.leakage.skill import Skill

logger = logging.getLogger(__name__)

__all__ = [
    "BINARY_CLASSES",
    "CERTIFIED",
    "CONDITIONAL",
    "DETECTOR_ID",
    "EXPECTED_FISHER",
    "LEAK_DEFECTS",
    "MAX_LEVELS",
    "MIN_CLASSES",
    "MIN_STRATUM_ROWS",
    "MISSING",
    "SKILL",
    "TARGET_BINS",
    "TASKS",
    "Assessment",
    "Assessments",
    "Blocks",
    "Categorical",
    "Conditional",
    "Config",
    "Continuous",
    "Fitting",
    "Missingness",
    "Skill",
    "Splits",
    "Target",
]
