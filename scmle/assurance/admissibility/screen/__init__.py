"""Leakage screen with multiplicity control, for runs with or without a charter.

This replaces the fixed-cutoff profiler heuristics (an association of 0.98 or
a missingness score of 0.9, with no error control) by a test whose false-alarm
behaviour is stated and measured. It reads the training rows it is given (a
run without a charter has no custody, so those are the development rows; a
charter run passes the exploration set `X`) and never the final test set.

Procedure, for every candidate column `j` (the family has `m` members):

1. Single-feature skill. A cross-fitted (out-of-fold) ridge smoother of the
   outcome on one column (a piecewise-linear basis on `KNOTS` quantile knots
   for a numeric column, a level per category, and an indicator for missing
   values) gives a held-out ROC AUC (macro one-vs-rest for more than two
   classes) or R^2. The p-value is `(b + 1) / (B + 1)`, `b` counting
   permutations of the outcome whose skill is at least the observed one
   (Phipson and Smyth, 2010, Stat. Appl. Genet. Mol. Biol. 9(1)). The outcome
   is permuted within groups or within consecutive time blocks when they are
   given. The folds do not depend on the outcome, so the observed statistic
   and every permuted one are produced by the same procedure and the p-value
   is exact under exchangeability within the permutation strata.
2. Missingness, for a column with gaps, by two tests. (a) The missing-value
   indicator against the outcome (quartile bins for a continuous outcome)
   with Cramer's V. Without groups or time blocks the p-value is Fisher's
   exact test (2x2 table with an expected count below 5) or Pearson's
   chi-square; with them it is the permutation scheme above, because a
   chi-square p-value ignores dependence between rows of one group.
   (b) Record purity: the share of the commonest outcome class among the
   rows where the value is recorded, against the same permutation null. This
   sees a value captured only for some outcomes even when most rows are blank
   (a Titanic body number is recorded for 9 percent of passengers, all of
   whom died), which V, measured over all rows, cannot.
2b. Echo (`Echo.forecast`): a column read as the target itself, with no fit:
   the share of rows where it spells the class, or `1 - SSE / SST` for a
   number. Formed only when the two marginals allow it to pass the ceiling,
   so a legitimate predictor on its own scale raises no hypothesis; it finds
   a field recorded after the outcome (the label with a tenth garbled, the
   number plus noise) whose skill stays under the skill ceiling.
2c. Records (`records`), with analytic p-values. Target mean: a numeric
   column on the target's scale, grouped by its own levels and by its runs
   along the most telling other column's order, tested by the lower tail of
   `F(G, nu)` for being a more precise group mean of the target than that
   mean's sampling noise allows a column that never read the outcomes.
   Duplication: every row (not the subsample) is counted, in a run every
   row the split saw (`Vetting.vet`'s `counted`), and the
   records seen twice are tested against the most a sample from any population
   holds given those seen once and three times (`E[f2]^2 <= 1.5 E[f1]
   E[f3]`), so a table's natural duplicates set its own allowance. Both
   ceilings are that honest limit (`NATURAL`).
3. Multiplicity. All `m` p-values (skill, echo, missingness and record
   tests) form one family adjusted by Benjamini and Yekutieli (2001, Ann.
   Statist. 29:1165) at level `alpha`, exactly
   (`scmle.assurance.ledger.multiplicity`).
   The number of permutations is raised until the smallest reachable p-value
   `1 / (B + 1)` can pass the rank-1 threshold `alpha / (m * H_m)`; if that
   needs more than `MAX_PERMUTATIONS` the screen says so and flags nothing.
   A column whose p-value can no longer fall below the largest threshold
   `alpha / H_m` stops early; the step-up decisions are identical to those of
   the full run, because such a p-value can never be rejected and sorts last.
   A hypothesis whose observed statistic is not above its ceiling cannot be
   a suspect (step 4), so it draws no permutations and enters the step with
   p = 1 (`Pending.sift`): a larger p-value is still valid, so the control
   below is kept, and a wide table without a strong column needs no
   permutation work.
   For classes a column's skill is first bounded by its ties (`Problem.reach`:
   a positive and a negative row of one value in one fold can only tie), and
   a column bounded at or below the skill ceiling is not fitted at all; it
   enters the step as `Pending.sift` would leave it, so a wide table of sparse
   columns with many classes is proposed within its time share. Before
   that, a column whose skill is bounded at or below the ceiling under
   every pairing with the outcome (`Orbit.peak`, read from the column,
   the folds and the class counts, which no permutation changes) is left
   out of the family: the family is then chosen before the pairing is
   seen, so the permutation p-values of its members stay exact and the
   step keeps its level over them, while a smaller `m` needs fewer
   permutations (Internet-Advertisements: 28 of 1,558 columns stay).
4. Suspect. A column is a *suspect* only when its test is rejected by step 3
   AND the one-sided lower confidence bound of its effect size is above the
   pre-registered ceiling (`skill_ceiling` or `association_ceiling`). The
   bound is a bootstrap of the out-of-fold predictions (or of the rows for
   V), clustered by group, and an exact Clopper-Pearson bound for the purity
   share. Significance alone is not leakage: strong legitimate predictors are
   significant.

What is guaranteed
------------------
Conditional on the model and fold choices above, and on exchangeability of
the outcome within the permutation strata, the Benjamini-Yekutieli step
controls the false discovery rate of the *significant* list at `alpha` times
the share of true nulls, under arbitrary dependence between columns. Under
the global null (no column is associated with the outcome) this is the
probability of at least one false alarm, at most `alpha`. The suspect list is
a subset of the significant list, so its false discoveries cannot exceed those
of the significant list, which is why a suspect may block a run without a
certificate (the certificates, `screen_certificates.json` from
`benchmarks.qualification.screen_certify`, are evidence about recall and
false flags on real tables). Without gates (`Scanner.screen` called
directly) every suspect is reported as a warning with its p-values.

What is not guaranteed
----------------------
The screen cannot distinguish a legitimate strong predictor from a leak
without provenance: a suspect is a suspicion, never proof. Bootstrap bounds on
cross-fitted scores are approximate (folds share training rows), so no exact
coverage is claimed. Rows are subsampled to `MAX_ROWS`, topped up to `SCARCE`
rows of each rare class (`Subsample.draw`), which costs power for effects below
the ceiling, not size. The Fisher and chi-square p-values used
without groups or time blocks assume independent rows. Skill is measured one
column at a time with a smooth basis (a date as days, free text by its
commonest words), and jointly for each pair of two-level columns while
there are no more pairs than columns, so a leak spread over more columns,
or over two columns with more levels, is not seen. Wide tables pay in
power: the more columns, the more permutations a rejection needs. A run
without a charter has no custody, so the training rows are all the screen
fits; the duplication test alone also counts the test rows' records when
the run passes them (`Vetting.vet`'s `counted`). It says nothing about
rows it never saw.

In a run (`Vetting.vet`) every suspect may block: a suspect is significant
after the Benjamini-Yekutieli step over permutation p-values, whose
false-alarm control holds for any rows that can be shuffled within their
groups or time blocks, and its effect bound exceeds the pre-registered
ceiling. What a clean result means is measured on the run's own rows: the
probe screens a copy with one planted column per leak type
(`plants.Plants`), with the same settings, structure and budget, and the
report records which plants were found, so a run states the kinds of leak
the screen would have missed there. The published certificates are evidence
about the screen, reported in the notes; they decide nothing.
"""

import logging

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen.association import Missing
from scmle.assurance.admissibility.screen.association import Recorded
from scmle.assurance.admissibility.screen.fitting import Bootstrap
from scmle.assurance.admissibility.screen.fitting import Column
from scmle.assurance.admissibility.screen.fitting import Folds
from scmle.assurance.admissibility.screen.fitting import Problem
from scmle.assurance.admissibility.screen.fitting import Strata
from scmle.assurance.admissibility.screen.hypotheses import Echo
from scmle.assurance.admissibility.screen.hypotheses import Pending
from scmle.assurance.admissibility.screen.hypotheses import Proposal
from scmle.assurance.admissibility.screen.hypotheses import Skill
from scmle.assurance.admissibility.screen.pairing import Pair
from scmle.assurance.admissibility.screen.permutation import Permutations
from scmle.assurance.admissibility.screen.planning import Account
from scmle.assurance.admissibility.screen.planning import Certificates
from scmle.assurance.admissibility.screen.planning import Demand
from scmle.assurance.admissibility.screen.planning import Probe
from scmle.assurance.admissibility.screen.planning import Scope
from scmle.assurance.admissibility.screen.planning import Shape
from scmle.assurance.admissibility.screen.planning import Subsample
from scmle.assurance.admissibility.screen.records import Declarations
from scmle.assurance.admissibility.screen.records import Encodings
from scmle.assurance.admissibility.screen.records import Table
from scmle.assurance.admissibility.screen.report import Finding
from scmle.assurance.admissibility.screen.report import Refusal
from scmle.assurance.admissibility.screen.report import Screen
from scmle.assurance.admissibility.screen.report import Trial
from scmle.assurance.admissibility.screen.scanner import Scanner
from scmle.assurance.admissibility.screen.settings import BATCH
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES
from scmle.assurance.admissibility.screen.settings import BOUND_SECONDS
from scmle.assurance.admissibility.screen.settings import Budget
from scmle.assurance.admissibility.screen.settings import COLUMN_SECONDS
from scmle.assurance.admissibility.screen.settings import Cost
from scmle.assurance.admissibility.screen.settings import DATED
from scmle.assurance.admissibility.screen.settings import DATED_DEFECT
from scmle.assurance.admissibility.screen.settings import DATED_ID
from scmle.assurance.admissibility.screen.settings import DECLARED
from scmle.assurance.admissibility.screen.settings import DETECTOR_ID
from scmle.assurance.admissibility.screen.settings import DETECTORS
from scmle.assurance.admissibility.screen.settings import DRAW_SECONDS
from scmle.assurance.admissibility.screen.settings import DUPLICATION
from scmle.assurance.admissibility.screen.settings import ECHO
from scmle.assurance.admissibility.screen.settings import ENCODING
from scmle.assurance.admissibility.screen.settings import FIT_SECONDS
from scmle.assurance.admissibility.screen.settings import FITS_PER_SECOND
from scmle.assurance.admissibility.screen.settings import HELD
from scmle.assurance.admissibility.screen.settings import HYPOTHESES
from scmle.assurance.admissibility.screen.settings import KNOTS
from scmle.assurance.admissibility.screen.settings import LATE
from scmle.assurance.admissibility.screen.settings import MAX_CERTIFIED_CLASSES
from scmle.assurance.admissibility.screen.settings import MAX_PERMUTATIONS
from scmle.assurance.admissibility.screen.settings import MAX_ROWS
from scmle.assurance.admissibility.screen.settings import MECHANISM_DEFECTS
from scmle.assurance.admissibility.screen.settings import MIN_CLASSES
from scmle.assurance.admissibility.screen.settings import MISSING
from scmle.assurance.admissibility.screen.settings import NATURAL
from scmle.assurance.admissibility.screen.settings import PAIR_LEVELS
from scmle.assurance.admissibility.screen.settings import PURITY
from scmle.assurance.admissibility.screen.settings import READ_SECONDS
from scmle.assurance.admissibility.screen.settings import RECORD_SECONDS
from scmle.assurance.admissibility.screen.settings import RIDGE
from scmle.assurance.admissibility.screen.settings import ROWS
from scmle.assurance.admissibility.screen.settings import SCAN_SECONDS
from scmle.assurance.admissibility.screen.settings import SCREEN_SHARE
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.admissibility.screen.settings import Statistic
from scmle.assurance.admissibility.screen.settings import STORE_PATH
from scmle.assurance.admissibility.screen.settings import Target
from scmle.assurance.admissibility.screen.settings import TIME_BLOCKS
from scmle.assurance.admissibility.screen.settings import TOLERANCE
from scmle.assurance.admissibility.screen.settings import WAY_SECONDS
from scmle.assurance.admissibility.screen.settings import WORD
from scmle.assurance.admissibility.screen.settings import WORDS
from scmle.assurance.admissibility.screen.vetting import Lateness
from scmle.assurance.admissibility.screen.vetting import Vetting
from scmle.assurance.admissibility.screen.workload import Workload
from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import trace
from scmle.assurance.ledger import budget
from scmle.contracts import errors

__all__ = [
    "BATCH",
    "BINARY_CLASSES",
    "BOUND_SECONDS",
    "COLUMN_SECONDS",
    "DATED",
    "DATED_DEFECT",
    "DATED_ID",
    "DECLARED",
    "DETECTORS",
    "DETECTOR_ID",
    "DRAW_SECONDS",
    "DUPLICATION",
    "ECHO",
    "ENCODING",
    "FITS_PER_SECOND",
    "FIT_SECONDS",
    "HELD",
    "HYPOTHESES",
    "KNOTS",
    "LATE",
    "MAX_CERTIFIED_CLASSES",
    "MAX_PERMUTATIONS",
    "MAX_ROWS",
    "MECHANISM_DEFECTS",
    "MIN_CLASSES",
    "MISSING",
    "NATURAL",
    "PAIR_LEVELS",
    "PURITY",
    "READ_SECONDS",
    "RECORD_SECONDS",
    "RIDGE",
    "ROWS",
    "SCAN_SECONDS",
    "SCREEN_SHARE",
    "SKILL",
    "STORE_PATH",
    "TIME_BLOCKS",
    "TOLERANCE",
    "WAY_SECONDS",
    "WORD",
    "WORDS",
    "Account",
    "Bootstrap",
    "Budget",
    "Certificates",
    "Column",
    "Cost",
    "Declarations",
    "Demand",
    "Echo",
    "Encodings",
    "Finding",
    "Folds",
    "Lateness",
    "Missing",
    "Pair",
    "Pending",
    "Permutations",
    "Probe",
    "Problem",
    "Proposal",
    "Recorded",
    "Refusal",
    "Scanner",
    "Scope",
    "Screen",
    "Shape",
    "Skill",
    "Statistic",
    "Strata",
    "Subsample",
    "Table",
    "Target",
    "Trial",
    "Vetting",
    "Workload",
    "budget",
    "certificates",
    "errors",
    "leakage",
    "plants",
    "trace",
]

logger = logging.getLogger(__name__)
