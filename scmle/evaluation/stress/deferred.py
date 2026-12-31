"""The benchmark studies the owner defers to the baseline-last phase.

Two catalogue rows are benchmark studies, not tests of one project's
model: I4 (natural-shift benchmarks: TableShift, WILDS, Shifts, TabReD)
and M5 (benchmark placement: TabArena and AMLB folds, critical-difference
diagrams). Benchmarks and timings run only once all development is done
(the baseline-last phase), so neither runs in a project. Each is
registered so its matrix cell is honest: when its group is declared it
reads `skipped` with that reason, never a pass.
"""

import logging
from typing import ClassVar

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Deferred(probe.Probe):
    """The intermediate base of a benchmark study deferred to baseline-last.

    It declares no ids; a subclass names the study in `study`.

    Attributes:
        study: What the deferred study measures.
    """

    cost = verdict.Cost.OPTIN
    passes = 0.0
    study: ClassVar[str]

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reports the study as skipped, deferred to the baseline-last phase.

        Args:
            inputs: The evaluation data (not read).

        Returns:
            The skipped verdict with the deferral as its reason.
        """
        del inputs
        return self.issue(
            verdict.Status.SKIPPED,
            reason=f"{self.study} is a benchmark timing, deferred by the "
            "owner to the baseline-last phase",
        )


class Benchmarks(Deferred):
    """I4: the natural-shift benchmarks, deferred to the baseline-last phase.

    TableShift's 15 tasks, Shifts weather and TabReD time splits, with the
    accuracy-on-the-line fit and the rank agreement of random and time
    splits. Opt-in group `shift`. Catalogue id I4, references [171] [10]
    [172] [173] of ml_testing.md.
    """

    name = "shift_benchmarks"
    ids = ("I4",)
    axis = verdict.Axis.SHIFT
    citations = ("[171]", "[10]", "[172]", "[173]")
    study = "the natural-shift benchmark study (I4)"


class Placement(Deferred):
    """M5: benchmark placement, deferred to the baseline-last phase.

    TabArena and AMLB fixed folds with Friedman-Nemenyi critical
    differences and Elo, failures first. Opt-in group `comparison`.
    Catalogue id M5, references [203] [204] [205] [206] of ml_testing.md.
    """

    name = "benchmark_placement"
    ids = ("M5",)
    axis = verdict.Axis.REPRODUCIBILITY
    citations = ("[203]", "[204]", "[205]", "[206]")
    study = "benchmark placement (M5)"
