"""The run's data-quality checks, read from the dataset profile (K1, K2).

These probes never check the data again: each reads the stored result of
a check the run made before training and turns it into a verdict, with
the check's own threshold.

- `Schema` (K1): the schema and constraint gate
  (`scmle.data.store.quality.Gate`). The pipeline does not run that gate
  on a project's rows, so no stored result exists to report, and the
  verdict says so rather than passing. It is outside the leakage gate
  (`holistic.gates.Leakage`) for that reason.
- `Noise` (K2): the confident-learning label-noise check
  (`scmle.data.profiling.label_noise.Check`), whose evidence the dataset
  profile keeps (`contracts.data.Portrait.evidence`).
"""

from collections.abc import Mapping
import logging
import math
from typing import Any

from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)

# The `observation` key of the label-noise evidence
# (`label_noise.Noise.attest`).
OBSERVATION = "label_noise"


class Schema(probe.Probe):
    """K1: the schema and constraint gate, which the pipeline does not run.

    The catalogue's K1 is the existing `data.store.quality.Gate` (schema,
    freshness, row count, nulls, completeness, keys, range and membership
    rules, each with a declared policy). It runs when data are processed
    through `scmle.data.store.processing` with a gate; the pipeline admits
    a project's rows without one, and no gate report reaches the
    assessment. What the pipeline does run is not the gate's rules:

    - the profile's quality notes (`pipeline.inspection.Findings`:
      dropped and mostly missing columns, duplicate rows, inconsistent
      labels, class balance) describe the rows but check no declared
      rule, and nothing in a project's config declares column types,
      ranges, levels, null limits, keys or freshness for them to check;
    - the run's refusals of unusable data (a missing target value, a
      configured column absent, no usable column) stop the run before any
      verdict exists, so a verdict never sees them fail;
    - the leakage screen and the charter's admission checks are K5-K7 and
      admissibility, not schema and constraint rules.

    Passing on any of them would claim checks that were not made, so the
    verdict is unassessable with that reason, and the leakage gate leaves
    K1 out rather than stay unassessable on every run (docs/EVALUATION.md,
    "The default release gates"). Catalogue id K1, references [27] [28] of
    ml_testing.md.
    """

    name = "quality_schema"
    ids = ("K1",)
    axis = verdict.Axis.DATA
    cost = verdict.Cost.CHEAP
    citations = ("[27]", "[28]")
    passes = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """States that no quality gate result exists to report.

        Args:
            inputs: The evaluation data (not read).

        Returns:
            The unassessable verdict naming the missing gate.
        """
        del inputs
        return self.refuse(
            "no quality gate ran on this project's rows: the pipeline runs "
            "no data.store.quality.Gate (schema, freshness, rows, nulls, "
            "completeness, keys, range and membership rules), so there is "
            "no stored result to report"
        )


class Noise(probe.Probe):
    """K2: the run's confident-learning label-noise check.

    The check (`label_noise.Check.inspect`) flags development rows whose
    label a model that never saw them contradicts confidently, and calls
    the labels noisy when the flagged share reaches its finding rate
    (`label_noise.NOTE_RATE`, stored as `minimum_finding_rate`). The
    verdict reads that evidence: the flagged share is the statistic, its
    Clopper-Pearson interval is reported beside it, and the check's own
    status decides (flagged fails, clear passes). The check flags a share
    that reaches the rate (`>=`), while a `verdict.Ceiling` is breached
    only strictly above its value, so the stored ceiling is the largest
    float below `minimum_finding_rate` (`math.nextafter`): it is breached
    exactly when the check flags, at the rate itself included, and any
    re-derivation from the stored statistic agrees with the status. A
    check skipped for its
    budget is skipped here with its reason; one whose data contract was
    not met is unassessable. Catalogue id K2, references [29] [30] of
    ml_testing.md.

    What a fail means: the check scores each row by a model that never
    saw it, so it flags a label that disagrees with the features however
    the disagreement arose. Labels drawn as `1[signal + e > 0]` with `e`
    of the signal's scale disagree with the noiseless rule `1[signal > 0]`
    on a quarter of the rows; the tests' planted problems call `e` label
    noise (`tests/planted.Draw.label`), and from the rows alone it cannot
    be told apart from an outcome that is random given the features. So a
    fail says the labels contradict what the features predict on more
    than `minimum_finding_rate` of the rows, which is what a project must
    review before trusting its scores. The golden project is such a table
    (`e` of scale 1): 52 of its 200 labels (0.26) are off the rule, and
    31 of its 160 development rows are flagged, 0.194 with interval
    [0.136, 0.264]. Its fail is that noise found, not a false alarm.
    Confident learning reads such noise low rather than high (over 20
    seeded draws of 160 such rows, the flagged share averaged 0.18
    against the 0.25 drawn), and the bar does not decide it: 31 of 160
    against 0.05 has a one-sided binomial p of 9e-11.
    """

    name = "quality_labels"
    ids = ("K2",)
    axis = verdict.Axis.DATA
    cost = verdict.Cost.CHEAP
    citations = ("[29]", "[30]")
    tasks = diagnostics.CLASSIFICATION
    passes = 0.0

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Reads the label-noise evidence of the dataset profile.

        Args:
            inputs: The evaluation data, with the dataset profile.

        Returns:
            Fail when the check flagged the labels, pass when it cleared
            them; skipped when the check was skipped for its budget;
            unassessable without a profile, without the check's evidence
            (it needs a numeric feature) or when it was not evaluated.
        """
        if inputs.profile is None:
            return self.refuse(
                "no dataset profile reached the assessment, so the "
                "label-noise check's result is not known"
            )
        found = [
            dict(item)
            for item in inputs.profile.evidence
            if item.get("observation") == OBSERVATION
        ]
        if not found:
            return self.refuse(
                "the label-noise check did not run: it needs a numeric "
                "feature column"
            )
        return self.read(found[-1])

    def read(self, evidence: Mapping[str, Any]) -> verdict.Verdict:
        """Turns one label-noise evidence record into a verdict.

        Args:
            evidence: The stored evidence (`label_noise.Noise.attest`).

        Returns:
            The verdict, as `assess` describes.
        """
        status = str(evidence.get("status", ""))
        measured = dict(evidence.get("metrics", {}))
        if status == "skipped":
            return self.issue(
                verdict.Status.SKIPPED,
                reason=f"budget: {measured.get('reason', '')}",
            )
        if status not in {"flagged", "clear"}:
            return self.refuse(
                "the label-noise check was not evaluated: "
                f"{measured.get('error', status)}"
            )
        bounds = dict(evidence.get("sample_bounds", {}))
        rows = int(bounds.get("rows_checked", 0))
        suspects = int(measured.get("suspect_rows", 0))
        rate = float(measured.get("suspect_rate", 0.0))
        bar = float(
            dict(evidence.get("thresholds", {}))["minimum_finding_rate"]
        )
        exact = probe.Interval.exact(suspects, rows)
        # The check flags rate >= bar; Ceiling breaches on low > value, so
        # the value just below the bar makes both the same rule.
        below = math.nextafter(bar, -math.inf)
        return self.issue(
            verdict.Status.FAIL if status == "flagged" else verdict.Status.PASS,
            statistic=rate,
            low=rate,
            high=rate,
            threshold=verdict.Ceiling(name="rate", value=below),
            detail={
                "suspects": suspects,
                "rows": rows,
                "interval": [exact.low, exact.high],
                "sampled": bool(bounds.get("sampled", False)),
                "folds": measured.get("folds"),
                "method": evidence.get("method"),
            },
        )
