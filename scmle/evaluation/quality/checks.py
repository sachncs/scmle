"""The run's data-quality checks, read from the dataset profile (K1, K2).

These probes never check the data again: each reads the stored result of
a check the run made before training and turns it into a verdict, with
the check's own threshold.

- `Schema` (K1): the schema and constraint gate
  (`scmle.data.store.quality.Gate`). The pipeline does not run that gate
  on a project's rows, so no stored result exists to report, and the
  verdict says so rather than passing.
- `Noise` (K2): the confident-learning label-noise check
  (`scmle.data.profiling.label_noise.Check`), whose evidence the dataset
  profile keeps (`contracts.data.Portrait.evidence`).
"""

from collections.abc import Mapping
import logging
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
    assessment. The run's own refusals of unusable data (a missing target
    value, no usable column) are not the gate's rules, so passing on them
    would claim checks that were not made: the verdict is unassessable
    with that reason. Catalogue id K1, references [27] [28] of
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
    status decides (flagged fails, clear passes). A check skipped for its
    budget is skipped here with its reason; one whose data contract was
    not met is unassessable. Catalogue id K2, references [29] [30] of
    ml_testing.md.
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
        return self.issue(
            verdict.Status.FAIL if status == "flagged" else verdict.Status.PASS,
            statistic=rate,
            low=rate,
            high=rate,
            threshold=verdict.Ceiling(name="rate", value=bar),
            detail={
                "suspects": suspects,
                "rows": rows,
                "interval": [exact.low, exact.high],
                "sampled": bool(bounds.get("sampled", False)),
                "folds": measured.get("folds"),
                "method": evidence.get("method"),
            },
        )
