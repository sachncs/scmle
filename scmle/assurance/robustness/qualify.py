"""Runs the stability and shift checks on `X` for a charter run.

This is the wiring between the robustness package and a charter run. It reads
the exploration view and, when the data spec names one, a deployment sample;
it never touches `C`, and it does not open `F` (the final-test set is opened
by the final evaluation only, so the forward check is reported as not run
here; `forward.Forward.check` opens `F`, once).

Certificates are shipped with the package
(`scmle/certificates/f6_certificates.json`). When the file is missing,
unreadable or stale for the current code, the checks are descriptive: a
`fragile` finding is a warning, not a quarantine.

The stability verdicts are reported. They remove findings from the
confirmation family only through the pre-registered second stage
(`prefilter.Prefilter`), which runs this module between exploration and
the opening of `C` when the charter's rules ask for it.
"""

from collections.abc import Sequence
import dataclasses
import logging
from pathlib import Path

import numpy
import pandas

from scmle.assurance.admissibility import qualify
from scmle.assurance.charter import contracts
from scmle.assurance.detectors import certificates
from scmle.assurance.robustness import coverage
from scmle.assurance.robustness import forward
from scmle.assurance.robustness import multiverse
from scmle.assurance.robustness import periods
from scmle.assurance.robustness import shift
from scmle.assurance.robustness import stability

logger = logging.getLogger(__name__)

F6_STORE = "f6_certificates.json"
BUDGET_SECONDS = 60.0
MAX_FINDINGS = 50
MAX_BOOTSTRAP = 100
MAX_CURVE_PERMUTATIONS = 200
MIN_PERMUTATIONS = 99
MAX_PERMUTATIONS = 499
MAX_REFERENCE_ROWS = 20000
TEMPORAL_SKIP = (
    "F is the final test set, which only the final evaluation opens; "
    "the forward check was not run in this stage"
)
STATIC_SKIP = "the data are not temporal: no forward check"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Robustness:
    """What the robustness checks found on `X`.

    Attributes:
        grid: The specification grid, or None when stability was not run.
        applicable: Declared choices the estimator could vary.
        findings: One stability verdict per surviving finding.
        stability_note: Why stability was not run, or an empty string.
        notes: Choices or options that were declared and not run.
        shift: The comparison with the deployment sample.
        coverage: Subgroup coverage rows.
        forward: The forward check (skipped in a run).
        gate: Whether a current certificate lets stability act.
        classifier: Gate status of the classifier test.
        kernel: Gate status of the kernel test.
        store_note: Why no certificate store was used, or an empty string.
        rule: The survival rule the verdicts used.
        note: Why the rule is descriptive, or an empty string.
        drift: Each time period of `X` against the first.
    """

    grid: multiverse.Grid | None
    applicable: tuple[contracts.Choice, ...]
    findings: tuple[stability.Stability, ...]
    stability_note: str
    notes: tuple[str, ...]
    shift: shift.Shift
    coverage: tuple[coverage.Cell, ...]
    forward: forward.Forward
    gate: certificates.Authority
    classifier: certificates.Authority
    kernel: certificates.Authority
    store_note: str
    rule: stability.Thresholds = stability.DEFAULT_RULE
    note: str = ""
    drift: periods.Periods = periods.UNTIMED

    @property
    def fragile(self) -> tuple[str, ...]:
        """The names of the findings whose verdict is `fragile`."""
        return tuple(
            f.name for f in self.findings if f.status == stability.FRAGILE
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stage:
    """The robustness checks of a charter run on `X`, before `C` opens.

    Attributes:
        features: Exploration features.
        codes: Encoded exploration target.
        survivors: Columns of the findings that survived exploration.
        multiclass: Whether the target has more than two classes; the
            stability estimator is a rank correlation, so such findings are
            not evaluated.
        choices: The charter's multiverse.
        seed: Charter seed.
        permutations: Charter permutation count, capped per test.
        strata: Group or block labels for resampling and permuting.
        reference: Deployment sample, or None.
        candidates: Feature columns compared with the reference; those not
            in `features` are skipped.
        sensitive: Columns whose subgroup coverage is reported; those not in
            `features` are skipped.
        temporal: Whether the data have a time column; only the wording of
            the skipped forward check depends on it.
        directory: Folder of the certificate store, for tests.
        budget: Seconds allowed for the whole multiverse, divided equally
            among the chosen findings.
        rule: Survival thresholds; any but the certified default is
            descriptive (see `authorize`).
    """

    features: pandas.DataFrame
    codes: pandas.Series
    survivors: Sequence[str]
    multiclass: bool
    choices: Sequence[contracts.Choice]
    seed: int
    permutations: int
    strata: numpy.ndarray | None = None
    reference: pandas.DataFrame | None = None
    candidates: Sequence[str] = ()
    sensitive: Sequence[str] = ()
    temporal: bool = False
    directory: Path | None = None
    budget: float = BUDGET_SECONDS
    rule: stability.Thresholds = stability.DEFAULT_RULE

    def authorize(
        self, store: certificates.Store | None
    ) -> tuple[certificates.Authority, str]:
        """Decides whether the stability verdicts may gate.

        The certificate was measured for `stability.DEFAULT_RULE` only, so
        any other rule is descriptive: its verdicts are reported and never
        gate.

        Args:
            store: The certificate store, or None.

        Returns:
            The stability gate and why the rule is descriptive (or an empty
            string).
        """
        if self.rule == stability.DEFAULT_RULE:
            return stability.Assessment.adjudication(store), ""
        logger.info("stability rule differs from the certified one")
        return certificates.Authority.DESCRIPTIVE, (
            "the chartered stability thresholds differ from the certified "
            "rule: the verdicts are descriptive"
        )

    def triage(
        self, grid: multiverse.Grid, notes: tuple[str, ...]
    ) -> tuple[str, list[str], tuple[str, ...]]:
        """Chooses the findings whose stability is assessed.

        Args:
            grid: The specification grid.
            notes: Notes so far.

        Returns:
            Why stability is not run (an empty string when it is), the
            findings to assess (the first `MAX_FINDINGS` survivors; none
            when stability is not run) and the notes, with one more when
            survivors were cut.
        """
        survivors = self.survivors
        reason = ""
        if self.multiclass:
            reason = (
                "the target has more than two classes: findings use "
                "Kruskal-Wallis and the rank-correlation stability estimator "
                "does not apply"
            )
        elif not survivors:
            reason = "no finding survived exploration"
        elif len(grid.specs) < stability.MIN_SPECS:
            reason = (
                f"the declared choices give {len(grid.specs)} specification(s) "
                f"this estimator can vary; at least {stability.MIN_SPECS} are "
                "needed, so no finding can be called stable"
            )
        chosen = list(survivors)[:MAX_FINDINGS]
        if len(survivors) > MAX_FINDINGS:
            notes = (
                *notes,
                (
                    f"only the first {MAX_FINDINGS} of {len(survivors)} "
                    "findings were assessed"
                ),
            )
        if reason:
            logger.info("stability not run: %s", reason)
        return reason, [] if reason else chosen, notes

    def examine(
        self,
        chosen: Sequence[str],
        grid: multiverse.Grid,
        gate: certificates.Authority,
    ) -> tuple[stability.Stability, ...]:
        """Assesses the stability of each chosen finding.

        The specification-curve test uses at most `MAX_CURVE_PERMUTATIONS`
        of the charter's permutations.

        Args:
            chosen: Columns of the findings to assess.
            grid: The specification grid.
            gate: Whether a current certificate lets stability act.

        Returns:
            One verdict per chosen finding, in order.
        """
        share = self.budget / max(len(chosen), 1)
        curve = min(self.permutations, MAX_CURVE_PERMUTATIONS)
        codes = self.codes.to_numpy(dtype=float)
        return tuple(
            stability.Assessment(
                name=name,
                values=self.features[name].to_numpy(dtype=float),
                codes=codes,
                grid=grid,
                seed=self.seed,
                rule=self.rule,
                bootstrap=MAX_BOOTSTRAP,
                strata=self.strata,
                permutations=curve,
                gate=gate,
            ).run(budget=share)
            for name in chosen
        )

    def compare(
        self, store: certificates.Store | None
    ) -> tuple[shift.Shift, certificates.Authority, certificates.Authority]:
        """Compares the exploration rows with the deployment sample.

        The charter permutation count is clamped to
        `MIN_PERMUTATIONS`..`MAX_PERMUTATIONS`.

        Args:
            store: The certificate store, or None.

        Returns:
            The comparison on at most `MAX_REFERENCE_ROWS` rows of each side,
            and the gates of the classifier and the kernel test.
        """
        digest = shift.Comparison.fingerprint()
        classifier, kernel = (
            certificates.Authority.DESCRIPTIVE
            if store is None
            else store.status(detector, digest, shift.DEFECT_TYPE)
            for detector in (shift.C2ST_ID, shift.MMD_ID)
        )
        features = self.features
        sample = features[[c for c in self.candidates if c in features.columns]]
        reference = self.reference
        found = shift.Shift.assess(
            sample.head(MAX_REFERENCE_ROWS),
            None if reference is None else reference.head(MAX_REFERENCE_ROWS),
            self.seed,
            permutations=min(
                max(self.permutations, MIN_PERMUTATIONS), MAX_PERMUTATIONS
            ),
            classifier=classifier,
            kernel=kernel,
        )
        return found, classifier, kernel

    def represent(self) -> tuple[coverage.Cell, ...]:
        """Reports the subgroup coverage of the sensitive columns.

        Returns:
            The coverage rows, against the deployment shares when the sample
            holds the column.
        """
        reference = self.reference
        rows: list[coverage.Cell] = []
        for name in self.sensitive:
            if name not in self.features.columns:
                continue
            deployment = (
                coverage.Cell.shares(reference[name])
                if reference is not None and name in reference.columns
                else None
            )
            rows.extend(
                coverage.Cell.represent(self.features[name], deployment)
            )
        return tuple(rows)

    def run(self) -> Robustness:
        """Assesses survivor stability and the shift to a deployment sample.

        Returns:
            The stability verdicts of the findings `triage` chooses (none,
            and `stability_note` says why, when it chooses none), the shift
            test, the subgroup coverage, a skipped forward check and the
            gates.
        """
        loaded = qualify.Shelf.load(F6_STORE, self.directory)
        gate, note = self.authorize(loaded.store)
        applicable, notes = stability.Step.actionable(self.choices)
        grid = multiverse.Grid.universe(applicable, self.seed)
        skipped, chosen, notes = self.triage(grid, notes)
        findings = self.examine(chosen, grid, gate)
        found, classifier, kernel = self.compare(loaded.store)
        logger.info(
            "robustness stage done: %d findings assessed", len(findings)
        )
        return Robustness(
            grid=grid,
            applicable=applicable,
            findings=findings,
            stability_note=skipped,
            notes=tuple(notes),
            shift=found,
            coverage=self.represent(),
            forward=forward.Forward.skip(
                TEMPORAL_SKIP if self.temporal else STATIC_SKIP
            ),
            gate=gate,
            classifier=classifier,
            kernel=kernel,
            store_note=loaded.note,
            rule=self.rule,
            note=note,
        )
