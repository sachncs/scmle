"""A scan over its time limit settles hypotheses that cannot be suspects.

A wide table of legitimately strong columns (each a noisy reading of the
latent the outcome thresholds, so each is matched by the rest of its table,
`hypotheses.rival`) asks for every permutation on every column: APSFailure
(OpenML 41138) was declined whole for it, 168 columns unchecked. Its columns
cannot be suspects, which `report.Trial.weigh` knows without a permutation, so the
scan stops them before drawing and fits its limit; a real leak among them is
still a suspect.
"""

import dataclasses

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility.screen import planning
from scmle.assurance.admissibility.screen import scanner
from scmle.assurance.admissibility.screen.report import Screen

ROWS = 600
COLUMNS = 40
TARGET = "y"
# Predicted seconds of the clean table: 12.6 for the whole scan, 8.6 once
# settled (proposing, and the weighing at WEIGH_SECONDS and RIVAL_SECONDS).
# A limit of TIGHT of the whole is between them; one of SHORT is below the
# settled scan, so settling is not attempted.
TIGHT = 0.8
SHORT = 0.6


class TestLeakageSettle:
    """The leakage settle tests."""

    @staticmethod
    def table(leak: bool) -> pandas.DataFrame:
        """Columns that each read the outcome's latent, and maybe its copy."""
        rng = numpy.random.default_rng(0)
        latent = rng.normal(size=ROWS)
        outcome = (latent + rng.normal(scale=0.15, size=ROWS) > 0).astype(int)
        frame = pandas.DataFrame(
            {
                f"m{i}": latent + rng.normal(scale=0.12, size=ROWS)
                for i in range(COLUMNS)
            }
        )
        if leak:
            frame["leak"] = outcome
        frame[TARGET] = outcome
        return frame

    @staticmethod
    def run(frame: pandas.DataFrame, share: float | None) -> Screen:
        """Screens the table with a limit of `share` of its predicted seconds."""
        cfg = dataclasses.replace(leakage.CERTIFIED, seed=0)
        names = [c for c in frame.columns if c != TARGET]
        limit = None
        if share is not None:
            demand = planning.Scope(
                frame=frame,
                target=TARGET,
                task="classification",
                cfg=cfg,
                names=names,
            ).measure()
            assert demand is not None
            limit = demand.seconds * share
        return scanner.Scanner(
            target=TARGET, task="classification", cfg=cfg
        ).screen(frame, names, limit=limit)

    def test_strong_columns_with_company_fit_a_tight_limit(self) -> None:
        report = self.run(self.table(leak=False), TIGHT)
        assert report.unchecked == ()
        assert report.suspects == ()
        assert any("drew no permutations" in note for note in report.notes)

    def test_leak_among_strong_columns_is_still_a_suspect(self) -> None:
        report = self.run(self.table(leak=True), TIGHT)
        assert report.unchecked == ()
        assert {f.feature for f in report.suspects} == {"leak"}

    def test_scan_within_its_limit_is_unchanged(self) -> None:
        frame = self.table(leak=True)
        assert self.run(frame, 2.0).findings == self.run(frame, None).findings

    def test_a_scan_settling_cannot_fit_is_declined_without_settling(
        self,
    ) -> None:
        report = self.run(self.table(leak=False), SHORT)
        assert len(report.unchecked) == COLUMNS
        assert not any("drew no permutations" in note for note in report.notes)
