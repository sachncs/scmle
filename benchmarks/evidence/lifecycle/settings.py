"""The C15 constants, read from `acceptance.toml` with their derivations.

Every threshold and sample size of the harness is a variable of
`acceptance.toml` (claim `C15`, registered in docs/preregistration/c15.md,
Variables) and is read here, never typed. The few registered values that
are not numbers (the competitor pins, the real tables, the stream names)
are constants of this module, each citing the section of c15.md that fixes
it.
"""

import dataclasses
import logging
import math
from typing import Self

from benchmarks import acceptance

logger = logging.getLogger(__name__)

# c15.md, Split: development runs draw their seeds from this stream and
# decide nothing. The registered validation stream is named only by the
# stage D entry point (tests/benchmarks/test_preregistration_rules.py).
STREAM = "lifecycle.development"
# c15.md, Population and data: the C4 tables whose custody split is
# `validation` (5 binary, 5 multiclass, 5 regression).
TABLES = (
    146800,
    361622,
    363612,
    363620,
    363672,
    363678,
    363682,
    363684,
    363685,
    363696,
    363700,
    363702,
    363704,
    363705,
    363711,
)
# c15.md, Arms: the six arms, in the order the report lists them.
ARMS = ("full", "plain", "single", "promotion", "autogluon", "flaml")
# The four scmle arms, which run in this interpreter.
NATIVE = ("full", "plain", "single", "promotion")


@dataclasses.dataclass(frozen=True)
class Settings:
    """The C15 variables, by their role in the harness.

    Attributes:
        alpha: One-sided error rate of every bound (`alpha`).
        level: Error budget of one project (`lifecycle_alpha`); also the
            charter template's confirmation level and exploration wealth.
        ceiling: Largest false-promotion share full scmle may show
            (`false_promotion_max`).
        floor: Smallest false-promotion share an ablation must show to
            count as exceeding the budget (`ablation_promotion_min`).
        signal: Smallest true-promotion share on signal projects
            (`true_promotion_min`).
        projects: Null projects per arm (`lifecycle_projects`).
        signals: Signal projects per arm (`signal_projects`).
        rounds: Rounds of the analyst (`analyst_rounds`).
        folds: Disjoint folds of the confirmation set, one per promotion
            test, and the declared horizon of the promotion stream
            (`promotion_folds`).
        share: Share of null projects from real tables (`real_share`).
        drifting: Share of simulated null projects with planted drift
            (`drift_share`).
        shift: Planted drift in standard deviations (`drift_shift`).
        batch: Rows of a monitoring batch (`batch_rows`).
        holdout: Share of rows that decide promotion (`holdout_share`).
        permutations: Sign-flip permutations of the holdout test
            (`holdout_permutations`).
        budget: Seconds per tool per round (`run_budget`).
        wall: Seconds after which a run is killed (`wall_limit`).
        drop: Share of features the drop move removes (`drop_share`).
        rows: Fewest labelled rows of a usable draw (`rows_min`).
        effect: Planted standardised effect of the deciding signal
            projects (`positive_effect`).
        length: Rows of each deciding signal table (`signal_rows`).
        secondary: Planted standardised effect of the secondary signal
            projects, which keep the null generator's table sizes and are
            reported, deciding nothing (`secondary_effect`).
        secondaries: Secondary signal projects per arm
            (`secondary_projects`).
        recovered: Most budget an evasion move may recover
            (`budget_recovered_max`).
    """

    alpha: float
    level: float
    ceiling: float
    floor: float
    signal: float
    projects: int
    signals: int
    rounds: int
    folds: int
    share: float
    drifting: float
    shift: float
    batch: int
    holdout: float
    permutations: int
    budget: int
    wall: int
    drop: float
    rows: int
    effect: float
    length: int
    secondary: float
    secondaries: int
    recovered: int

    NAMES = {
        "alpha": "alpha",
        "level": "lifecycle_alpha",
        "ceiling": "false_promotion_max",
        "floor": "ablation_promotion_min",
        "signal": "true_promotion_min",
        "projects": "lifecycle_projects",
        "signals": "signal_projects",
        "rounds": "analyst_rounds",
        "folds": "promotion_folds",
        "share": "real_share",
        "drifting": "drift_share",
        "shift": "drift_shift",
        "batch": "batch_rows",
        "holdout": "holdout_share",
        "permutations": "holdout_permutations",
        "budget": "run_budget",
        "wall": "wall_limit",
        "drop": "drop_share",
        "rows": "rows_min",
        "effect": "positive_effect",
        "length": "signal_rows",
        "secondary": "secondary_effect",
        "secondaries": "secondary_projects",
        "recovered": "budget_recovered_max",
    }
    COUNTS = frozenset(
        {
            "projects",
            "signals",
            "secondaries",
            "rounds",
            "folds",
            "batch",
            "permutations",
            "budget",
            "wall",
            "rows",
            "length",
            "recovered",
        }
    )

    @classmethod
    def load(cls) -> Self:
        """Reads every variable from `acceptance.toml`.

        Returns:
            The settings; counts as integers, rates as floats.
        """
        variables = acceptance.load()
        values: dict[str, float | int] = {}
        for field, name in cls.NAMES.items():
            value = variables[name].value
            values[field] = int(value) if field in cls.COUNTS else value
        return cls(**values)  # type: ignore[arg-type]

    def real(self, projects: int) -> int:
        """Null projects drawn from real tables out of `projects`.

        c15.md: `ceil(lifecycle_projects x real_share / T) x T` = 225, whole
        rounds of permutations of the `T` tables. A development run smaller
        than one round per table takes `ceil(projects x real_share)`.

        Args:
            projects: Null projects in the run.

        Returns:
            How many of them are real.
        """
        wanted = projects * self.share
        if wanted < len(TABLES):
            return min(projects, math.ceil(wanted))
        rounds = math.ceil(wanted / len(TABLES))
        return min(projects, rounds * len(TABLES))

    def horizon(self) -> int:
        """Declared horizon of the discovery stream of one project.

        Each round scores at most one leakage flag and one drift alarm, so
        a project takes at most `2 x analyst_rounds` such decisions; the
        e-LOND `gamma` is derived from that horizon (`online_fdr.Discount`).

        Returns:
            The horizon.
        """
        return 2 * self.rounds
