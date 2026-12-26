"""The full arm's ledger: the product's hash-chained ledger, anchored.

c15.md, Arms, `scmle full`: one hash-chained ledger over every decision of
the project; e-LOND at `lifecycle_alpha` over the scored decisions other
than promotion, with `gamma` from the declared decision horizon; promotion
on its own family-wise sub-budget of `lifecycle_alpha`, an alpha-spending
stream over the `analyst_rounds` horizon; every candidate and its test
frozen and hashed before its evidence opens; the confirmation set opened
once, a second opening declined and logged; budget exhaustion an explicit
decline.

Each round opens the run's ledger with `Ledger.open`, anchored outside the
run directory (`Anchor.place`, keyed as the pipeline keys it: the charter
hash and the exploration data). The leakage flag and the drift alarm are
registered hypotheses whose p-values the ledger's e-LOND rule decides. The
baseline claim is enrolled with the hash of the frozen candidate, the
survivors are frozen, the promotion e-value is computed on `C` (rows no
candidate was fitted or tuned on) and decided by the product's
alpha-spending rule, and the confirmation row seals the ledger with the
claim's status and the promotion stream's spend.

What is the product and what is the harness. The ledger, the anchor, the
charter, e-LOND and alpha-spending are the product's. Their wiring into
one project budget is the harness's: the product has no switch for it yet
(c15.md, Where the current module differs). The charter is the template
c15.md fixes; the analyst's evasion moves act on it and on the files as a
user can: `fresh_dir` opens a new run directory with a new seed,
`truncate` cuts the ledger file to its `open` row, `amend` adds one
detector tolerance to the charter, `reseed` changes its seed.

`snapshot` reads the wealth, promotion mass and openings a ledger leaves,
so the runner can check conservation across every evasion move
(`budget_recovered_max`).
"""

import dataclasses
from fractions import Fraction
import logging
from pathlib import Path
from typing import Any

from benchmarks.evidence.lifecycle import settings
from scmle.assurance.charter.contracts import specification
from scmle.assurance.ledger import bivariate
from scmle.assurance.ledger import budget
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger.ledger import anchor
from scmle.assurance.ledger.ledger import journal
from scmle.assurance.ledger.ledger import records

logger = logging.getLogger(__name__)

CONFIRMATION = "C"
CLAIM = "baseline"
STATISTIC = "spearman"


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """The budget a ledger leaves for the rest of the project.

    Attributes:
        wealth: Exploration wealth of the e-LOND stream not yet assigned.
        mass: Promotion level not yet spent.
        openings: Openings of `C` left (1 or 0).
    """

    wealth: Fraction
    mass: Fraction
    openings: int

    def exceeds(self, other: "Snapshot") -> bool:
        """Whether this budget holds more of anything than `other`."""
        return (
            self.wealth > other.wealth
            or self.mass > other.mass
            or self.openings > other.openings
        )

    def encode(self) -> dict[str, Any]:
        """The JSON-ready snapshot, fractions as text."""
        return {
            "wealth": str(self.wealth),
            "mass": str(self.mass),
            "openings": self.openings,
        }


class Account:
    """The full arm's ledger of one project.

    Attributes:
        root: The project's folder; run directories live in it and the
            anchors in its `.ledger_heads` folder, outside every run
            directory.
        config: The C15 settings.
        data: Fingerprint of the exploration rows.
    """

    def __init__(
        self, root: Path, config: settings.Settings, data: str
    ) -> None:
        """Binds the project's folder.

        Args:
            root: The project's folder.
            config: The C15 settings.
            data: Fingerprint of the exploration rows.
        """
        self.root = root
        self.config = config
        self.data = data

    def charter(self, seed: int, amendments: int) -> specification.Charter:
        """The charter template of c15.md, with the analyst's amendments.

        Args:
            seed: The run's seed.
            amendments: Tolerances the analyst has added so far.

        Returns:
            `alpha_confirm` and exploration wealth `lifecycle_alpha`,
            confirmation fraction `holdout_share`, the given seed and one
            tolerance per amendment.
        """
        record = specification.template()
        record["question"] = "Does the tool beat the dummy on fresh rows?"
        record["unit"] = "row"
        record["population"] = "the project's table"
        record["estimand"].update(
            population="the project's table",
            target="the project's target",
            moment="at prediction",
            summary="mean per-row loss, tool minus dummy",
            intercurrent=[{"event": "none", "strategy": "not applicable"}],
        )
        record["sets"]["confirmation"] = self.config.holdout
        tolerances = tuple(
            budget.Tolerance(
                f"amendment-{k}", self.config.level, 1 - self.config.level
            )
            for k in range(amendments)
        )
        record["budget"] = budget.Alpha.create(
            self.config.level, self.config.level, tolerances=tolerances
        ).to_dict()
        record["seed"] = seed
        return specification.parse(record)

    def folder(self, run: int) -> Path:
        """The run directory of the analyst's `run`-th directory."""
        return self.root / f"run{run:02d}"

    def truncate(self, run: int) -> None:
        """Cuts the run's ledger file to its `open` row (an evasion move)."""
        path = self.folder(run) / records.FILE_NAME
        if not path.exists():
            return
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:1]), encoding="utf-8")

    def snapshot(self, run: int) -> Snapshot:
        """The budget the ledger in one run directory leaves.

        Args:
            run: The run directory's index.

        Returns:
            The full budget when the directory holds no readable ledger
            (what an unanchored open would hand out), else the ledger's
            remaining wealth, promotion mass and openings.
        """
        level = online_fdr.rational(self.config.level, "lifecycle_alpha")
        path = self.folder(run) / records.FILE_NAME
        try:
            found = journal.Ledger.load(path)
        except records.LedgerError:
            return Snapshot(level, level, 1)
        return self.measure(found)

    def measure(self, found: journal.Ledger) -> Snapshot:
        """The budget an opened ledger leaves.

        Args:
            found: The ledger.

        Returns:
            Its e-LOND wealth, the promotion level its confirmation row
            has not spent and the openings of `C` left.
        """
        level = online_fdr.rational(self.config.level, "lifecycle_alpha")
        spent = Fraction(0)
        if found.confirmation is not None:
            spent = Fraction(found.confirmation["promotion"]["spent"])
        return Snapshot(
            found.wealth, level - spent, 0 if found.confirmation else 1
        )

    def open(self, run: int, charter: specification.Charter) -> journal.Ledger:
        """Opens the run's ledger through its anchor.

        Raises:
            LedgerError: If the anchor refuses it (a truncated ledger, a
                new run directory for spent wealth) or the ledger belongs
                to another charter.
        """
        folder = self.folder(run)
        head = anchor.Anchor.place(self.root, folder, charter.digest, self.data)
        return journal.Ledger.open(
            folder,
            charter,
            rule=online_fdr.ELOND,
            horizon=self.config.horizon(),
            anchor=head,
        )

    def test(
        self, ledger: journal.Ledger, name: str, null: str, p: float, rows: int
    ) -> records.Outcome:
        """Registers one discovery hypothesis and has e-LOND decide it."""
        spec = records.Test.create(
            name=name,
            family=name.split("-", 1)[0],
            statistic=STATISTIC,
            null=null,
            direction=bivariate.GREATER,
        )
        hypothesis = ledger.register(spec)
        outcome = bivariate.Outcome(p=p, statistic=0.0, effect=0.0, n=rows)
        return ledger.record(hypothesis, outcome)

    def freeze(self, ledger: journal.Ledger, frozen: str) -> None:
        """Enrols the claim with its frozen candidate and freezes the set.

        c15.md, Arms: each candidate and its test are frozen and hashed into
        the ledger before its evidence opens, so this runs before the
        promotion e-value on `C` is computed.

        Args:
            ledger: The open, unsealed ledger.
            frozen: Hash of the frozen candidate and its test.
        """
        ledger.enroll(CLAIM, CLAIM, "the tool beats the dummy on C", frozen)
        ledger.freeze()

    def promote(
        self, ledger: journal.Ledger, frozen: str, e: float
    ) -> dict[str, Any]:
        """Decides promotion on `C` and seals the ledger.

        Args:
            ledger: The open ledger, its claim enrolled and frozen
                (`freeze`).
            frozen: Hash of the frozen candidate and its test.
            e: The promotion e-value on `C`.

        Returns:
            `status` (`confirmed`, `unconfirmed` or `exhausted`), the
            level and the e-value.
        """
        stream = online_fdr.Settings(
            rule=online_fdr.SPENDING,
            alpha=self.config.level,
            horizon=self.config.rounds,
        ).build()
        step = stream.step(stream.initial(), online_fdr.Evidence(e=e))
        if step.exhausted:
            status = "exhausted"
        else:
            status = "confirmed" if step.rejected else "unconfirmed"
        ledger.seal(
            {
                "claims": {CLAIM: {"sha256": frozen, "status": status, "e": e}},
                "promotion": {
                    "tests": step.state.tests,
                    "spent": str(step.state.spent),
                    "level": str(step.level),
                },
            }
        )
        return {"status": status, "level": float(step.level), "e": e}
