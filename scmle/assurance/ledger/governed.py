"""The charter-governed exploration and confirmation of one run.

This is the single entry point the pipeline calls. It takes exploration data
and, separately, the sealed confirmation set as an argument:

1. open the ledger (a new file or the run's existing one), anchored in the
   ledger home when a registry is given, so a new run directory on the same
   data continues the wealth it left, and record that every candidate of
   the run has seen `X`;
2. explore: one registered hypothesis per usable feature, tested under the
   online rule on `X`;
3. negative control: re-run the whole exploration `B` times with the target
   permuted within groups or time blocks, record the discoveries, and gate on
   the 95th percentile;
4. optionally, a second stage: a rule computed from `X` alone withdraws some
   survivors from the family (see "Second stage" in `confirm`);
5. confirm: freeze the survivors and test the family once on `C`.

The module imports nothing from custody; the caller hands `C` over as
`source`, so the code that selects survivors cannot reach it.
"""

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from fractions import Fraction
import functools
import json
import logging
from pathlib import Path
from typing import Any
from typing import TypedDict

import numpy
import pandas

from scmle.assurance.ledger import budget
from scmle.assurance.ledger import confirm
from scmle.assurance.ledger import controls
from scmle.assurance.ledger import explore
from scmle.assurance.ledger import online_fdr
from scmle.assurance.ledger import usage
from scmle.assurance.ledger.confirm import thresholdout
import scmle.assurance.ledger.ledger
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

CONTROL_FILE = "negative_control.json"
DEFAULT_BLOCKS = 20
# The reuse session's journal in the run directory, so an interrupted run
# resumes with the budget it spent (distinct from the transcript the session
# writes as `thresholdout.DOCUMENT`).
JOURNAL = "thresholdout_journal.json"
# Score of a row whose feature or target is missing: it neither agrees (1)
# nor disagrees (0), so it pulls the query's mean towards chance, never away.
UNDECIDED = 0.5
# A pre-registered second stage: survivors in, withdrawal out.
Stage = Callable[
    [Sequence[scmle.assurance.ledger.ledger.Hypothesis]], confirm.Withdrawal
]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Governance:
    """What a governed exploration and confirmation produced.

    Attributes:
        ledger: The ledger, sealed by the confirmation.
        plan: The exploration plan.
        control: The negative control.
        confirmation: The confirmation outcome.
        scope: `strata` or `global`, how the control permuted the target.
    """

    ledger: scmle.assurance.ledger.ledger.Ledger
    plan: explore.Plan
    control: controls.Control
    confirmation: confirm.Confirmation
    scope: str

    @staticmethod
    def stratify(
        features: pandas.DataFrame,
        group: str | None,
        time: str | None,
        blocks: int = DEFAULT_BLOCKS,
    ) -> numpy.ndarray | None:
        """Builds the labels within which the target may be permuted.

        Groups win over time: rows of one entity stay together. With only a
        time column the rows are cut, in time order, into contiguous blocks
        of ``max(2, n // blocks)`` rows, so about `blocks` blocks (a few more
        when the division leaves a remainder). A named column that is not
        among the features is ignored. Blocks must be short against the
        timescale of the drift: on random-walk data 10 blocks let the control
        be exceeded in about 7.7% of null worlds and 20 blocks in about 3.7%
        (see `benchmarks.qualification.ledger_checks`). With neither, the
        rows are taken as exchangeable and None is returned (a global
        permutation).

        Args:
            features: Exploration features, holding the structure columns.
            group: Entity column, if any.
            time: Time column, if any.
            blocks: Number of contiguous time blocks.

        Returns:
            One label per row (the group as text, or an integer block
            number), or None for exchangeable rows.
        """
        if group and group in features.columns:
            return features[group].astype(str).to_numpy()
        if time and time in features.columns:
            order = pandas.to_numeric(features[time], errors="coerce")
            size = max(2, len(features) // max(blocks, 1))
            return controls.Shuffle.block(order.to_numpy(dtype=float), size)
        return None

    @classmethod
    def govern(
        cls,
        *,
        source: confirm.Source | None,
        correction: budget.Correction = budget.Correction.BY,
        docket: confirm.Docket | None = None,
        reuse: thresholdout.Session | None = None,
        **exploration: Any,
    ) -> "Governance":
        """Explores `X` under the ledger, runs the control and confirms on `C`.

        Args:
            source: The sealed confirmation set, or None if none was carved.
            correction: Multiplicity rule for the confirmation.
            docket: Claims registered in the ledger and evaluated on
                the same opening of `C` (see `confirm.Opening.confirm`).
            reuse: Reuse session answered on the same opening of `C`;
                required by, and only allowed with, the `thresholdout`
                policy.
            **exploration: The arguments of `Explored.scout` (`charter`,
                `features`, `target`, `classification`, `run_dir` and the
                optional ones); its `policy` and `registry` also govern the
                confirmation (`Explored.finalise`).

        Returns:
            The governed run; artifacts are written when `run_dir` is given.
            Errors from the steps it calls (a `ConfigError` for an
            unavailable policy or a policy without its reuse session, raised
            before exploration, a `LedgerError`, a `LeakageError` for a
            second confirmation) propagate.
        """
        policy = exploration.get("policy", confirm.UNCONFIRMED)
        confirm.Policy(name=policy).match(reuse)
        explored = Explored.scout(**exploration)
        return explored.finalise(
            source=source,
            correction=correction,
            policy=policy,
            docket=docket,
            registry=exploration.get("registry"),
            reuse=reuse,
        )

    def summary(self) -> dict[str, Any]:
        """Collects counts and hashes for the run event.

        Returns:
            A JSON-ready mapping with the online rule name, the numbers of
            hypotheses, tested hypotheses, hypotheses rejected on `X`,
            skipped features and confirmed claims, the confirmation outcome,
            the negative control figures (exceeds, observed, 95th
            percentile, scope), the ledger head, the survivors hash and the
            number of survivors withdrawn by the second stage (None when no
            withdrawal was accounted).
        """
        results = self.ledger.results.values()
        return {
            "rule": self.ledger.header["rule"]["rule"],
            "hypotheses": len(self.ledger.hypotheses),
            "tested": sum(1 for r in results if r.check is not None),
            "rejected_on_x": sum(1 for r in results if r.rejected),
            "skipped_features": len(self.plan.skipped),
            "confirmed": len(self.confirmation.confirmed),
            "outcome": self.confirmation.outcome,
            "control_exceeds": self.control.exceeds,
            "control_observed": self.control.observed,
            "control_p95": self.control.p95,
            "control_scope": self.scope,
            "ledger_head": self.ledger.head,
            "survivors_sha256": self.confirmation.survivors_sha256,
            "withdrawn": (
                None
                if self.confirmation.second is None
                else len(self.confirmation.second["withdrawn"])
            ),
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Explored:
    """A governed run after exploration, control and second stage.

    Everything here was computed from `X` alone. `C` is still sealed;
    `finalise` opens it.

    Attributes:
        ledger: The ledger, not yet sealed by a confirmation.
        plan: The exploration plan.
        control: The negative control.
        withdrawal: The second-stage withdrawal, or None.
        scope: `strata` or `global`, how the control permuted the target.
        charter: The governing charter.
        classification: Whether the target holds classes.
        classes: The target's classes in coding order, or None.
        directory: Directory for the artifacts, or None.
        data: Fingerprint of the exploration rows and target
            (`usage.Use.fingerprint`), or None when nothing is recorded.
    """

    ledger: scmle.assurance.ledger.ledger.Ledger
    plan: explore.Plan
    control: controls.Control
    withdrawal: confirm.Withdrawal | None
    scope: str
    charter: Any
    classification: bool
    classes: tuple[Any, ...] | None
    directory: str | Path | None
    data: str | None = None

    @classmethod
    def scout(
        cls,
        *,
        charter: Any,
        features: pandas.DataFrame,
        target: pandas.Series,
        classification: bool,
        run_dir: str | Path | None,
        exclude: tuple[str, ...] = (),
        strata: numpy.ndarray | None = None,
        rule: str = online_fdr.ELOND,
        policy: str = confirm.UNCONFIRMED,
        diagnostics: Sequence[tuple[str, qualification.Check]] = (),
        stage: Stage | None = None,
        registry: str | Path | None = None,
        horizon: int | None = None,
        identity: str | None = None,
    ) -> "Explored":
        """Runs the part of `Governance.govern` that precedes opening `C`.

        A caller that needs something computed after exploration (a selected
        model) before the claims are fixed calls this, then `finalise`.

        Args:
            charter: The governing `Charter`.
            features: Exploration features (never confirmation rows).
            target: Exploration target.
            classification: Whether the target holds classes.
            run_dir: Directory for the artifacts, or None for memory only.
            exclude: Structure columns (group, time), not candidates.
            strata: Permutation labels for the control (`Governance.stratify`).
            rule: Online rule for exploration.
            policy: Failure policy of the confirmation, checked first.
            diagnostics: (source, check) pairs from detectors run on `X`.
            stage: Pre-registered withdrawal rule, computed from `X`.
            registry: The ledger home (`home.Home`) anchoring the head: a
                truncated ledger is refused and a new run on the same data
                continues the wealth its identity left (`Explored.book`).
            horizon: The declared decision horizon of the exploration rule.
            identity: The data identity (`ledger.Anchor.identify`).

        Returns:
            The ledger with its results and negative control recorded, the
            plan, the control, the withdrawal and what `finalise` needs.

        Raises:
            LedgerError: If the ledger has no rule or breaks its anchor; an
                unavailable `policy` raises a `ConfigError`.
        """
        confirm.Policy(name=policy).enforce()
        coded = explore.Target(values=target, classification=classification)
        plan = explore.Plan.hypothesize(features, coded.classify(), exclude)
        data = usage.Use.fingerprint(features, target)
        ledger = cls.book(charter, run_dir, rule, registry, horizon, identity)
        control = plan.survey(
            ledger,
            charter,
            diagnostics,
            features,
            coded.vectorize(),
            strata,
            data,
        )
        withdrawal = None
        if stage is not None:
            withdrawal = stage(ledger.survivors())
            for source, found in withdrawal.diagnostics:
                ledger.inspect(found, source)
        return cls(
            ledger=ledger,
            plan=plan,
            control=control,
            withdrawal=withdrawal,
            scope="global" if strata is None else "strata",
            charter=charter,
            classification=classification,
            classes=coded.labels(),
            directory=run_dir,
            data=None if run_dir is None else data,
        )

    @staticmethod
    def book(
        charter: Any,
        directory: str | Path | None,
        rule: str,
        registry: str | Path | None = None,
        horizon: int | None = None,
        identity: str | None = None,
    ) -> scmle.assurance.ledger.ledger.Ledger:
        """Opens the run's ledger: in memory, or in its directory.

        Args:
            charter: The governing `Charter`.
            directory: Directory of the ledger, or None to keep it in memory.
            rule: Online rule for exploration.
            registry: The ledger home (`home.Home`) that anchors the head
                (`ledger.Anchor`), or None to rely on the file alone.
            horizon: The declared decision horizon of the online rule (None
                for the open-ended sequence); an existing ledger opened with
                another horizon is refused.
            identity: The data identity that keys the anchored head;
                required with `registry`.

        Returns:
            The ledger, new or continued.

        Raises:
            LedgerError: If the ledger does not pass through or continue its
                anchored head, the anchored budget runs under another rule,
                or a registry comes without an identity.
        """
        if directory is None:
            return scmle.assurance.ledger.ledger.Ledger.create(
                None,
                charter_hash=charter.digest,
                config=online_fdr.Settings(
                    rule=rule,
                    alpha=charter.budget.exploration.initial,
                    horizon=horizon,
                ),
                alpha=charter.budget.confirmation.alpha,
                seed=charter.seed,
            )
        anchor = (
            None
            if registry is None
            else scmle.assurance.ledger.ledger.Anchor.place(
                registry, directory, identity
            )
        )
        return scmle.assurance.ledger.ledger.Ledger.open(
            directory, charter, rule=rule, horizon=horizon, anchor=anchor
        )

    def finalise(
        self,
        *,
        source: confirm.Source | None,
        correction: budget.Correction = budget.Correction.BY,
        policy: str = confirm.UNCONFIRMED,
        docket: confirm.Docket | None = None,
        registry: str | Path | None = None,
        reuse: thresholdout.Session | None = None,
    ) -> Governance:
        """Freezes the survivors and tests once on `C` (`Governance.govern`).

        Args:
            source: The sealed confirmation set, or None if none was carved.
            correction: Multiplicity rule for the confirmation.
            policy: Failure policy of the confirmation.
            docket: Claims registered in the ledger and evaluated on
                the same opening of `C`.
            registry: Folder that keeps, across runs, the record of spent
                confirmation sets (`usage`); the pipeline passes the folder
                holding its run directories. None records nothing.
            reuse: Reuse session answered on the same opening of `C` under
                the `thresholdout` policy, or None.

        Returns:
            The governed run. With a run directory, the claims file and the
            negative control record are written there after the confirmation
            returns; a second confirmation, or one of a set another run
            recorded in `registry` as spent under the same charter on the
            same data, raises `LeakageError`, writes no file and is recorded
            as a ``refusal`` row. A withdrawal that is not accounted is not
            passed to the confirmation.
        """
        withdrawal = self.withdrawal
        confirmation = confirm.Opening.confirm(
            self.ledger,
            source,
            alpha=Fraction(self.charter.budget.confirmation.alpha),
            rule=correction,
            policy=policy,
            encode=self.code,
            withdrawal=withdrawal
            if withdrawal and withdrawal.accounted
            else None,
            docket=docket,
            register=self.spend(source, registry),
            reuse=reuse,
        )
        if self.directory is not None:
            folder = Path(self.directory)
            confirmation.write(folder / confirm.CLAIMS_FILE)
            (folder / CONTROL_FILE).write_text(
                json.dumps(self.control.encode(), indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
        return Governance(
            ledger=self.ledger,
            plan=self.plan,
            control=self.control,
            confirmation=confirmation,
            scope=self.scope,
        )

    def code(self, series: pandas.Series) -> numpy.ndarray:
        """Codes a target exactly as exploration coded it.

        Args:
            series: A target, such as the opened target of `C`.

        Returns:
            A float array: class codes in the exploration's class order for
            classification, the values themselves for regression.
        """
        return (
            explore.Target(values=series, classification=self.classification)
            .vectorize(self.classes)
            .to_numpy(dtype=float)
        )

    def spend(
        self, source: confirm.Source | None, registry: str | Path | None
    ) -> usage.Register | None:
        """The cross-run record of the confirmation set this run would open.

        Args:
            source: The sealed confirmation set, or None.
            registry: Folder that keeps the records, or None.

        Returns:
            A register in `registry`, keyed by the charter hash, the
            exploration data and the confirmation row ids, naming the run by
            its directory; the run directory holds a copy of the entry
            (`<run>/.confirmations/<key>.json`), so a run directory deleted
            and recreated under the same name does not own the entry. None
            without a registry, a run directory or `C`.
        """
        if (
            registry is None
            or self.directory is None
            or self.data is None
            or source is None
        ):
            return None
        folder = Path(self.directory).resolve()
        charter = self.charter.digest
        return usage.Register(
            registry,
            usage.Use(
                charter=charter, data=self.data, rows=getattr(source, "ids", ())
            ).key(),
            folder.name,
            {"charter_hash": charter, "data": self.data},
            directory=folder,
        )


class Agreement(TypedDict):
    """The guarded answer for one column.

    Attributes:
        agreement: The estimate of the column's agreement.
        origin: `train` or `holdout`, the set the value came from.
    """

    agreement: float
    origin: str


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Replication:
    """The agreement queries a charter run asks on `C` under `thresholdout`.

    One query per distinct survivor column, in registration order: the
    share of rows on which the column lies above its median on `X` exactly
    when the coded target lies above its median on `X` (a row with either
    value missing scores `UNDECIDED`). The medians are fixed from `X` before
    `C` opens and the analyst reads `C` only through the answers, so
    Thresholdout keeps each answer within its tolerance of the population
    agreement with probability at least ``1 - confidence`` (see
    `thresholdout`); a train answer says the agreement found on `X` holds on
    `C`, a holdout answer that it does not. The analyst asks every survivor
    column; the gate, not the analyst, enforces the session's query limit
    and overfitting budget, which the charter may set (``budget.reuse``,
    `budget.Reuse`; the `thresholdout` defaults otherwise). A query past
    either is refused by the gate and the transcript records the session as
    `exhausted` with the gate's message (C1 ``confirm.reuse_exhausted``).

    Attributes:
        columns: The survivor columns, in registration order.
        medians: Median on `X` of each column.
        middle: Median on `X` of the coded target.
        classification: Whether the target holds classes.
        classes: The target's classes in coding order, or None.
    """

    columns: tuple[str, ...]
    medians: Mapping[str, float]
    middle: float
    classification: bool
    classes: tuple[Any, ...] | None

    @classmethod
    def session(
        cls,
        explored: Explored,
        features: pandas.DataFrame,
        target: pandas.Series,
    ) -> thresholdout.Session:
        """The reuse session a charter run asks on `C` under `thresholdout`.

        Args:
            explored: The state `Explored.scout` returned; gives the
                survivors, the target coding, the seed and the run directory.
            features: The exploration features `X`.
            target: The exploration target.

        Returns:
            The session, journalled in the run directory when there is one.
        """
        columns = tuple(
            dict.fromkeys(
                h.spec.column
                for h in explored.ledger.survivors()
                if h.spec.column is not None
                and h.spec.column in features.columns
            )
        )
        coded = explore.Target(
            values=target, classification=explored.classification
        )
        replication = cls(
            columns=columns,
            medians={
                c: float(
                    pandas.to_numeric(features[c], errors="coerce").median()
                )
                for c in columns
            },
            middle=float(coded.vectorize(explored.classes).median()),
            classification=explored.classification,
            classes=explored.classes,
        )
        limits = explored.charter.budget.reuse
        journal = (
            None
            if explored.directory is None
            else Path(explored.directory) / JOURNAL
        )
        return thresholdout.Session(
            train=(features, target),
            analyst=replication.analyst,
            queries=thresholdout.QUERIES if limits is None else limits.queries,
            budget=thresholdout.BUDGET if limits is None else limits.budget,
            seed=explored.charter.seed,
            journal=journal,
        )

    def score(
        self, column: str, rows: pandas.DataFrame, labels: pandas.Series
    ) -> Any:
        """Scores each row on whether the column agrees with the target.

        Args:
            column: The survivor column.
            rows: The features the query is asked of.
            labels: The target the query is asked of.

        Returns:
            Per row 1 when the column and the coded target lie on the same
            side of their medians on `X`, 0 when not, `UNDECIDED` when
            either is missing.
        """
        values = pandas.to_numeric(rows[column], errors="coerce").to_numpy(
            dtype=float
        )
        codes = (
            explore.Target(values=labels, classification=self.classification)
            .vectorize(self.classes)
            .to_numpy(dtype=float)
        )
        agree = (
            (values > self.medians[column]) == (codes > self.middle)
        ).astype(float)
        missing = numpy.isnan(values) | numpy.isnan(codes)
        return numpy.where(missing, UNDECIDED, agree)

    def analyst(self, guard: thresholdout.Thresholdout) -> dict[str, Agreement]:
        """Asks one agreement query per survivor column.

        Args:
            guard: The reusable holdout that answers.

        Returns:
            Column to its answered agreement and the set it came from.
        """
        found: dict[str, Agreement] = {}
        for column in self.columns:
            answer = guard.query(functools.partial(self.score, column))
            found[column] = {"agreement": answer.value, "origin": answer.origin}
        return found
