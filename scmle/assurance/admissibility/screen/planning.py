"""Row choice, scan demand, the certificate store and run wiring of a screen."""

from collections.abc import Hashable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import functools
import logging
import math
from pathlib import Path

import numpy
import pandas

from scmle.assurance.admissibility import leakage
from scmle.assurance.admissibility import plants
from scmle.assurance.admissibility.screen.hypotheses import Proposal
from scmle.assurance.admissibility.screen.mechanisms import Pending
from scmle.assurance.admissibility.screen.outcome import Problem
from scmle.assurance.admissibility.screen.pairing import Orbit
from scmle.assurance.admissibility.screen.permutation import Permutations
from scmle.assurance.admissibility.screen.records import Encodings
from scmle.assurance.admissibility.screen.records import Table
from scmle.assurance.admissibility.screen.report import Refusal
from scmle.assurance.admissibility.screen.report import Screen
from scmle.assurance.admissibility.screen.report import Trial
from scmle.assurance.admissibility.screen.settings import BINARY_CLASSES
from scmle.assurance.admissibility.screen.settings import Cost
from scmle.assurance.admissibility.screen.settings import HYPOTHESES
from scmle.assurance.admissibility.screen.settings import MAX_PERMUTATIONS
from scmle.assurance.admissibility.screen.settings import MAX_ROWS
from scmle.assurance.admissibility.screen.settings import MECHANISM_DEFECTS
from scmle.assurance.admissibility.screen.settings import MIN_CLASSES
from scmle.assurance.admissibility.screen.settings import SCAN_SECONDS
from scmle.assurance.admissibility.screen.settings import SCARCE
from scmle.assurance.admissibility.screen.settings import SCREEN_SHARE
from scmle.assurance.admissibility.screen.settings import SKILL
from scmle.assurance.admissibility.screen.settings import STORE_PATH
from scmle.assurance.admissibility.screen.settings import TIME_BLOCKS
from scmle.assurance.detectors import certificates
from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Subsample:
    """The rows a scan uses, about `MAX_ROWS`, and their block size.

    Attributes:
        rows: Sorted row positions.
        block: Rows per time block to use, or None.
    """

    rows: numpy.ndarray
    block: int | None

    @classmethod
    def draw(
        cls,
        n: int,
        groups: numpy.ndarray | None,
        block: int | None,
        seed: int,
        labels: numpy.ndarray | None = None,
    ) -> "Subsample":
        """Chooses the rows to use.

        Groups are kept whole, time blocks keep their order (every k-th row),
        otherwise rows are drawn at random. A random draw then keeps every row
        of a class it left under `SCARCE` rows (up to `SCARCE` of them, drawn
        with the same stream), so a rare class the table holds is not lost to
        the draw and the screen does not abstain for it
        (`outcome.Problem.enough`). That top-up reads the outcome alone, never a
        column: under the null the columns are independent of the outcome, so
        they stay independent of it on any rows chosen by the outcome, and the
        permutation p-values of the chosen rows stay exact. The scan's class mix
        leans towards the rare classes by at most `SCARCE` rows a class.

        Args:
            n: Number of rows available.
            groups: Group label per row, or None.
            block: Consecutive rows per time block, or None.
            seed: Run seed of the draw.
            labels: Class label per row for a classification target, or None
                (regression): the classes the random draw keeps.

        Returns:
            The rows and block size. Everything is kept when `n` is at most
            `MAX_ROWS`. With groups, whole groups are drawn until `MAX_ROWS`
            rows are reached; with time blocks, every k-th row is kept and
            the block size shrinks by k (not below 2); otherwise `MAX_ROWS`
            random rows and the rare-class top-up.
        """
        if n <= MAX_ROWS:
            return cls(rows=numpy.arange(n), block=block)
        rng = randomness.Stream(
            seed=seed, component="leakage.screen.rows", index=0
        ).spawn()
        if groups is not None:
            names = pandas.unique(groups)
            chosen: list[numpy.ndarray] = []
            size = 0
            for label in names[rng.permutation(len(names))]:
                where = numpy.flatnonzero(groups == label)
                chosen.append(where)
                size += len(where)
                if size >= MAX_ROWS:
                    break
            rows = numpy.sort(numpy.concatenate(chosen))
            return cls(rows=rows, block=block)
        if block is not None:
            stride = math.ceil(n / MAX_ROWS)
            shrunk = max(2, block // stride)
            return cls(rows=numpy.arange(0, n, stride), block=shrunk)
        drawn = rng.choice(n, MAX_ROWS, replace=False)
        if labels is None:
            return cls(rows=numpy.sort(drawn), block=block)
        kept = numpy.zeros(n, dtype=bool)
        kept[drawn] = True
        for label in pandas.unique(labels):
            member = numpy.asarray(labels == label)
            short = SCARCE - int(numpy.count_nonzero(member & kept))
            rest = numpy.flatnonzero(member & ~kept)
            if short <= 0 or not len(rest):
                continue
            added = rng.permutation(rest)[:short]
            kept[added] = True
            logger.info(
                "screen subsample: a class kept %d more rows to reach %d",
                len(added),
                SCARCE,
            )
        return cls(rows=numpy.flatnonzero(kept), block=block)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Certificates:
    """The certificate file of the screen.

    Attributes:
        path: Certificate file; `None` reads the one shipped with the
            package, resolved when read so the checkout path stays out of
            the signature.
    """

    path: Path | None = None

    @classmethod
    @functools.cache
    def bundled(cls) -> certificates.Store | None:
        """Loads the certificates shipped with the package, once.

        Returns:
            The store, or None if it is missing or unreadable. The result is
            cached for the process.
        """
        return cls().load()

    def load(self) -> certificates.Store | None:
        """Loads the certificates of the screen.

        Returns:
            The store, or None if the file is missing or unreadable.
        """
        path = STORE_PATH if self.path is None else self.path
        if not path.is_file():
            logger.debug("no screen certificate file")
            return None
        try:
            return certificates.Store.load(path)
        except (ValueError, KeyError, OSError):
            # handled: documented None for missing or unreadable store
            logger.warning("screen certificate file unreadable")
            return None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Demand:
    """What one scan will ask for, counted before any permutation.

    Attributes:
        rows: Rows the scan sees.
        family: Hypotheses adjusted together.
        permutations: Permutations it will draw.
        skill: Columns with a skill hypothesis.
        work: Cross-fitted fits.
        columns: Columns with a hypothesis, in order (`unchecked` if the
            scan is declined).
        seconds: Predicted seconds (`Cost.scan`).
    """

    rows: int
    family: int
    permutations: int
    skill: int
    work: int
    columns: tuple[str, ...]
    seconds: float

    def decline(
        self, cfg: leakage.Config, limit: float, declared: float
    ) -> Screen:
        """Builds the report of a real scan that does not fit its share.

        Args:
            cfg: Settings.
            limit: Seconds it may take.
            declared: The declared time budget, in seconds.

        Returns:
            A report listing every tested column as unchecked.
        """
        gates = dict.fromkeys(MECHANISM_DEFECTS, certificates.Authority.GATING)
        return Refusal(cfg=cfg, gates=gates).halt(
            self.rows,
            self.family,
            (
                f"{self.family} hypotheses need about {self.work} "
                f"cross-fitted fits ({self.permutations} permutations for "
                f"{self.skill} columns on {self.rows} rows), predicted "
                f"{self.seconds:.1f} s; the limit is {limit:.1f} s. Nothing "
                "was flagged (power, not size, is lost): screen fewer columns"
            ),
            self.columns,
            f"work limit for a {declared:g} s time budget",
        )

    def confine(
        self, cfg: leakage.Config, limit: float | None
    ) -> Screen | None:
        """Declines a scan whose formed family cannot fit its seconds.

        Args:
            cfg: Settings.
            limit: Seconds the scan may take, or None for no cap.

        Returns:
            The declined report (`decline`) when the demand is over `limit`,
            else None.
        """
        if limit is None or self.seconds <= limit:
            return None
        return self.decline(cfg, limit, limit / SCREEN_SHARE)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Scope:
    """The rows, target and settings of a real scan, before any is chosen.

    Attributes:
        frame: Rows to screen, with the target (and any structure columns
            before `arrange`).
        target: Target column.
        task: `classification` or `regression`.
        cfg: Settings.
        names: Candidate columns.
        groups: Group label per row, or None.
        block: Rows per time block, or None.
    """

    frame: pandas.DataFrame
    target: str
    task: str
    cfg: leakage.Config
    names: Sequence[Hashable]
    groups: pandas.Series | None = None
    block: int | None = None

    def arrange(self, group: str | None, time: str | None) -> "Scope":
        """Orders the rows for screening and fixes their structure.

        Groups keep entities whole. A time column orders the rows (stable
        sort) and defines consecutive blocks of `len(frame) // TIME_BLOCKS`
        rows, at least 2; groups win when both are given.

        Args:
            group: Entity column, or None. Ignored when it is not a column
                of `frame`.
            time: Time column, or None. Ignored when it is not a column of
                `frame` or when `group` is used.

        Returns:
            This scope with the rows in screening order, their group labels
            (or None) and the rows per time block (or None).
        """
        frame = self.frame
        groups = (
            frame[group].astype(str)
            if group and group in frame.columns
            else None
        )
        block = None
        order: numpy.ndarray = numpy.arange(len(frame))
        if groups is None and time and time in frame.columns:
            order = frame[time].argsort(kind="stable").to_numpy()
            block = max(2, len(frame) // TIME_BLOCKS)
        grouping = None if groups is None else groups.iloc[order]
        return dataclasses.replace(
            self, frame=frame.iloc[order], groups=grouping, block=block
        )

    def admit(self, limit: float | None) -> Screen | None:
        """Declines a real scan whose work before any permutation cannot fit.

        Args:
            limit: The screen's share of the time budget (`Budget.share`), or
                None.

        Returns:
            The declined report (`forgo`) when `foresee` predicts more than
            `limit`; None when the scan may go on, or stops before proposing
            (and so says why itself, or raises as `Scanner.screen` does).
        """
        if limit is None:
            return None
        before = self.foresee()
        if before is None or before <= limit:
            return None
        return self.forgo(before, limit)

    def forgo(self, seconds: float, limit: float) -> Screen:
        """Builds the report of a real scan declined before proposing anything.

        Args:
            seconds: Predicted seconds before any permutation (`foresee`).
            limit: Seconds the scan may take.

        Returns:
            A report listing every candidate column as unchecked.
        """
        gates = dict.fromkeys(MECHANISM_DEFECTS, certificates.Authority.GATING)
        columns = self.names
        return Refusal(cfg=self.cfg, gates=gates).halt(
            0,
            0,
            (
                f"proposing the hypotheses of {len(columns)} columns and "
                f"their target-mean tests is predicted to take {seconds:.1f} "
                f"s before any permutation; the limit is {limit:.1f} s. "
                "Nothing was "
                "flagged (power, not size, is lost): screen fewer columns"
            ),
            tuple(str(c) for c in columns),
            f"work limit for a {limit / SCREEN_SHARE:g} s time budget",
        )

    def ready(
        self,
    ) -> (
        tuple[pandas.DataFrame, numpy.ndarray | None, int | None, Problem]
        | None
    ):
        """Chooses the rows as `Scanner.screen` does and encodes their outcome.

        Returns:
            The chosen rows, their groups, the block size and the encoded
            outcome; None when the scan will stop before proposing (a missing
            target or candidate column, which `Scanner.screen` refuses, an
            invalid outcome or too few rows), which costs no more than
            `SCAN_SECONDS`.
        """
        frame, target, task, cfg = self.frame, self.target, self.task, self.cfg
        known = target in frame.columns
        if not known or any(
            c not in frame.columns or c == target for c in self.names
        ):
            return None
        values = None if self.groups is None else self.groups.to_numpy()
        # Read before Problem.form encodes it; an unknown task abstains there.
        kind, labels = leakage.Target.kinds.get(task), frame[target].to_numpy()
        classes = None if kind is None or kind.continuous else labels
        chosen = Subsample.draw(
            len(frame), values, self.block, cfg.seed, classes
        )
        sample = frame.iloc[chosen.rows].reset_index(drop=True)
        grouping = None if values is None else values[chosen.rows]
        # The scan abstains where `Problem.form` fails: no folds (one group, or
        # fewer rows than folds) or an invalid outcome (InputError).
        single = grouping is not None and len(pandas.unique(grouping)) <= 1
        if single or (grouping is None and len(sample) < cfg.folds):
            return None
        try:
            problem = Problem.form(
                sample[target], task, cfg, grouping, chosen.block
            )
        except errors.InputError:
            # handled: the scan abstains on the same error before drawing
            return None
        if not problem.enough(problem.y):
            return None
        return sample, grouping, chosen.block, problem

    def foresee(self) -> float | None:
        """Predicts the seconds of a scan before its first statistic.

        Read from the table's shape (`Cost.prepare`), each column's bound under
        every pairing (`pairing.peak`) and, for those it does not leave out of
        the family, its tie bound (`outcome.Problem.reach`), cheap arithmetic on
        counts: proposing every column, fitting the skill of those whose tie
        bound passes the skill ceiling, and the target-mean test with the orders
        it counts (`records.Encodings.assess`), the work a scan does whatever
        its permutations, so a scan that cannot fit is declined before any of
        it. The tie bounds are charged twice (`Cost.ties`), here and again when
        the scan proposes.

        Returns:
            `SCAN_SECONDS` plus the bounding, proposing and record seconds;
            None when the scan stops before proposing (`ready`), which costs
            no more than `SCAN_SECONDS`.
        """
        found = self.ready()
        if found is None:
            return None
        sample, problem = found[0], found[3]
        names, skill = self.names, self.cfg.skill
        account = Account(
            problem=problem, frame=sample, names=names, cfg=self.cfg
        )
        cells = Encodings(frame=sample, names=names, problem=problem).assess()
        orbit = Orbit.survey(problem)
        reached = [n for n in names if orbit.peak(sample[n], problem) > skill]
        fitted = sum(
            1 for n in reached if not problem.reach(sample[n]) <= skill
        )
        cost = Cost(rows=len(sample))
        ties = 2 * cost.ties(problem.bounded(reached), problem.classes)
        work = Cost.prepare(account.kinds(), fitted, account.ways(), cells)
        return SCAN_SECONDS + ties + work

    def measure(self) -> Demand | None:
        """Counts the work of `Scanner.screen` on these rows without drawing.

        It chooses the rows as `Scanner.screen` does and forms the same
        hypotheses, so the count equals the scan's; forming them is itself
        the work `foresee` predicts.

        Returns:
            The demand (`Account.reckon`); None when the scan will stop before
            drawing (`ready`, nothing to test, or the permutation limit),
            which costs no more than `SCAN_SECONDS`.
        """
        found = self.ready()
        if found is None:
            return None
        sample, grouping, blocks, problem = found
        target, cfg, names = self.target, self.cfg, self.names
        classes = leakage.Target.named(self.task).bucket(sample[target])
        codes = pandas.factorize(classes, sort=True)[0].astype("int64")
        totals = numpy.bincount(codes).astype("float64")
        structured = grouping is not None or blocks is not None
        proposal = Proposal(
            task=problem.task,
            cfg=cfg,
            codes=codes,
            totals=totals,
            structured=structured,
        )
        pending = proposal.propose(sample, target, names, problem)[0]
        pending += Encodings(
            frame=sample, names=names, problem=problem
        ).propose(cfg)
        table = Table(frame=self.frame, names=names)
        copied = table.duplication(target, cfg) if pending else None
        pending += [] if copied is None else [copied]
        live = Pending.sift(pending, cfg)
        account = Account(problem=problem, frame=sample, names=names, cfg=cfg)
        demand = account.reckon(pending)
        if not pending or (live and demand.permutations > MAX_PERMUTATIONS):
            logger.debug("the scan stops before drawing; no demand")
            return None
        return demand


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Account:
    """The work of a scan on chosen rows, counted before any permutation.

    Attributes:
        problem: The encoded outcome with its folds.
        frame: The chosen rows.
        names: Candidate columns.
        cfg: Settings.
    """

    problem: Problem
    frame: pandas.DataFrame
    names: Sequence[Hashable]
    cfg: leakage.Config

    @staticmethod
    def uncapped(pending: Sequence[Pending]) -> int:
        """Candidate columns whose skill is fitted: neither capped nor out.

        Args:
            pending: The family, with the designs out of it.

        Returns:
            How many single-column skill hypotheses are fitted
            (`hypotheses.gauge`), not capped by their tie bound.
        """
        return sum(
            1
            for h in pending
            if h.mechanism == SKILL and not h.capped and len(h.columns) == 1
        )

    def ways(self) -> int:
        """Classes of the target when more than two (one-vs-rest), else 1.

        Returns:
            The classes fitted one against the rest, or 1.
        """
        classes = self.problem.classes
        return classes if classes > BINARY_CLASSES else 1

    def kinds(self) -> tuple[int, int, int]:
        """Counts the candidate columns by the work proposing them takes.

        Returns:
            Numbers (a date counts as one) and columns of at most
            `leakage.MAX_LEVELS` levels, with no gap; other columns (free
            text, whose words `fitting.basis` reads) with no gap; and columns
            with a gap, on these rows.
        """
        gaps = plain = 0
        for name in self.names:
            series = self.frame[name]
            dated = pandas.api.types.is_datetime64_any_dtype(series)
            numeric = pandas.api.types.is_numeric_dtype(series)
            numeric = dated or (
                numeric and not pandas.api.types.is_bool_dtype(series)
            )
            if series.isna().any():
                gaps += 1
            elif numeric or series.nunique() <= leakage.MAX_LEVELS:
                plain += 1
        return plain, len(self.names) - plain - gaps, gaps

    def ahead(self, pending: Sequence[Pending]) -> float:
        """Predicts the seconds of a proposed scan before any permutation.

        Args:
            pending: The family, with the designs out of it.

        Returns:
            The tie bounds (`Cost.ties`) of the columns in the family,
            proposing and records (`Cost.prepare`).
        """
        frame, names, problem = self.frame, self.names, self.problem
        cells = Encodings(frame=frame, names=names, problem=problem).assess()
        left = {h.feature for h in pending if h.outside and len(h.columns) == 1}
        reached = [n for n in names if str(n) not in left]
        fitted = self.uncapped(pending)
        work = Cost.prepare(self.kinds(), fitted, self.ways(), cells)
        ties = Cost(rows=len(frame)).ties(
            self.problem.bounded(reached), problem.classes
        )
        return work + ties

    def foreweigh(self, pending: Sequence[Pending]) -> float:
        """Predicts the seconds of settling the live hypotheses.

        Args:
            pending: The family, after `Pending.sift`.

        Returns:
            The predicted seconds (`Cost.settling`): each live hypothesis
            weighed, and each skill one's rest refitted from every other
            single-column skill design once per scored class.
        """
        live = [h for h in pending if h.statistic is not None and h.active]
        designs = sum(
            1
            for p in pending
            if p.mechanism == SKILL
            and p.data is not None
            and len(p.columns) == 1
        )
        skill = sum(
            1 for h in live if h.mechanism == SKILL and h.data is not None
        )
        fits = skill * designs * self.ways()
        return Cost(rows=len(self.frame)).settling(len(live), fits)

    def reckon(self, pending: Sequence[Pending]) -> Demand:
        """Counts the work of a scan whose hypotheses are proposed and sifted.

        Args:
            pending: The family, after `Pending.sift`.

        Returns:
            The demand; its seconds are those of the whole scan: proposing and
            records (`Cost.prepare`) and the permutations, fits, readings and
            bounds (`Cost.scan`).
        """
        cfg, problem = self.cfg, self.problem
        alpha = budget.Amount(name="alpha").exact(cfg.alpha)
        family = len(Pending.members(pending))
        total = max(
            cfg.permutations, Permutations(alpha=alpha).resamples(family)
        )
        live = [h for h in pending if h.statistic is not None and h.active]
        skill = sum(1 for h in live if h.mechanism == SKILL)
        work = total * skill * self.ways()
        draws = total if live else 0
        levels = max(problem.classes, leakage.TARGET_BINS)
        reads = draws * (len(live) - skill) * levels
        rows = len(self.frame)
        scan = Cost(rows=rows).scan(problem.task, work, draws, reads, len(live))
        return Demand(
            rows=rows,
            family=family,
            permutations=total,
            skill=skill,
            work=work,
            columns=Pending.tested(pending, self.names),
            seconds=self.ahead(pending) + scan,
        )

    def ration(
        self,
        pending: list[Pending],
        trial: Trial,
        refusal: Refusal,
        size: tuple[int, int, int],
        seconds: tuple[float | None, float | None],
        most: int,
    ) -> tuple[Demand, Screen | None, tuple[str, ...]]:
        """Counts a scan's work and declines it only when settling cannot fit.

        Each hypothesis that cannot pass its ceiling is stopped first
        (`Pending.sift`); a scan that still has one to draw for and needs more
        than `most` permutations is declined (`report.Refusal.exceed`). The
        demand is that of every hypothesis left (`reckon`). When it is over the
        budget's cap (`report.Refusal.throttle`) or the limit
        (`Demand.confine`), the hypotheses that cannot be suspects are stopped
        before drawing (`report.Trial.settle`), the weighing charged as
        `foreweigh` predicts, and the scan is counted again; it is declined only
        if it still does not fit. Settling is not attempted when its predicted
        seconds alone would pass the limit, so such a scan is declined as
        quickly as before. A scan within its limit is left as it was.

        Args:
            pending: The family, after `Pending.sift`; changed in place
                when settled.
            trial: The chosen rows with their outcome, which settle it.
            refusal: The settings and gates of a declined report.
            size: Rows, hypotheses and permutations of the scan.
            seconds: The declared time budget and the scan's limit, each None
                for no cap.
            most: The most permutations a scan may draw (`MAX_PERMUTATIONS`).

        Returns:
            The demand, the declined report (None when the scan may draw), and
            a note naming the settled hypotheses (empty when none was).
        """
        declared, limit = seconds
        cfg, problem = self.cfg, self.problem
        declined = Pending.tested(pending, self.names)
        live = Pending.sift(pending, cfg)
        demand = self.reckon(pending)
        if live and size[2] > most:
            return demand, refusal.exceed(size, most, declined), ()
        overrun = refusal.throttle(
            size, pending, problem, declined, declared
        ) or demand.confine(cfg, limit)
        charged = self.foreweigh(pending)
        upfront = SCAN_SECONDS + self.ahead(pending)
        if overrun is None or (limit is not None and upfront + charged > limit):
            return demand, overrun, ()
        stopped = trial.settle(pending)
        if not stopped:
            return demand, overrun, ()
        demand = self.reckon(pending)
        demand = dataclasses.replace(demand, seconds=demand.seconds + charged)
        overrun = refusal.throttle(
            size, pending, problem, declined, declared
        ) or demand.confine(cfg, limit)
        note = (
            f"{len(stopped)} hypotheses over their ceiling cannot be suspects "
            "(bound at or below the ceiling, or matched by the rest of the "
            "table) and drew no permutations, to fit the time limit: "
            f"{', '.join(dict.fromkeys(stopped))}"
        )
        return demand, overrun, (note,)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Probe:
    """What the planted probe found, and the published evidence.

    Attributes:
        found: Leak type to whether its plant was found, from `Vetting.probe`;
            empty when the planted copy did not fit the time left.
        published: The sentence from `Vetting.evidence`.
        left: Seconds that were left of the screen's share for the probe,
            or None for no cap.
        limit: The screen's share of the time budget, or None for no cap.
    """

    found: Mapping[str, bool]
    published: str
    left: float | None = None
    limit: float | None = None

    def disclose(self, report: Screen) -> Screen:
        """Attaches what the probe found and the published evidence to a report.

        Args:
            report: The real screen's report.

        Returns:
            The report with `Vetting.probe` set and two notes added: the
            published evidence, and the planted leaks that were not found, if
            any. When the probe did not run, `Vetting.probe` is not set and the
            second note says why.
        """
        if not self.found:
            reason = (
                "probe not run: the planted copy did not fit the "
                f"{max(self.left or 0.0, 0.0):.1f} s left of the screen's "
                f"{self.limit or 0.0:.1f} s share of the time budget"
            )
            return dataclasses.replace(
                report, notes=(*report.notes, self.published, reason)
            )
        missed = [d for d, hit in self.found.items() if not hit]
        notes = [*report.notes, self.published]
        if missed:
            notes.append(
                "on these rows the screen did not find the planted "
                + ", ".join(missed)
                + ": a leak of that kind may remain undetected"
            )
        return dataclasses.replace(report, notes=tuple(notes), probe=self.found)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """The shape of a table to screen, before any of its data is read.

    Attributes:
        rows: Rows to be screened (before `Subsample.draw`).
        columns: Candidate columns.
        classes: Classes of the target; below two means regression.
    """

    rows: int
    columns: int
    classes: int

    def bound(self) -> float:
        """Bounds the seconds of the real scan and the probe before any data.

        Every column is assumed to raise the most hypotheses a column can, so
        the bound is not below what the scans ask for; in a run
        `Budget.share` caps it.

        Returns:
            The predicted seconds of both scans, with no cap applied.
        """
        classes = self.classes
        # Named from the class count: no data is read, so no Problem exists.
        task = "classification" if classes >= MIN_CLASSES else "regression"
        seen = min(self.rows, MAX_ROWS)
        cost = Cost(rows=seen)
        split = classes if classes > BINARY_CLASSES else 1
        alpha = budget.Amount(name="alpha").exact(leakage.CERTIFIED.alpha)
        total = 0.0
        for width in (self.columns, self.columns + len(plants.DEFECTS)):
            draws = min(
                max(
                    leakage.CERTIFIED.permutations,
                    Permutations(alpha=alpha).resamples(HYPOTHESES * width + 1),
                ),
                MAX_PERMUTATIONS,
            )
            live = (HYPOTHESES - 1) * width
            levels = max(classes, leakage.TARGET_BINS)
            ties = cost.ties(width, classes) if task != "regression" else 0.0
            cells = (seen * width, seen * width * width, width * levels)
            total += ties + Cost.prepare((0, 0, width), width, split, cells)
            total += cost.scan(
                task,
                draws * width * split,
                draws,
                draws * live * levels,
                live + width,
            )
        return total
