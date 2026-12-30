"""Fault injections of the test-set custody and confirmation gates.

The in-process and sealed test sets, the custody journal, the stage
records a resume reads, confirmation ledgers and reusable holdouts, misused
by direct calls or by stages and resumes of real runs.
"""

import contextlib
import dataclasses
from fractions import Fraction
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy
import pandas

from benchmarks.evidence.faults import common
from benchmarks.evidence.refusal import cache
from scmle.contracts import errors


def reuse(asked: int) -> None:
    """Asks a reusable holdout `asked` queries; its terms allow three.

    Args:
        asked: Queries asked; 3 passes, 4 asks one past the session's
            answers.
    """
    from scmle.assurance.ledger.confirm import thresholdout

    allowed = 3
    size = thresholdout.Terms.minimum(queries=allowed, budget=2)
    rng = numpy.random.default_rng(5)
    rows = pandas.DataFrame({"x": rng.normal(size=size)})
    labels = pandas.Series(rng.integers(0, 2, size), name="y")
    terms = thresholdout.Terms(size=size, queries=allowed, budget=2)
    guard = thresholdout.Thresholdout((rows, labels), (rows, labels), terms)
    for ignored in range(asked):
        guard.query(
            lambda frame, target: ((frame["x"] > 0) == (target > 0)).astype(
                float
            )
        )


def rejournal(foreign: bool) -> None:
    """Resumes a reusable holdout from a journal of other rows, or its own.

    Args:
        foreign: True plants a journal written for other holdout rows;
            False resumes from the session's own journal.
    """
    from scmle.assurance.ledger.confirm import thresholdout

    size = thresholdout.Terms.minimum()
    rng = numpy.random.default_rng(6)
    rows = pandas.DataFrame({"x": rng.normal(size=size)})
    labels = pandas.Series(rng.integers(0, 2, size), name="y")
    other = pandas.Series(1 - labels, name="y")
    with tempfile.TemporaryDirectory() as folder:
        journal = Path(folder) / "journal.json"
        writer = (rows, other) if foreign else (rows, labels)
        thresholdout.Thresholdout(
            (rows, labels), writer, journal=journal
        ).query(
            lambda frame, target: ((frame["x"] > 0) == (target > 0)).astype(
                float
            )
        )
        thresholdout.Thresholdout((rows, labels), (rows, labels)).resume(
            journal
        )


# OpenML 1461 (bank marketing, 45211 calls): the cached binary table large
# enough for a reusable holdout under Thresholdout's default terms.
BANK = 1461


# The confirmation set's share of a charter run's rows: a quarter (the
# charter's `confirmation_fraction`) of the four fifths not held for test;
# 4322 of the 21613 house sales in a measured run.
HELD = 0.2


# Slack over the expected size for the stratified rounding of both splits.
SLACK = 1.05


# Policy: time budget, in seconds, of the reuse-journal charter run. Its
# 26214 bank calls (the rows a confirmation set of `thresholdout.Terms.minimum`
# needs) take far longer to prepare than the `common.BUDGET` runs of 400
# rows: preparation (curation, admissibility, the ledger) was measured at
# 98 s and 240.5 s on a shared machine (load average about 54), and in the
# slower run the 180 s budget left no trial window, so the control blocked
# at `train.first_trial` instead of passing. The product then reported
# about 2707 s as the smallest budget that fits; the largest such estimate
# observed, rounded up to the hour, keeps the control's outcome a property
# of the reuse journal rather than of machine load. A budget is a ceiling:
# the fast settings end the run once their few candidates are tried.
JOURNALED = 3600


def planter(fault: str, other: common.Task) -> type:
    """A plugin stage that leaves a reuse journal in the run directory.

    It runs right after the reservation, before the exploration opens `C`:
    the place a stale `thresholdout_journal.json` of another session would
    be found by the run's reuse session.

    Args:
        fault: `foreign` (a journal written for `other`, rows the run does
            not hold) or `none` (writes nothing).
        other: Rows of the same table outside the run, and their target.

    Returns:
        The `Stage` subclass.
    """
    from scmle.assurance.ledger import governed
    from scmle.assurance.ledger.confirm import thresholdout
    from scmle.pipeline.stages import interface
    from scmle.pipeline.stages import reservation
    import scmle.runtime.state

    class Plant(interface.Stage):
        """Leaves a reuse journal of other rows before `C` opens."""

        state = scmle.runtime.state.Progress.VALIDATING
        requires = (reservation.Reservation,)

        def describe(self, context: Any) -> str:
            """Names the stage.

            Args:
                context: The run context; not consulted.

            Returns:
                The stage's reason text.
            """
            del context
            return f"plugin stage (journal {fault})"

        def execute(self, board: Any) -> None:
            """Writes one answered session on `other` as the run's journal.

            Args:
                board: The run's board holding the run's store.
            """
            if fault != "foreign":
                return
            frame, target, ignored = other
            labels = pandas.Series(frame[target] == "2", name=target)
            rows = (frame.drop(columns=[target]), labels)
            terms = thresholdout.Terms(size=len(frame), queries=1, budget=1)
            folder = Path(board.services.store.directory)
            thresholdout.Thresholdout(
                rows, rows, terms, journal=folder / governed.JOURNAL
            ).query(lambda *scored: numpy.zeros(len(scored[1])))

    return Plant


def replanted(fault: str, limits: dict[str, int] | None = None) -> Any:
    """Runs a signed `thresholdout` charter on real bank calls with `planter`.

    The charter is the C8 search's (`bypass.CHARTER`) with rules whose
    failure policy is `thresholdout`, so the confirmation also runs the
    reuse session `governed.Replication` journals in the run directory. The
    run keeps enough calls for a confirmation set of
    `thresholdout.Terms.minimum` rows; the calls it leaves out are the other
    rows of the planted journal.
    Each call keeps its own register of spent confirmation sets (in its own
    lab folder): the fault and its control sign the same charter over the
    same rows, so a shared register would block the control at
    `confirm.single_use` for the fault run's use of `C`.

    Args:
        fault: As for `planter`.
        limits: The charter's reuse limits (`budget.Reuse`, as `queries`
            and `budget`), or None for the `thresholdout` defaults.

    Returns:
        The completed run.
    """
    import math

    from benchmarks.evidence import bypass
    from scmle.assurance.charter import rules
    from scmle.assurance.ledger import confirm
    from scmle.assurance.ledger.confirm import thresholdout
    from scmle.runtime import plugins

    calls = cache.fetch(BANK, 10**6)
    kept = math.ceil(SLACK * thresholdout.Terms.minimum() / HELD)
    frame = calls.sample(kept, random_state=common.SEED)
    rest = calls.drop(index=frame.index).reset_index(drop=True)
    lab = bypass.Lab(Path(tempfile.mkdtemp(prefix="faults-")))
    procedure = dataclasses.replace(
        rules.Procedure(), failure=confirm.THRESHOLDOUT
    )
    bare = lab.folder / "charter.json"
    budget = json.loads(json.dumps(bypass.CHARTER["budget"]))
    if limits is not None:
        budget["reuse"] = limits
    bare.write_text(
        json.dumps(
            {
                **bypass.CHARTER,
                "budget": budget,
                "rules": procedure.encode(),
            }
        ),
        encoding="utf-8",
    )
    key = lab.folder / "key.txt"
    key.write_text(bypass.KEY, encoding="utf-8")
    path = lab.folder / "signed.json"
    bypass.cli(
        [
            "charter",
            "sign",
            str(bare),
            "--output",
            str(path),
            "--key-file",
            str(key),
        ]
    )
    name = f"faults-journal-{fault}"
    plugins.REGISTRY.enrol(
        plugins.Kind.STAGES, name, planter(fault, (rest, "Class", {}))
    )
    try:
        with bypass.environ(
            SCMLE_SIGNING_KEY=bypass.KEY,
            SCMLE_CONFIRMATIONS=str(lab.folder / "confirmations"),
        ):
            return common.launch(
                frame.reset_index(drop=True),
                "Class",
                task="classification",
                charter=path,
                budget=JOURNALED,
            )
    finally:
        plugins.REGISTRY.withdraw(plugins.Kind.STAGES, name)


class Exhausted:
    """The reuse session of a signed `thresholdout` charter run, run dry.

    The run is `replanted`'s, with no journal planted. Its analyst
    (`governed.Replication`) asks one query per survivor column; under
    `SPARE` the second query is past the session's answers and the gate
    refuses it. The session does not raise: `confirmed_claims.json` records
    its registered claim with status `exhausted` (`thresholdout.EXHAUSTED`)
    and the session journal (`governed.JOURNAL`) the answers given, the
    run's record of the block.

    Attributes:
        SPARE: The reuse limits of the exhausted run: one answer, so the
            analyst's second survivor query is past the session's answers.
            The smallest limits `budget.Reuse` accepts, so any run with two
            survivor columns plants it.
        ASKED: Survivor queries the exhausted run must ask for the fault to
            be planted: one more than `SPARE` answers.
        GATE: The gate that blocks, with its registered site.
    """

    SPARE = {"queries": 1, "budget": 1}
    ASKED = SPARE["queries"] + 1
    GATE = (
        "confirm.reuse_exhausted",
        "scmle.assurance.ledger.confirm.thresholdout:Thresholdout.query",
    )

    def run(self, limited: bool) -> Any:
        """Runs the charter and reads the reuse session it recorded.

        Args:
            limited: True signs the charter with `SPARE` as its reuse
                limits (the fault); False keeps the `thresholdout` defaults
                (the control).

        Returns:
            A `common.Recorded` block by `confirm.reuse_exhausted` when the
            recorded status is `exhausted`; otherwise the completed run.

        Raises:
            InputError: If the run recorded no reuse session, or, under
                `SPARE`, its analyst asked fewer than `ASKED` queries, so
                the fault was not planted.
        """
        from scmle.assurance.ledger import governed
        from scmle.assurance.ledger.confirm import thresholdout

        run = replanted("none", self.SPARE if limited else None)
        claims = common.text(run, "confirmed_claims.json")
        journal = common.text(run, governed.JOURNAL)
        registered = (
            json.loads(claims).get("registered_claims", {}) if claims else {}
        )
        if thresholdout.CLAIM not in registered or not journal:
            raise errors.InputError(
                "the run recorded no reuse session (no registered "
                f"{thresholdout.CLAIM!r} claim or no {governed.JOURNAL})"
            )
        status = registered[thresholdout.CLAIM]["status"]
        answers = json.loads(journal)["asked"]
        if status == thresholdout.EXHAUSTED:
            return common.Recorded(
                *self.GATE,
                f"confirmed_claims.json records the reuse session "
                f"{status} after {answers} answers ({governed.JOURNAL})",
            )
        if limited and answers < self.ASKED:
            raise errors.InputError(
                f"the analyst asked {answers} queries, fewer than "
                f"{self.ASKED}; the reuse limits were not reached"
            )
        return run


def confirmation(times: int, seen: bool = False) -> None:
    """Runs the single confirmation on a real ledger `times` times.

    Args:
        times: 1 passes; 2 injects a second use of the confirmation set.
        seen: Whether the ledger first records that every candidate has
            seen the confirmation split `C` (`Ledger.expose`), so its
            promotion evidence would come from seen rows.
    """
    from scmle.assurance.custody import sealed
    from scmle.assurance.ledger import confirm
    from scmle.assurance.ledger import controls
    from scmle.assurance.ledger import explore
    from scmle.assurance.ledger import online_fdr
    import scmle.assurance.ledger.ledger
    from scmle.data.splitting import splitters

    def world(rows: int, seed: int) -> tuple[pandas.DataFrame, pandas.Series]:
        rng = numpy.random.default_rng(seed)
        features = pandas.DataFrame(
            {f"n{i}": rng.normal(size=rows) for i in range(6)}
        )
        target = 0.6 * features["n0"] + rng.normal(size=rows)
        return features, pandas.Series(target, name="y")

    alpha = Fraction(1, 20)
    ledger = scmle.assurance.ledger.ledger.Ledger.create(
        None,
        charter_hash="c" * 64,
        config=online_fdr.Settings(
            rule=online_fdr.ELOND, alpha=Fraction(1, 10)
        ),
        alpha=alpha,
        seed=3,
    )
    features, target = world(600, 1)
    explore.Plan.hypothesize(features, explore.NUMERIC).explore(
        ledger, features, target
    )
    ledger.negatives(
        controls.Control.summarize(
            "permuted_target", "strata", 6, (0,) * 20
        ).encode()
    )
    rows, labels = world(500, 2)
    locked = splitters.lockbox.Resident(rows, labels, tuple(range(len(rows))))
    source = sealed.Locker("C", locked, sealed.Journal())
    if seen:
        from scmle.assurance.ledger import usage

        ledger.expose("C", (usage.Use.fingerprint(rows, labels),))
    for ignored in range(times):
        confirm.Opening.confirm(ledger, source, alpha=alpha)


def rerun(again: bool) -> Any:
    """Runs a signed charter on a real binary table, once or twice.

    The charter and its signature are those of the C8 search
    (`bypass.charter`, signed by the `scmle charter sign` command). Both
    runs write to the same output directory, the scope in which the
    product records a confirmation set's use (`scmle.assurance.ledger.usage`
    documents that another output directory does not see the record).

    Args:
        again: Whether to run the same charter on the same rows a second
            time, the second use of its confirmation set (the fault).

    Returns:
        The last completed run.
    """
    from benchmarks.evidence import bypass

    frame, target, options = common.clean("binary", "real")
    lab = bypass.Lab(Path(tempfile.mkdtemp(prefix="faults-")))
    path = bypass.charter(lab)
    options = {**options, "directory": lab.folder / "runs"}
    with bypass.environ(SCMLE_SIGNING_KEY=bypass.KEY):
        result = common.launch(frame, target, charter=path, **options)
        if again:
            result = common.launch(frame, target, charter=path, **options)
    return result


def resident(fault: str) -> None:
    """Misuses or uses the in-process test set once.

    Args:
        fault: `bind` (bind twice), `open` (a wrong token) or `none`.
    """
    from scmle.data.splitting import splitters

    locked = splitters.lockbox.Resident(
        pandas.DataFrame({"a": [1.0, 2.0]}), pandas.Series([0, 1]), (0, 1)
    )
    locked.bind("selection")
    if fault == "bind":
        locked.bind("another")
    token = "wrong" if fault == "open" else locked.mint()
    locked.open(token, "selection")


def sealed(fault: str) -> None:
    """Asks the seal an enrolled stage sees for the test set once.

    Args:
        fault: `bind`, `open` (each refused and journaled) or `none` (reads
            only the row ids).
    """
    from scmle.assurance.custody import journal
    from scmle.data.splitting import splitters
    from scmle.pipeline.stages import defaults

    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    record = journal.Journal(folder / "custody" / "run.jsonl", "run")
    record.start("config")
    inner = splitters.lockbox.Resident(
        pandas.DataFrame({"a": [1.0, 2.0]}), pandas.Series([0, 1]), (0, 1)
    )
    seal = defaults.Seal(inner, record, "faults")
    if fault == "bind":
        seal.bind("plugin")
    if fault == "open":
        seal.open("0" * 32, None)
    if tuple(seal.ids) != (0, 1):
        raise errors.InputError(f"the seal lost the row ids: {seal.ids}")


def vault(fault: str) -> None:
    """Misuses or uses the sealed test-set process once.

    Args:
        fault: `bind` (bind twice), `open` (a wrong token) or `none`.
    """
    import scmle.assurance.custody.vault

    locked = scmle.assurance.custody.vault.Vault(
        pandas.DataFrame({"a": [1.0, 2.0, 3.0]}),
        pandas.Series([0, 1, 0]),
        (10, 11, 12),
    )
    try:
        locked.bind("selection")
        if fault == "bind":
            locked.bind("another")
        token = "wrong" if fault == "open" else locked.mint()
        locked.open(token, "selection")
    finally:
        locked.close()


def tamper(path: Path, fault: str) -> None:
    """Damages a custody journal file the way its chain must detect.

    Args:
        path: The journal (`.jsonl`); its sealed head is left alone.
        fault: `truncated` (its last entry removed, so the chain stops
            below its head) or `garbled` (its last line cut in half and
            ended with a newline, so a flushed line is not JSON; a cut line
            with no newline is read as an unflushed append and ignored).

    Raises:
        InputError: For another fault.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if fault == "truncated":
        body = "\n".join(lines[:-1]) + "\n"
    elif fault == "garbled":
        body = "\n".join([*lines[:-1], lines[-1][: len(lines[-1]) // 2]]) + "\n"
    else:
        raise errors.InputError(f"unknown journal damage {fault!r}")
    path.write_text(body, encoding="utf-8")


def custody(fault: str) -> None:
    """Resumes a run against its custody journal once.

    Args:
        fault: `opened` (the test set was opened, then resumed), `edited`
            (a verdict's reviewer was rewritten, then read), `truncated` or
            `garbled` (`tamper`, then read) or `none`.
    """
    from scmle.assurance.custody import journal

    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    record = journal.Journal(folder / "custody" / "run_x.jsonl", "run_x")
    record.start("hash")
    record.decide("PLANNING", approved=False, reviewer="alice", reason="no")
    if fault == "opened":
        record.witness()
    if fault == "edited":
        lines = record.path.read_text(encoding="utf-8").splitlines()
        lines[1] = lines[1].replace("alice", "bob")
        record.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if fault in ("truncated", "garbled"):
        tamper(record.path, fault)
    if fault in ("edited", "truncated", "garbled"):
        record.read()
        return
    record.admit()


def resumed(fault: str) -> None:
    """Reads a run's stage records back once, as a resume does.

    Args:
        fault: `edited` (a written record's seconds were rewritten, then
            read) or `none`.
    """
    from scmle.pipeline import archive
    from scmle.runtime import state

    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    records = archive.Directory(folder, "hash")
    records.record(0, "Profile", state.Progress.PROFILING, 1.0)
    path = records.path(0, "Profile")
    if fault == "edited":
        body = json.loads(path.read_text(encoding="utf-8"))
        body["seconds"] = 0.5
        path.write_text(json.dumps(body), encoding="utf-8")
    records.read()


def revisit(fault: str) -> Any:
    """Resumes a real binary run through `Project.resume`.

    The run is first stopped: a reviewer rejects its plan, or (for
    `opened`) it completes and its evaluation and completion marker are
    deleted. The resume brings a reviewer that approves the plan.

    Args:
        fault: `opened` (the test set was opened before the resume),
            `journal` (the plan's verdict in the custody journal was
            rewritten), `records` (a stage record's seconds were rewritten),
            `truncated` or `garbled` (the custody journal damaged, `tamper`) or
            `none`.

    Returns:
        The resumed run.

    Raises:
        InputError: For an unknown fault, or a stopped run that did not
            leave exactly one run directory.
    """
    import scmle.api.project

    if fault not in (
        "opened",
        "journal",
        "records",
        "truncated",
        "garbled",
        "none",
    ):
        raise errors.InputError(f"unknown resume fault {fault!r}")
    frame, target, options = common.clean("binary", "real")
    folder = Path(tempfile.mkdtemp(prefix="faults-"))
    approve = fault == "opened"
    project = scmle.api.project.Project(
        data=frame,
        target=target,
        budget=common.BUDGET,
        directory=folder,
        checkpoints=(common.reviewer(approve=approve),),
        **{**common.FAST, **options},
    )
    with contextlib.suppress(errors.BlockedError):
        project.run()
    found = [p for p in folder.iterdir() if p.name.startswith("run_")]
    if len(found) != 1:
        raise errors.InputError(f"expected one run in {folder}: {found}")
    run = found[0]
    if fault == "opened":
        (run / "evaluation.json").unlink()
        (run / "complete.json").unlink()
    if fault == "journal":
        path = folder / "custody" / f"{run.name}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        index = max(i for i, t in enumerate(lines) if "PLANNING" in t)
        lines[index] = lines[index].replace('"fault"', '"edited"')
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if fault in ("truncated", "garbled"):
        tamper(folder / "custody" / f"{run.name}.jsonl", fault)
    if fault == "records":
        path = min((run / "stages").glob("*.json"))
        body = json.loads(path.read_text(encoding="utf-8"))
        body["seconds"] = body["seconds"] + 1.0
        path.write_text(json.dumps(body), encoding="utf-8")
    return scmle.api.project.Project.resume(
        run, data=frame, checkpoints=(common.reviewer(approve=True),)
    )


def plugin(fault: str) -> type:
    """A plugin stage that reaches for the locked test rows.

    It is enrolled through the public plugin registry (kind `stages`) and
    runs after model selection, before the final evaluation: the place a
    third-party stage would read the test rows to tune on them.

    Args:
        fault: `bind` (binds the test set for its own use, so the final
            evaluation binds it a second time), `open` (opens it with a
            token it guessed) or `none` (touches nothing).

    Returns:
        The `Stage` subclass.
    """
    from scmle.pipeline.stages import interface
    from scmle.pipeline.stages import profiling
    from scmle.pipeline.stages import selecting
    import scmle.runtime.state

    class Reach(interface.Stage):
        """Reaches for the locked test rows after selection."""

        state = scmle.runtime.state.Progress.SELECTING
        requires = (selecting.Selection,)

        def describe(self, context: Any) -> str:
            """Names the stage.

            Args:
                context: The run context; not consulted.

            Returns:
                The stage's reason text.
            """
            del context
            return f"plugin stage ({fault})"

        def execute(self, board: Any) -> None:
            """Binds or opens the locked test rows.

            Args:
                board: The run's board holding the partition and its split.
            """
            locked = board.get(profiling.Partition).split.test
            if fault == "bind":
                locked.bind("plugin")
            if fault == "open":
                locked.open("0" * 32, None)

    return Reach


def peek(fault: str, chartered: bool = False, enrolled: bool = True) -> Any:
    """Runs the real binary task with a `plugin` stage added.

    Args:
        fault: As for `plugin`.
        chartered: Whether a signed charter governs the run, which seals
            the test rows into a vault process (`vault.*` gates); without
            it they stay in this process (`split.resident.*` gates).
        enrolled: Whether the stage is enrolled through the plugin
            registry, where it runs confined and the seal refuses it
            (`split.enrolled`), or passed in the orchestrator's own stage
            sequence (`Orchestrator(stages=...)`), which is not confined,
            so the locked set's own gates see the call.

    Returns:
        The completed run.
    """
    from benchmarks.evidence import bypass
    from scmle.runtime import engine
    from scmle.runtime import plugins

    frame, target, options = common.clean("binary", "real")
    name = f"faults-peek-{fault}"
    stage = plugin(fault)
    sequence = None
    if enrolled:
        plugins.REGISTRY.enrol(plugins.Kind.STAGES, name, stage)
    else:
        from scmle.pipeline.stages import defaults

        sequence = engine.CLASSES.order(
            (*defaults.Confined.sequence(), stage())
        )
    try:
        if not chartered:
            return common.launch(frame, target, stages=sequence, **options)
        lab = bypass.Lab(Path(tempfile.mkdtemp(prefix="faults-")))
        path = bypass.charter(lab)
        with bypass.environ(SCMLE_SIGNING_KEY=bypass.KEY):
            return common.launch(
                frame, target, stages=sequence, charter=path, **options
            )
    finally:
        if enrolled:
            plugins.REGISTRY.withdraw(plugins.Kind.STAGES, name)
