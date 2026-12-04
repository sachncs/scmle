"""The C14 task catalog: real, simulated and planted end-to-end runs."""

from collections.abc import Callable
import dataclasses
import functools
from typing import Any

import pandas

from benchmarks import acceptance
from benchmarks.evidence.refusal import cache
from benchmarks.evidence.refusal import openml
from benchmarks.evidence.refusal import simulation


@dataclasses.dataclass(frozen=True)
class Task:
    """One end-to-end run of the product.

    Attributes:
        name: Unique name.
        kind: The task kind, such as `binary` or `survival`.
        group: `real`, `simulated` or `planted`.
        build: Returns the table, the target and the further `Project`
            arguments.
        expected: For a planted task, the gates allowed to refuse it; empty
            for an in-envelope task.
        cause: For a planted task, the defect planted.
    """

    name: str
    kind: str
    group: str
    build: Callable[[], tuple[pandas.DataFrame, Any, dict[str, Any]]]
    expected: tuple[str, ...] = ()
    cause: str = ""


# Kind, rows and shape of each simulated world, cycled: world `i` is
# `LAYOUTS[i % len(LAYOUTS)]` simulated with seed `i`.
LAYOUTS = (
    ("binary", 500, "plain"),
    ("regression", 300, "mixed"),
    ("multiclass", 1500, "plain"),
    ("survival", 800, "plain"),
    ("ordinal", 1200, "mixed"),
    ("ranking", 1500, "plain"),
    ("multilabel", 1000, "plain"),
    ("multioutput", 600, "plain"),
    ("forecast", 400, "plain"),
    ("uplift", 3000, "plain"),
    ("binary", 2000, "wide"),
    ("regression", 2000, "wide"),
    ("multiclass", 600, "mixed"),
    ("survival", 2000, "mixed"),
    ("forecast", 1000, "plain"),
    ("uplift", 1500, "mixed"),
    ("binary", 1000, "mixed"),
    ("ordinal", 400, "plain"),
    ("multilabel", 2000, "wide"),
    ("multioutput", 2000, "mixed"),
    ("ranking", 600, "mixed"),
    ("regression", 800, "plain"),
)


def worlds() -> int:
    """Simulated worlds: enough for both deciding splits of custody.

    `benchmarks.evidence.custody` needs `refusal_rate_max`'s ceiling
    minimum, `ceil(ln alpha / ln(1 - 0.05))` = 59, in each of validation
    and acceptance, so the group holds twice that. The rule was fixed
    before any added world was run: world `i` takes `LAYOUTS[i % 22]` with
    seed `i`, so the first 22 are the worlds run before.

    Returns:
        `2 * Ceiling(refusal_rate_max).minimum(alpha)`.
    """
    alpha = acceptance.load()["alpha"].value
    return 2 * acceptance.ceiling("refusal_rate_max").minimum(alpha)


def catalog() -> dict[str, Task]:
    """Every task, in the order they are run.

    The three groups are interleaved so a measurement cut short by time
    still has some of each.

    Returns:
        Task name to task.
    """
    real = [
        Task(name, kind, "real", cache.table(source, target, task, drop))
        for name, (source, kind, target, task, drop) in openml.FIRST.items()
    ]
    real.extend(
        Task(name, kind, "real", cache.table(identifier, target, task))
        for identifier, (name, kind, target, task) in (
            openml.EXTRA | openml.SUITE | openml.FURTHER
        ).items()
    )
    simulated = [
        Task(
            f"sim_{kind}_{rows}_{shape}"
            + (f"_{index // len(LAYOUTS)}" if index >= len(LAYOUTS) else ""),
            kind,
            "simulated",
            functools.partial(simulation.simulate, kind, rows, index, shape),
        )
        for index, (kind, rows, shape) in (
            (i, LAYOUTS[i % len(LAYOUTS)]) for i in range(worlds())
        )
    ]
    planted = [
        Task(
            f"planted_{defect}_{kind}_{rows}",
            kind,
            "planted",
            simulation.plant(kind, rows, defect),
            gates,
            cause,
        )
        for defect, kind, rows, gates, cause in simulation.DEFECTS
    ]
    order: list[Task] = []
    for index in range(max(len(real), len(simulated), len(planted))):
        order.extend(
            group[index]
            for group in (real, simulated, planted)
            if index < len(group)
        )
    return {task.name: task for task in order}
