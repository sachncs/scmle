"""The project configuration and the rules that span its sections.

A configuration is stored with single-word keys (see `sections`) and read in
that layout or by field name. Its hash is taken on the old, version-1
layout, so renaming a key or a field never changes the hash a run is known
by.
"""

import hashlib
import json
import logging
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import Self

import pydantic

from scmle.contracts import errors
from scmle.contracts import records
from scmle.contracts.tasks import graph
from scmle.contracts.tasks import kinds
from scmle.contracts.tasks import sections

logger = logging.getLogger(__name__)

CONFIG_VERSION = 1
FAST_BUDGET_SECONDS = 300
FAST_SEARCH_MODELS = 1
FAST_SEARCH_CONFIGS = 3
MIN_ORDINAL_LEVELS = 3
MIN_TARGETS = 2

# Fields added after version 1, per section, with the value the version-1
# layout meant by their absence. A configuration at that value anchors
# without the field, so its hash is the one it had before the field existed.
ADDED: dict[str, dict[str, Any]] = {
    "data": {"cutoff": None},
    "validation": {"entities": "known"},
}
# Top-level fields added after version 1, with the value the version-1
# layout meant by their absence (every version-1 run kept the full ledger).
APPENDED: dict[str, Any] = {"mode": "full"}
# Top-level fields that say where the machine keeps state, not what the
# project is; they never enter the hashed layout, so a run is known by the
# same hash on every machine.
LOCAL = frozenset({"home"})

TIMED = frozenset({"temporal", "rolling", "grouped_temporal"})
"""Strategies that need `data.time`; mirrors
`scmle.data.splitting.splitters.splitter.TIMED`, which this layer cannot
import."""

FAIRNESS_WEIGHT = "fairness_weight"
"""Weight column the reweighing mitigation adds to development rows."""


class Config(sections.Section):
    """The explicit, versioned specification of an ML project."""

    vocabulary: ClassVar[dict[str, str]] = {
        "feature_graph": "derivation",
        "leakage_policy": "leakage",
        "charter_path": "charter",
        "ledger_rule": "ledger",
        "confirmation_rule": "confirmation",
        "confirmation_failure_policy": "failure",
        "leakage_attestations": "attestations",
    }

    version: int = CONFIG_VERSION
    data: sections.Dataset
    task: kinds.TaskRequest = "auto"
    metric: str | None = None
    validation: sections.Validation = pydantic.Field(
        default_factory=sections.Validation
    )
    resources: sections.Resources = pydantic.Field(
        default_factory=sections.Resources
    )
    search: sections.Search = pydantic.Field(default_factory=sections.Search)
    strategies: sections.Strategies = pydantic.Field(
        default_factory=sections.Strategies
    )
    models: sections.Candidates = pydantic.Field(
        default_factory=sections.Candidates
    )
    derivation: graph.Derivation = pydantic.Field(
        default_factory=graph.Derivation
    )
    ensemble: sections.Stacking = pydantic.Field(
        default_factory=sections.Stacking
    )
    selection: sections.Selection = pydantic.Field(
        default_factory=sections.Selection
    )
    decision: sections.Threshold = pydantic.Field(
        default_factory=sections.Threshold
    )
    fairness: sections.Parity = pydantic.Field(default_factory=sections.Parity)
    problem: sections.Problem = pydantic.Field(default_factory=sections.Problem)
    leakage: Literal["warn", "block"] = "warn"
    # Path of an analysis charter. When set, the run splits the development
    # rows into exploration and sealed confirmation sets.
    charter: str | None = None
    # Choices for the claim ledger of a charter run. `ledger`
    # is the online FDR rule for exploration: e-LOND is valid under arbitrary
    # dependence; LORD++ and SAFFRON assume independent p-values.
    # `confirmation` adjusts the survivors tested once on `C`.
    ledger: Literal["e-lond", "lord++", "saffron"] = "e-lond"
    confirmation: Literal["bh", "by", "holm", "bonferroni"] = "by"
    failure: Literal["unconfirmed"] = "unconfirmed"
    # How much of the project shares one error budget (see
    # `scmle.pipeline.stages.modes`): `off` tests every decision and every
    # exploration hypothesis by its plain p-value at its level, with no
    # correction (`online_fdr.Unadjusted`); `decisions` tests each against
    # 1 / alpha with its own valid e-value and shares no wealth
    # (`online_fdr.Separate`); `promotion` adds an alpha-spending budget over
    # promotions only and leaves the rest unadjusted; `full` is the shared
    # lifecycle budget (an e-LOND discovery stream and an alpha-spending
    # promotion stream). Only `full` anchors the exploration ledger in the
    # ledger home, so its wealth carries across runs (`Mode.rule`,
    # `Mode.registry`).
    mode: Literal["off", "decisions", "promotion", "full"] = "full"
    # The ledger home: the folder that keeps each data identity's anchored
    # exploration ledger and decision streams across runs and output folders
    # (`scmle.assurance.ledger.home`). None reads `$SCMLE_LEDGER_HOME`, else
    # the per-user folder beside the confirmation register. It is machine
    # state, so it never enters the configuration hash (`LOCAL`).
    home: str | None = None
    # JSON file of per-column attestations that a strong predictor flagged by
    # the leakage screen is legitimate (charter runs only; see
    # `scmle.assurance.admissibility.attestations`).
    attestations: str | None = None

    @pydantic.model_validator(mode="before")
    @classmethod
    def lag(cls, values: Any) -> Any:
        """Turns `data.delays` into lagged nodes and exclusions.

        The expansion is idempotent, so a saved configuration (which already
        contains the nodes) loads unchanged.

        Args:
            values: The raw specification.

        Returns:
            The specification with a lagged node for each delayed column and
            those columns excluded; unchanged if it is not a dict or has no
            delays.
        """
        if not isinstance(values, dict):
            return values
        values = cls.normalize(values)
        record = sections.Dataset.normalize(values.get("data"))
        delays = record.get("delays") or {}
        if not delays:
            return values
        declared = values.get("derivation")
        layout = (
            declared.model_dump()
            if isinstance(declared, graph.Derivation)
            else dict(declared or {})
        )
        nodes = list(layout.get("nodes", []))
        present = {node["name"] for node in nodes}
        for column, delay in delays.items():
            name = f"{column}{graph.DELAYED_SUFFIX}"
            if name not in present:
                nodes.append(
                    {
                        "name": name,
                        "op": "lag",
                        "inputs": [column],
                        "params": {"k": delay},
                    }
                )
        excluded = list(record.get("excluded", []))
        excluded += [c for c in delays if c not in excluded]
        logger.debug("lagged %d delayed columns", len(delays))
        return {
            **values,
            "data": {**record, "excluded": excluded},
            "derivation": {**layout, "nodes": nodes},
        }

    @pydantic.model_validator(mode="before")
    @classmethod
    def expand(cls, values: Any) -> Any:
        """Turns a forecasting request into targets and series features.

        `data.target` is the series value; the expansion points the target at
        the first future-value column, lists them all as targets and adds the
        lag / rolling / calendar feature nodes and records the value column.
        It is idempotent, so a saved configuration loads unchanged.

        Args:
            values: The raw specification.

        Returns:
            The expanded specification; unchanged if the task is not
            `forecast`, no horizon is set or `value` is already set
            (already expanded).
        """
        if not isinstance(values, dict) or values.get("task") != "forecast":
            return values
        values = cls.normalize(values)
        record = sections.Dataset.normalize(values.get("data"))
        if record.get("value") or not record.get("horizon"):
            return values
        value, horizon = record["target"], int(record["horizon"])
        names = cls.horizons(value, horizon)
        declared = values.get("derivation")
        layout = (
            declared.model_dump()
            if isinstance(declared, graph.Derivation)
            else dict(declared or {})
        )
        known = list(layout.get("nodes", []))
        present = {node["name"] for node in known}
        added = [
            node
            for node in graph.Node.featurize(record, value)
            if node["name"] not in present
        ]
        logger.debug(
            "expanded a forecast of horizon %d with %d feature nodes",
            horizon,
            len(added),
        )
        return {
            **values,
            "data": {
                **record,
                "value": value,
                "target": names[0],
                "targets": names,
            },
            "derivation": {**layout, "nodes": known + added},
        }

    @pydantic.model_validator(mode="after")
    def check(self) -> Self:
        """Validates constraints that span several fields.

        Returns:
            The specification, unchanged.

        Raises:
            ValueError: If the combination of fields is inconsistent, for
                example a validation strategy without the column it needs, or
                a task without (or, for other tasks, with) its task-specific
                data columns.
        """
        data, validation = self.data, self.validation
        self.partitioned()
        self.ordered()
        self.streamed()
        self.targeted()
        if (self.task == "uplift") != (data.treatment is not None):
            raise errors.InputError(
                "uplift tasks need data.treatment, and only uplift "
                "tasks may set it"
            )
        if (self.task == "ranking") != (data.query is not None):
            raise errors.InputError(
                "ranking tasks need data.query, and only ranking "
                "tasks may set it"
            )
        self.exclusive()
        wanted = self.selection.maximize
        if wanted and self.metric and wanted != self.metric:
            raise errors.InputError(
                f"selection.maximize '{wanted}' conflicts with metric "
                f"'{self.metric}'"
            )
        if validation.embargo and not data.time:
            raise errors.InputError("validation.embargo requires data.time")
        return self

    @property
    def primary(self) -> str | None:
        """The metric to optimize: `metric`, else `selection.maximize`."""
        return self.metric or self.selection.maximize

    @property
    def brief(self) -> bool:
        """Whether the time budget is short enough to shrink the search."""
        return self.resources.budget < FAST_BUDGET_SECONDS

    def budgeted(self) -> sections.Search:
        """Returns the search settings in force, reduced under a short budget.

        Returns:
            The configured search settings; when the time budget is under 300
            seconds, `leaders` is capped at 1 and `configurations` at 3.
        """
        if not self.brief:
            return self.search
        return self.search.model_copy(
            update={
                "leaders": min(self.search.leaders, FAST_SEARCH_MODELS),
                "configurations": min(
                    self.search.configurations, FAST_SEARCH_CONFIGS
                ),
            }
        )

    def effective(self) -> sections.Strategies:
        """Returns the strategy settings in force, reduced under a short budget.

        Returns:
            The configured strategy settings; when the time budget is under
            300 seconds, `leaders` is capped at 1.
        """
        if not self.brief:
            return self.strategies
        return self.strategies.model_copy(
            update={"leaders": min(self.strategies.leaders, FAST_SEARCH_MODELS)}
        )

    def canonize(self) -> str:
        """Returns a key-sorted, whitespace-free JSON rendering."""
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )

    def anchor(self) -> records.Layout:
        """Returns the configuration in its version-1 layout (old field names).

        Returns:
            The JSON dump with every section moved back to its old field
            names, each field of `ADDED` and `APPENDED` left out at its
            implied value and the fields of `LOCAL` left out, the layout
            `digest` is taken on.
        """
        stored = self.model_dump(mode="json")
        layout = (
            sections.Vocabulary(words=self.vocabulary)
            .origin()
            .downgrade(stored)
        )
        for name, kind in self.parts().items():
            layout[name] = (
                sections.Vocabulary(words=kind.vocabulary)
                .origin()
                .downgrade(layout[name])
            )
        for name, fields in ADDED.items():
            for field, implied in fields.items():
                if layout[name].get(field) == implied:
                    del layout[name][field]
        for field, implied in APPENDED.items():
            if layout.get(field) == implied:
                del layout[field]
        for field in LOCAL:
            layout.pop(field, None)
        return layout

    def digest(self) -> str:
        """Returns a short deterministic hash of the version-1 layout."""
        text = json.dumps(self.anchor(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    @staticmethod
    def horizons(value: str, horizon: int) -> list[str]:
        """Returns the future-value target names `<value>__h1 .. <value>__h<H>`.

        Args:
            value: The series value column.
            horizon: The number of future steps.

        Returns:
            One name for each step from 1 to `horizon`, in step order.
        """
        return [
            f"{value}{graph.HORIZON_SEPARATOR}{k}"
            for k in range(1, horizon + 1)
        ]

    @classmethod
    def parts(cls) -> dict[str, type[sections.Section]]:
        """Returns each configuration field that holds a spelled section.

        Returns:
            Field name to the section class it holds.
        """
        found = {}
        for name, field in cls.model_fields.items():
            kind = field.annotation
            if isinstance(kind, type) and issubclass(kind, sections.Section):
                found[name] = kind
        return found

    @classmethod
    def renamed(cls) -> dict[str, str]:
        """Returns every renamed configuration key as old to new dotted paths.

        Returns:
            For example `data.group_column` to `data.group` and
            `validation.horizon_rows` to `validation.rolling.horizon`.
        """
        found = dict(cls.vocabulary)
        for name, kind in cls.parts().items():
            found |= {
                f"{name}.{old}": f"{name}.{new}"
                for old, new in kind.vocabulary.items()
            }
        return found

    def partitioned(self) -> None:
        """Checks the validation strategy against the columns it needs.

        Raises:
            ValueError: If a strategy lacks its column, the row options do
                not fit the strategy, feature delays are inconsistent, or
                stratified validation is used with a task that has no classes.
        """
        data, validation = self.data, self.validation
        if validation.strategy == "group" and not (data.group or data.query):
            raise errors.InputError(
                "strategy 'group' requires data.group "
                "(or data.query for ranking)"
            )
        if validation.strategy in TIMED and not data.time:
            raise errors.InputError(
                f"strategy '{validation.strategy}' requires data.time"
            )
        if validation.strategy == "grouped_temporal" and not data.group:
            raise errors.InputError(
                "strategy 'grouped_temporal' requires data.group and data.time"
            )
        if (
            validation.horizon or validation.window
        ) and validation.strategy not in ("rolling", "auto"):
            raise errors.InputError(
                "validation.horizon and validation.window apply to the rolling "
                "strategy"
            )
        if validation.entities == "unseen" and not data.group:
            raise errors.InputError(
                "validation.entities 'unseen' requires data.group"
            )
        if data.delays and not data.time:
            raise errors.InputError("data.delays requires data.time")
        if any(delay < 1 for delay in data.delays.values()):
            raise errors.InputError("feature delays must be at least 1 row")
        stale = [
            node.name
            for node in self.derivation.nodes
            if set(node.inputs) & set(data.delays)
            and not node.name.endswith(graph.DELAYED_SUFFIX)
        ]
        if stale:
            raise errors.InputError(
                f"feature nodes {stale} read a delayed column directly; "
                f"read '<column>{graph.DELAYED_SUFFIX}' instead"
            )
        if validation.strategy == "stratified" and self.task in (
            "regression",
            "survival",
            "ordinal",
            "ranking",
            "multilabel",
            "multioutput",
            "forecast",
            "uplift",
        ):
            raise errors.InputError(
                f"stratified validation is undefined for {self.task}"
            )

    def ordered(self) -> None:
        """Checks that survival and ordinal tasks have their columns.

        Raises:
            ValueError: If the event column or the ordinal order does not
                match the task, the order repeats a label, or an ordinal task
                has fewer than three levels.
        """
        data = self.data
        if (self.task == "survival") != (data.event is not None):
            raise errors.InputError(
                "survival tasks need data.event, and only survival tasks "
                "may set it"
            )
        if (self.task == "ordinal") != bool(data.order):
            raise errors.InputError(
                "ordinal tasks need data.order, and only ordinal tasks "
                "may set it"
            )
        if len(set(data.order)) != len(data.order):
            raise errors.InputError("data.order must not repeat a label")
        if self.task == "ordinal" and len(data.order) < MIN_ORDINAL_LEVELS:
            raise errors.InputError("ordinal tasks need at least three levels")

    def streamed(self) -> None:
        """Checks streaming training and fairness mitigation settings.

        Raises:
            ValueError: If streaming is combined with an unsupported option,
                or the training mode lacks its memory budget, or fairness
                reweighing conflicts with a weight column, or a mitigation has
                no sensitive column to act on.
        """
        data = self.data
        if data.memory is not None and (
            data.time
            or data.group
            or data.query
            or data.horizon
            or data.delays
            or self.derivation.nodes
            or data.unlabeled != "block"
        ):
            raise errors.InputError(
                "streaming a file larger than memory supports random or "
                "stratified validation only (no time, group, query, "
                "feature graph, forecast or unlabeled-row options)"
            )
        if data.training == "stream" and data.memory is None:
            raise errors.InputError("training='stream' needs data.memory")
        if self.fairness.mitigation == "reweighing" and data.weight not in (
            None,
            FAIRNESS_WEIGHT,
        ):
            raise errors.InputError(
                "fairness reweighing cannot be combined with data.weight"
            )
        if self.fairness.mitigation != "none":
            chosen = self.fairness.column or next(iter(data.sensitive), None)
            if chosen is None or chosen not in data.sensitive:
                raise errors.InputError(
                    "fairness mitigation needs a column listed in "
                    "data.sensitive"
                )

    def targeted(self) -> None:
        """Checks that forecast and multi-target tasks have their columns.

        Raises:
            ValueError: If a forecast lacks its horizon or time column,
                another task sets a horizon, or the targets do not match the
                task, repeat, number fewer than two, or do not start with the
                target.
        """
        data = self.data
        if self.task == "forecast":
            if not (data.horizon and data.time):
                raise errors.InputError(
                    "forecast tasks need data.horizon and data.time"
                )
        elif data.horizon is not None:
            raise errors.InputError(
                "data.horizon applies to forecast tasks only"
            )
        multi = self.task in ("multilabel", "multioutput", "forecast")
        if multi != bool(data.targets):
            raise errors.InputError(
                "multilabel and multioutput tasks need data.targets, and "
                "only they may set it"
            )
        if multi:
            if len(set(data.targets)) != len(data.targets) or (
                len(data.targets) < MIN_TARGETS
            ):
                raise errors.InputError(
                    "data.targets needs at least two distinct columns"
                )
            if data.targets[0] != data.target:
                raise errors.InputError(
                    "data.targets must start with data.target"
                )

    def exclusive(self) -> None:
        """Checks that the target column is not reused for another role.

        Raises:
            ValueError: If the event, group or time column equals the target,
                the target is an id, excluded, constrained, sensitive or
                unavailable column, or a monotonic constraint is not +1 or -1.
        """
        data = self.data
        if data.event == data.target:
            raise errors.InputError("data.event must differ from the target")
        for name in ("group", "time"):
            if getattr(data, name) == data.target:
                raise errors.InputError(
                    f"data.{name} must differ from the target"
                )
        if data.target in data.identifiers:
            raise errors.InputError("the target cannot be an id column")
        if data.target in data.excluded:
            raise errors.InputError("the target cannot be excluded")
        if any(sign not in (-1, 1) for sign in data.monotonic.values()):
            raise errors.InputError("monotonic constraints must be +1 or -1")
        if data.target in data.monotonic:
            raise errors.InputError(
                "the target cannot have a monotonic constraint"
            )
        if data.target in data.sensitive:
            raise errors.InputError("the target cannot be a sensitive column")
        if data.target in data.unavailable:
            raise errors.InputError(
                "the target cannot be unavailable at prediction"
            )
