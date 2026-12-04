"""The old `Project` keywords, kept for one release (phase 6).

Lane `rest` and lane 3.5 gave the `Project` keywords single words; an old
keyword or attribute still works until the next release, with a
DeprecationWarning.
"""

from collections.abc import Mapping
import dataclasses
import inspect
from typing import Any
from typing import ClassVar
from typing import TYPE_CHECKING
import warnings

from scmle.contracts import errors

FORMER = {
    "time_budget": "budget",
    "cluster_address": "address",
    "memory_limit_gb": "limit",
    "id_columns": "identifiers",
    "group_column": "group",
    "time_column": "timestamp",
    "time_as_feature": "temporal",
    "excluded_columns": "excluded",
    "unavailable_at_prediction": "unavailable",
    "feature_delays": "delays",
    "sensitive_columns": "sensitive",
    "weight_column": "weight",
    "event_column": "event",
    "query_column": "query",
    "memory_budget_gb": "memory",
    "treatment_column": "treatment",
    "seasonal_period": "period",
    "forecast_lags": "lags",
    "forecast_windows": "windows",
    "forecast_calendar": "calendar",
    "text_encoding": "encoding",
    "embedding_model": "model",
    "ordinal_order": "order",
    "pseudo_label_confidence": "confidence",
    "monotonic_constraints": "constraints",
    "embargo_rows": "rows",
    "horizon_rows": "span",
    "window_rows": "window",
    "test_fraction": "holdout",
    "feature_graph": "graph",
    "estimation_policy": "policy",
    "leakage_policy": "leakage",
    "leakage_attestations": "attestations",
    "baseline_column": "baseline",
    "baseline_subject": "subject",
    "framing_draft": "draft",
    "propensity_column": "propensity",
    "logged_action_column": "action",
    "ingest_plan": "ingest",
    "output_dir": "directory",
}
"""Old `Project` keyword to the keyword that replaced it (one release)."""


def modernize(keywords: Mapping[str, Any]) -> Mapping[str, Any]:
    """Moves old `Project` keywords to their new names, with a warning.

    Args:
        keywords: The keyword arguments as given.

    Returns:
        The keyword arguments under the new names.

    Raises:
        ConfigError: If a setting is given under both its old and its new
            keyword.
    """
    used = {old: new for old, new in FORMER.items() if old in keywords}
    if not used:
        return keywords
    both = sorted(old for old, new in used.items() if new in keywords)
    if both:
        raise errors.ConfigError(f"Project got old and new names for {both}")
    listed = ", ".join(f"{old} -> {new}" for old, new in sorted(used.items()))
    warnings.warn(
        "Project: old keywords are deprecated and will be removed in the "
        f"next release ({listed})",
        DeprecationWarning,
        stacklevel=3,
    )
    return {FORMER.get(name, name): value for name, value in keywords.items()}


def recall(kind: type, name: str) -> str:
    """Returns the attribute that replaced an old one, with a warning.

    Args:
        kind: The class read.
        name: The attribute name.

    Returns:
        The new attribute's name.

    Raises:
        AttributeError: If no attribute had that name.
    """
    new = FORMER.get(name)
    if new is None:
        raise AttributeError(
            f"{kind.__name__!r} object has no attribute {name!r}"
        )
    warnings.warn(
        f"{kind.__name__}.{name} is deprecated and will be removed in the "
        f"next release; use {kind.__name__}.{new}",
        DeprecationWarning,
        stacklevel=3,
    )
    return new


class Compatibility:
    """Takes old keywords and reads old attributes, with a warning.

    A dataclass that lists it first among its bases, with `init=False`,
    is built by the next base's `__init__` from the keywords under their
    new names, then runs its `__post_init__`.
    """

    __signature__: ClassVar[inspect.Signature]

    def __init_subclass__(cls, **options: Any) -> None:
        """Shows the next base's parameters as the subclass's signature.

        `__init__` takes `*args, **options`, which would hide every
        parameter from `help()`, `inspect.signature` and editors; the
        dataclass after this one in the bases builds the instance, so its
        signature is the one callers use.

        Args:
            **options: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**options)
        built = cls.__mro__[cls.__mro__.index(Compatibility) + 1]
        if dataclasses.is_dataclass(built):
            cls.__signature__ = inspect.signature(built)

    if not TYPE_CHECKING:

        def __init__(self, *args: Any, **options: Any) -> None:
            """Builds the dataclass from new or old keywords.

            Args:
                *args: The dataclass's positional arguments.
                **options: Its keyword arguments; an old name (`FORMER`)
                    still works for one release, with a DeprecationWarning.
            """
            super().__init__(*args, **modernize(options))
            self.__post_init__()

        def __getattr__(self, name: str) -> Any:
            """Reads an old attribute name, with a warning (`recall`).

            Args:
                name: The attribute name.

            Returns:
                The attribute that replaced it.
            """
            return getattr(self, recall(type(self), name))
