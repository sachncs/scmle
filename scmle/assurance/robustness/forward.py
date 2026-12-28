"""The forward-in-time check on the holdout `F`.

It runs after the survivors are fixed and only for temporal data. Nothing is
fitted on `F`: each surviving finding's rank correlation is re-estimated on
the forward rows and compared with its sign on `X`. `F` is a sealed set that
opens once; this module asks for the release token once, opens once, and
the custody log records the open under the actor `f6-forward`.

`C` tests replication; `F` tests stability over time. The two are never
merged, and a forward result never changes a `confirmed` tier.

Labels, per finding, by the bootstrap interval of the effect on `F`:

* `holds`: the interval excludes zero on the same side as the effect on `X`;
* `unstable_over_time`: it excludes zero on the opposite side;
* `inconclusive`: it contains zero (the forward set may simply be small).

With non-temporal data, no `F`, or no surviving finding, the check is
skipped with a reason and, in the last case, `F` is not opened.
"""

from collections.abc import Callable
from collections.abc import Mapping
import dataclasses
import hashlib
import itertools
import json
import logging
import math
import operator
from typing import Any
from typing import ClassVar

import numpy
import pandas

from scmle.assurance.ledger import confirm
from scmle.assurance.robustness import stability
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)

ACTOR = "f6-forward"
# What the forward release is committed to besides the findings: no ledger
# is involved, so the check names itself.
LEDGER = "f6-forward-check"
CHECK_ID = "f6-forward"
HOLDS = "holds"
UNSTABLE = "unstable_over_time"
INCONCLUSIVE = "inconclusive"
BOOTSTRAP = 1000
CONFIDENCE = 0.95


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Finding:
    """One finding evaluated on the forward set.

    Attributes:
        name: The finding (feature name).
        observed: Its effect on the exploration set.
        forward: Its effect on `F`, or None when not defined.
        label: `holds`, `unstable_over_time` or `inconclusive`.
        check: The `Check` record on `F`, or None when not defined.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    name: str
    observed: float
    forward: float | None
    label: str
    check: qualification.Check | None

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name, with `check` as its own dictionary or None.
        """
        return {
            "name": self.name,
            "effects": {"observed": self.observed, "forward": self.forward},
            "label": self.label,
            "check": None if self.check is None else self.check.encode(),
        }

    @classmethod
    def undefined(cls, name: str, observed: float) -> "Finding":
        """Builds a finding whose effect on `F` is not defined.

        Args:
            name: The finding (feature name).
            observed: Its effect on the exploration set.

        Returns:
            An `inconclusive` finding with no forward effect and no `Check`.
        """
        return cls(
            name=name,
            observed=observed,
            forward=None,
            label=INCONCLUSIVE,
            check=None,
        )

    @staticmethod
    def verdict(observed: float, low: float, high: float) -> str:
        """Labels a finding from its forward interval and its sign on `X`.

        Args:
            observed: The finding's effect on the exploration set; only its
                sign is used (zero counts as positive).
            low: Lower end of the interval of the effect on `F`.
            high: Upper end of the interval of the effect on `F`.

        Returns:
            `holds` when the interval excludes zero on the same side as
            `observed`, `unstable_over_time` when it excludes zero on the
            opposite side, and `inconclusive` when it contains zero.
        """
        sign = math.copysign(1.0, observed)
        if low > 0.0 or high < 0.0:
            return HOLDS if (low > 0.0) == (sign > 0.0) else UNSTABLE
        return INCONCLUSIVE

    @staticmethod
    def interval(
        values: numpy.ndarray,
        target: numpy.ndarray,
        effect: float,
        rng: numpy.random.Generator,
        bootstrap: int,
    ) -> tuple[float, float]:
        """Bootstraps the interval of the rank correlation on the rows.

        Args:
            values: The feature values on the forward rows.
            target: The encoded target, aligned with `values`.
            effect: The rank correlation on all the rows.
            rng: Generator of the finding's bootstrap stream.
            bootstrap: Number of resamples.

        Returns:
            The percentile interval at `CONFIDENCE`, widened if needed so
            that it contains `effect`; `(effect, effect)` when no resample
            gives a defined correlation.
        """
        rows = len(values)
        picks = list(
            map(
                operator.call,
                itertools.repeat(
                    lambda: rng.integers(0, rows, size=rows), bootstrap
                ),
            )
        )
        draws = numpy.array(
            [
                stability.Pair.whole(values[p], target[p]).rankcorr()
                for p in picks
            ]
        )
        draws = draws[numpy.isfinite(draws)]
        tail = (1.0 - CONFIDENCE) / 2.0 * 100.0
        low, high = (
            (float(v) for v in numpy.percentile(draws, (tail, 100.0 - tail)))
            if draws.size
            else (effect, effect)
        )
        return min(low, effect), max(high, effect)

    @classmethod
    def evaluate(
        cls,
        name: str,
        observed: float,
        values: numpy.ndarray,
        target: numpy.ndarray,
        seed: int,
        bootstrap: int,
    ) -> "Finding":
        """Re-estimates one finding on the forward rows and labels it.

        The interval is a percentile bootstrap of the rank correlation,
        widened if needed so that it contains the point estimate.

        Args:
            name: The finding (feature name).
            observed: Its effect on the exploration set.
            values: The feature values on the forward rows.
            target: The encoded target on the forward rows, aligned with
                `values`.
            seed: Run seed from which the bootstrap generator is derived.
            bootstrap: Number of resamples.

        Returns:
            The finding with its forward effect, label and `Check` record.
            When the rank correlation is not defined on the forward rows,
            the effect and the `Check` are None and the label is
            `inconclusive`.
        """
        effect = stability.Pair.whole(values, target).rankcorr()
        if not math.isfinite(effect):
            return cls.undefined(name, observed)
        stream = randomness.Stream(
            seed=seed, component=f"{CHECK_ID}.{name}", index=0
        )
        low, high = cls.interval(
            values, target, effect, stream.spawn(), bootstrap
        )
        label = cls.verdict(observed, low, high)
        check = qualification.Check(
            identifier=f"{CHECK_ID}:{name}",
            null="the finding's effect on the forward set is zero",
            statistic=effect,
            p_value=None,
            interval=(low, high),
            effect=effect,
            n=len(values),
            decision=(
                qualification.Decision.WARN
                if label == UNSTABLE
                else qualification.Decision.PASS
            ),
            subset=qualification.Subset.FORWARD,
            seeds=stream.path(),
            tier=qualification.Tier.UNVERIFIED,
        )
        return cls(
            name=name,
            observed=observed,
            forward=effect,
            label=label,
            check=check,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Forward:
    """Outcome of the forward check.

    Attributes:
        status: `checked` or `skipped`.
        reason: One sentence saying why.
        opened: Whether `F` was opened (at most once).
        findings: One record per finding when checked.
    """

    status: str
    reason: str
    opened: bool
    findings: tuple[Finding, ...]

    def encode(self) -> dict[str, Any]:
        """Converts the record to a JSON-ready dictionary.

        Returns:
            The fields by name, with `findings` as a list of dictionaries.
        """
        return {
            "status": self.status,
            "reason": self.reason,
            "opened": self.opened,
            "findings": [f.encode() for f in self.findings],
        }

    @classmethod
    def skip(cls, reason: str) -> "Forward":
        """Builds a result that says the check did not run, and why.

        Args:
            reason: One sentence saying why the check was skipped.

        Returns:
            A `skipped` result with `opened` False and no findings.
        """
        logger.info("forward check skipped: %s", reason)
        return cls(status="skipped", reason=reason, opened=False, findings=())

    @classmethod
    def check(
        cls,
        source: confirm.Source | None,
        effects: Mapping[str, float],
        encode: Callable[[pandas.Series], numpy.ndarray],
        *,
        temporal: bool,
        seed: int,
        bootstrap: int = BOOTSTRAP,
    ) -> "Forward":
        """Opens `F` once and evaluates the surviving findings on it.

        Args:
            source: The sealed forward set, or None when there is none.
            effects: Finding (feature name) to its effect on `X`. The
                findings must already be fixed; nothing is selected here.
            encode: Turns the forward target into the codes used on `X`.
            temporal: Whether the data have a time order. Non-temporal data
                skip the check.
            seed: Run seed.
            bootstrap: Resamples for the interval.

        Returns:
            The result. `F` is opened at most once and not at all when the
            check is skipped; before opening, the release is committed to
            the digest of `effects`, so `F` cannot be released for other
            findings (GATE-3). A finding whose feature is missing from `F`
            is reported as `inconclusive` with no forward effect.
        """
        if not temporal:
            return cls.skip("the data are not temporal: no forward check")
        if source is None:
            return cls.skip("no forward set was sealed")
        if not effects:
            return cls.skip("no surviving finding to check; F was not opened")
        claims = hashlib.sha256(
            json.dumps(sorted(effects.items())).encode("utf-8")
        ).hexdigest()
        if not source.committed:
            source.commit(claims, LEDGER)
        token = source.mint()
        features, target = source.open(
            token, ACTOR, claims=claims, ledger=LEDGER
        )
        logger.info("forward set opened for %d findings", len(effects))
        codes = numpy.asarray(encode(target), dtype=float)
        findings = tuple(
            Finding.evaluate(
                name,
                observed,
                features[name].to_numpy(dtype=float),
                codes,
                seed,
                bootstrap,
            )
            if name in features.columns
            else Finding.undefined(name, observed)
            for name, observed in effects.items()
        )
        return cls(
            status="checked",
            reason="F was opened once and nothing was fitted on it",
            opened=True,
            findings=findings,
        )
