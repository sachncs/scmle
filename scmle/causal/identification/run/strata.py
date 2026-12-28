"""Replication across strata and the Holm family of declared subgroups."""

import dataclasses
from fractions import Fraction
import logging
from typing import Any

import numpy
import pandas

from scmle.assurance.charter import causal
from scmle.assurance.ledger import multiplicity
import scmle.assurance.ledger.budget
from scmle.causal.identification import battery
import scmle.causal.identification.certified
from scmle.causal.identification.run.estimator import Estimator

logger = logging.getLogger(__name__)

MIN_STRATUM_ROWS = 50


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Strata:
    """One strategy's estimator re-run on parts of the confirmation rows.

    Attributes:
        adapter: The strategy's adapter.
        rows: The confirmation rows.
        level: Confidence level.
    """

    adapter: Estimator
    rows: pandas.DataFrame
    level: float

    def replicate(self, pooled: float, alpha: float) -> dict[str, Any]:
        """Re-estimates inside each declared stratum and tests agreement.

        Args:
            pooled: The pooled estimate whose sign the strata must share.
            alpha: Level of the heterogeneity test.

        Returns:
            The replication result per stratifying column under
            ``by_column`` (a skip reason when the column is absent from
            `rows` or has fewer than two usable strata), and ``passed``: None
            when no column had two usable strata, otherwise whether every
            column that did replicated. A stratum is usable when it has
            `MIN_STRATUM_ROWS` rows and `adapter.estimate` gives a finite
            positive standard error without a `ValueError`. The adapter's
            `design` and `weak` are restored afterwards, so the report keeps
            the values from the pooled estimate on `C`.
        """
        adapter, c, level = self.adapter, self.rows, self.level
        results: dict[str, Any] = {}
        passed: bool | None = None
        design = dict(adapter.design)
        weak = adapter.weak
        for column in adapter.spec.strata:
            if column not in c.columns:
                results[column] = {"skipped": "column not in C"}
                continue
            values: dict[str, tuple[float, float]] = {}
            for stratum, part in c.groupby(column):
                if len(part) < MIN_STRATUM_ROWS:
                    continue
                try:
                    est = adapter.estimate(part, level)
                except ValueError:
                    # handled: documented unusable stratum; may be skipped
                    continue
                if numpy.isfinite(est.se) and est.se > 0:
                    values[f"{column}={stratum}"] = (est.estimate, est.se)
            if len(values) < battery.MIN_STRATA:
                results[column] = {"skipped": "fewer than two usable strata"}
                continue
            rep = battery.Replication.replicate(values, pooled, alpha)
            results[column] = rep.encode()
            passed = rep.passed if passed is None else (passed and rep.passed)
        adapter.design = design
        adapter.weak = weak
        logger.info("replication across strata: passed=%s", passed)
        return {"by_column": results, "passed": passed}

    def examine(self, column: str, value: str) -> dict[str, Any]:
        """Tests one declared subgroup's effect against zero.

        Args:
            column: The subgroup's column.
            value: The subgroup's value of `column`, as text.

        Returns:
            The hypothesis row: the column, value and Wald p-value, with the
            estimate, interval and rows when the subgroup was estimated, or the
            reason it was skipped (its p-value is then 1).
        """
        adapter, c, level = self.adapter, self.rows, self.level
        row: dict[str, Any] = {
            "column": column,
            "value": value,
            "skipped": None,
        }
        part = None
        if column not in c.columns:
            row["skipped"] = "column not in C"
        else:
            part = c[c[column].astype(str) == value]
            if len(part) < MIN_STRATUM_ROWS:
                row["skipped"] = f"fewer than {MIN_STRATUM_ROWS} rows"
        p_value = 1.0
        if part is not None and row["skipped"] is None:
            try:
                est = adapter.estimate(part, level)
            except ValueError as error:
                # handled: returned as failed finding/problem/refusal with
                # error text
                row["skipped"] = str(error)
            else:
                if numpy.isfinite(est.se) and est.se > 0:
                    test = battery.Test.wald(
                        f"{column}={value}",
                        "subgroup",
                        est.estimate,
                        est.se,
                        est.df,
                    )
                    p_value = test.p_value
                    row.update(
                        estimate=est.estimate,
                        se=est.se,
                        low=est.low,
                        high=est.high,
                        n=est.n,
                    )
                else:
                    row["skipped"] = "no usable standard error"
        row["p_value"] = p_value
        return row

    def stratify(
        self, subgroups: tuple[causal.Subgroup, ...]
    ) -> dict[str, Any]:
        """Estimates the effect in each declared subgroup as one Holm family.

        The family is every declared (column, value) pair, fixed by the
        charter and registered with the primary claim before `C` is opened.
        Each hypothesis `theta_g = 0` is tested by a Wald statistic of the
        strategy's own estimator on the rows of `C` in the subgroup, referred
        to the same distribution as that estimator's interval (Welch's t for
        a difference in means, normal otherwise), and the p-values are
        adjusted by Holm's step-down at the primary level `1 - level`, which
        controls the familywise error rate under any dependence. A subgroup
        that cannot be estimated (column absent, fewer than
        `MIN_STRATUM_ROWS` rows, no usable standard error) stays in the
        family with p = 1, so a missing subgroup never shrinks the
        correction. The result describes heterogeneity; it does not enter the
        tier.

        Args:
            subgroups: The declared subgroups.

        Returns:
            A mapping with the rule, the family level `alpha` (`1 - level`), the
            family size, the guarantee `statement`, one row per hypothesis under
            `hypotheses` (estimate, p-value, adjusted p-value, decision, or why
            it was skipped) and the names of the `rejected` subgroups. The
            adapter's `design` is restored afterwards; its `weak` flag is not
            (`report` restores it).
        """
        saved = dict(self.adapter.design)
        rows = [
            self.examine(group.column, value)
            for group in subgroups
            for value in group.values  # noqa: PD011 -- `Subgroup.values` is a dataclass field, not a pandas attribute
        ]
        self.adapter.design = saved
        alpha = Fraction(1.0 - self.level).limit_denominator(10**9)
        adjusted = multiplicity.Adjustment.compute(
            [r["p_value"] for r in rows],
            scmle.assurance.ledger.budget.Correction.HOLM,
            alpha,
        )
        for row, value, flag in zip(
            rows, adjusted.adjusted, adjusted.rejected, strict=True
        ):
            row["adjusted_p"] = value
            row["rejected"] = bool(flag)
        logger.info("subgroups: %d hypotheses in the Holm family", len(rows))
        return {
            "rule": scmle.assurance.ledger.budget.Correction.HOLM.value,
            "alpha": float(alpha),
            "family_size": len(rows),
            "statement": multiplicity.STATEMENTS[
                scmle.assurance.ledger.budget.Correction.HOLM
            ],
            "hypotheses": rows,
            "rejected": [
                f"{r['column']}={r['value']}" for r in rows if r["rejected"]
            ],
        }

    @classmethod
    def certify(
        cls, found: dict[str, Any], named: tuple[str, ...] | None
    ) -> None:
        """Labels the subgroup report as gating or only descriptive, in place.

        The Holm family is certified by `subgroup_certificates.json` (gate
        `subgroup_holm`): both its error rates and its power met their
        pre-registered floors on this code. With the certificate the word is
        `gating`, and a subgroup with at least the certified number of rows is
        marked `certified_size`; without it the family is `descriptive`. The
        tier is not read from this: the tier rule has no subgroup input.

        Args:
            found: The `stratify` result; gets `gate`, `statement_gate`
                and a `certified_size` flag on each hypothesis row.
            named: The certified gates the caller names (as `identify`'s
                `certified`), or None to read the shipped certificate. When
                given, it alone decides the status, but `min_rows` still comes
                from the shipped certificate (None when it is absent, so every
                estimated subgroup then counts as certified size).
        """
        gate = scmle.causal.identification.certified.Gate.decide(cls.stratify)
        if named is not None:
            listed = (
                scmle.causal.identification.certified.SUBGROUP_GATE in named
            )
            gate = scmle.causal.identification.certified.Gate(
                status=scmle.causal.identification.certified.GATING
                if listed
                else scmle.causal.identification.certified.DESCRIPTIVE,
                reason="named among the certified gates"
                if listed
                else "the caller named the certified gates and this is not one",
                rows=gate.rows,
            )
        found["gate"] = gate.encode()
        gating = gate.status == scmle.causal.identification.certified.GATING
        for row in found["hypotheses"]:
            size = row.get("n")
            row["certified_size"] = bool(
                gating
                and size is not None
                and (gate.rows is None or size >= gate.rows)
            )
        found["statement_gate"] = (
            "gating: the family-wise error and the power at the certified size "
            "met their pre-registered floors (a result for a subgroup under "
            "`rows` is still descriptive)"
            if gating
            else "descriptive: the family-wise error and power of the subgroup "
            "tests are not certified, so read a rejected level as exploratory; "
            f"{gate.reason}"
        )

    def report(
        self, spec: causal.Question, named: tuple[str, ...] | None
    ) -> dict[str, Any] | None:
        """Estimates and labels the declared subgroups.

        The adapter's `weak` flag is restored afterwards.

        Args:
            spec: The charter's causal block.
            named: The certified gates the caller names, or None to read the
                shipped certificate (see `certify`).

        Returns:
            The labelled subgroup report, or None when no subgroups are
            declared or there is a single treated unit.
        """
        weak = self.adapter.weak
        found = (
            self.stratify(spec.subgroups)
            if spec.subgroups and not self.adapter.unit
            else None
        )
        self.adapter.weak = weak
        if found is not None:
            self.certify(found, named)
        return found
