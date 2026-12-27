"""The current business process as the baseline, and the claim against it.

The baseline is the decision the business takes today, a column of past
decisions `b_i` joined to outcomes `y_i`. For a model rule `a_i` frozen on
`X` and a threshold `t` with weight `w = t / (1 - t)`,

    d_i(t)   = (a_i - b_i) * (y_i - (1 - y_i) w),
    Delta(t) = mean_i d_i(t) = NB_model(t) - NB_base(t).

`Delta(t)` is linear in `w`, so "Delta(t) > 0 on all of `[t_lo, t_hi]`" holds
if and only if it holds at both endpoints. The claim is the intersection of
the two endpoint nulls, each tested at `alpha_confirm` with a one-sided
cluster-robust t test (Berger, 1982, intersection-union: the size is at most
`alpha_confirm` with no multiplicity correction, at the cost of power; cited
from memory). Rows of one entity are not independent, so the standard error
is the cluster-robust sandwich over the grouping unit, with `G - 1` degrees
of freedom. It is asymptotic in the number of clusters; `MIN_CLUSTERS` is the
smallest count at which the measured size met its bound
(`benchmarks/qualification/framing_certify.py`), and a claim below it is not
issued.

The comparison is valid only if outcomes are observed independently of the
baseline's decision. `Selectivity.screen` tests that, and a screen that
finds nothing is relied on only while its certificate
(`framing_certificates.json`) is current and passed
(`Selectivity.authority`); otherwise the claim is not issued. The
hypothesis ledger is not
used here: its hypotheses are single-feature bivariate statistics. Instead a
`Evaluator` registers the cost model and the frozen rule by hash before
`C` is read and refuses a second evaluation.
"""

from collections.abc import Mapping
import dataclasses
import hashlib
import logging
from pathlib import Path
from typing import Any
from typing import ClassVar
from typing import Self

import numpy
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy import stats

from scmle.assurance.detectors import hashing
from scmle.assurance.framing import costs
import scmle.certificates
from scmle.contracts import errors
from scmle.contracts import qualification
from scmle.contracts import records
from scmle.contracts import signing

logger = logging.getLogger(__name__)

DETECTOR_ID = "framing-selective-labels"
DEFECT_TYPE = "selective_labels"
STORE = "framing_certificates.json"
LABEL_TOLERANCE = 0.2
LABEL_ALPHA = 0.01
MIN_ARM_ROWS = 5
MIN_CLUSTERS = 20
CHECK_PREFIX = "baseline"
CLAIM_ID = "baseline_vs_current_process"
NOT_COMPUTED = "not_computed"
MIN_VARIANCE_CLUSTERS = 2


class BaselineError(errors.ArtifactError):
    """The baseline claim was misused or cannot be made."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Clustered:
    """One-sided cluster-robust test of `mean(d) <= 0`.

    Attributes:
        mean: Mean of the per-row differences.
        se: Cluster-robust standard error of the mean.
        df: Degrees of freedom, the number of clusters minus one.
        statistic: The t statistic.
        p_value: One-sided p-value of `mean > 0`.
        n: Rows used.
        clusters: Clusters used.
    """

    mean: float
    se: float
    df: int
    statistic: float
    p_value: float
    n: int
    clusters: int

    @staticmethod
    def vector(values: ArrayLike, name: str) -> NDArray[numpy.float64]:
        """Converts `values` to a non-empty 1-d float array.

        Args:
            values: The values to convert.
            name: Name of the argument, used in the error message.

        Returns:
            The values as a float array.

        Raises:
            ValueError: If the array is not 1-d or is empty.
        """
        array = numpy.asarray(values, dtype=float)
        if array.ndim != 1 or array.size == 0:
            logger.debug("refused %s: not a non-empty 1-d array", name)
            raise errors.InputError(f"{name} must be a non-empty 1-d array")
        return array

    @staticmethod
    def factorize(clusters: ArrayLike) -> tuple[NDArray[numpy.intp], int]:
        """Codes the cluster labels as consecutive integers.

        Args:
            clusters: Cluster label of each row.

        Returns:
            The integer code of each row, in the sorted order of the labels,
            and the number of distinct clusters (0 when there are no rows).

        Raises:
            ValueError: If `clusters` is not 1-d.
        """
        labels = numpy.asarray(clusters)
        if labels.ndim != 1:
            logger.debug("refused cluster labels that are not 1-d")
            raise errors.InputError("clusters must be 1-d")
        codes = numpy.unique(labels, return_inverse=True)[1]
        return codes.astype(numpy.intp), int(
            numpy.max(codes)
        ) + 1 if codes.size else 0

    @classmethod
    def ttest(cls, d: ArrayLike, clusters: ArrayLike) -> Self:
        """One-sided cluster-robust t test that the mean of `d` exceeds zero.

        The size is not exactly the nominal level when clusters are few and
        of uneven size: with a random effect shared inside each cluster,
        simulated rejection rates at 0.05 were 0.056 for 20 clusters of 5 to
        15 rows and 0.057 for 30 clusters of 1 to 30 rows (20,000 datasets
        each). It is slightly liberal there, by about 0.006.

        Args:
            d: Per-row differences.
            clusters: Cluster label of each row.

        Returns:
            The test, with `G - 1` degrees of freedom.

        Raises:
            ValueError: With fewer than two clusters or mismatched lengths.
        """
        values = cls.vector(d, "d")
        codes = cls.factorize(clusters)[0]
        if codes.shape != values.shape:
            logger.debug("refused d and clusters of different lengths")
            raise errors.InputError("d and clusters must have the same length")
        g = int(numpy.max(codes)) + 1
        if g < MIN_VARIANCE_CLUSTERS:
            logger.debug("refused a test on fewer than two clusters")
            raise errors.InputError("at least two clusters are needed")
        n = values.size
        mean = float(values.mean())
        sums = numpy.bincount(codes, weights=values - mean, minlength=g)
        variance = g / (g - 1) * float(numpy.sum(sums**2)) / n**2
        se = float(numpy.sqrt(variance))
        if se == 0.0:
            statistic = (
                0.0 if mean == 0.0 else float(numpy.copysign(numpy.inf, mean))
            )
            p_value = 0.5 if mean == 0.0 else float(mean < 0)
        else:
            statistic = mean / se
            p_value = float(stats.t.sf(statistic, g - 1))
        return cls(
            mean=mean,
            se=se,
            df=g - 1,
            statistic=statistic,
            p_value=p_value,
            n=n,
            clusters=g,
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Selectivity:
    """Whether outcome observation depends on the baseline decision.

    Attributes:
        flagged: Missingness differs by more than the tolerance, with
            one-sided Fisher p-value below the level, in either direction.
        control: Share of rows with `b = 0` whose outcome is missing.
        treated: The same for `b = 1`.
        difference: `control - treated`.
        p_value: Fisher exact p-value for the direction observed.
        tolerance: Smallest absolute difference that counts.
        alpha: Level of the Fisher test.
        current: The one schema version the kind reads and writes.
        spelling: Field names to the stored keys.
    """

    current: ClassVar[int] = 2

    spelling: ClassVar[records.Spelling] = records.Spelling(
        groups={
            "missing": {
                "control": "control",
                "treated": "treated",
            }
        }
    )

    flagged: bool
    control: float
    treated: float
    difference: float
    p_value: float
    tolerance: float
    alpha: float

    def encode(self) -> dict[str, Any]:
        """Returns the finding as a JSON-ready record.

        Returns:
            A mapping of every field of the finding to its value.
        """
        return self.spelling.write(dataclasses.asdict(self))

    @classmethod
    def screen(cls, observed: ArrayLike, b: ArrayLike) -> Self:
        """Flags an outcome that is observed depending on the baseline action.

        Args:
            observed: Whether each row's outcome is observed (True or 1).
            b: The baseline decision, 0 or 1.

        Returns:
            The finding. With fewer than `MIN_ARM_ROWS` rows in an arm it is
            not flagged and the p-value is 1, because nothing can be said.

        Raises:
            ValueError: If `observed` and `b` differ in length. A `b` that
                is not a non-empty 1-d array of zeros and ones also raises
                it.
        """
        seen = numpy.asarray(observed).astype(bool)
        base = costs.Outcomes.dichotomous(b, "b").astype(bool)
        if seen.shape != base.shape:
            logger.debug("refused observed and b of different lengths")
            raise errors.InputError("observed and b must have the same length")
        n1, n0 = int(base.sum()), int((~base).sum())
        if min(n1, n0) < MIN_ARM_ROWS:
            return cls(
                flagged=False,
                control=numpy.nan,
                treated=numpy.nan,
                difference=0.0,
                p_value=1.0,
                tolerance=LABEL_TOLERANCE,
                alpha=LABEL_ALPHA,
            )
        miss0 = int((~seen[~base]).sum())
        miss1 = int((~seen[base]).sum())
        rate0, rate1 = miss0 / n0, miss1 / n1
        difference = rate0 - rate1
        table = [[miss0, n0 - miss0], [miss1, n1 - miss1]]
        alternative = "greater" if difference >= 0 else "less"
        p_value = float(stats.fisher_exact(table, alternative=alternative)[1])  # pyright: ignore[reportArgumentType]  # scipy.stats result types are untyped tuples
        flagged = abs(difference) >= LABEL_TOLERANCE and p_value <= LABEL_ALPHA
        return cls(
            flagged=flagged,
            control=rate0,
            treated=rate1,
            difference=difference,
            p_value=p_value,
            tolerance=LABEL_TOLERANCE,
            alpha=LABEL_ALPHA,
        )

    @classmethod
    def authority(
        cls, directory: Path | None = None
    ) -> scmle.certificates.Warrant:
        """Whether `screen` finding nothing may be relied on.

        Args:
            directory: Folder of the certificate stores; the shipped stores
                when None.

        Returns:
            `gating` when the selective-labels certificate is current for
            the code of `screen` and passed; otherwise `descriptive`, and
            the claim is not issued.
        """
        code = hashing.Code(objects=(cls.screen,)).digest()
        return scmle.certificates.Shelf(name=STORE, directory=directory).review(
            {DETECTOR_ID: (code, (DEFECT_TYPE,))}
        )

    @classmethod
    def gauge(
        cls,
        y: ArrayLike,
        b: ArrayLike,
        model: costs.Tariff,
        observed: ArrayLike | None = None,
    ) -> dict[str, Any]:
        """Measures the baseline on `X`: its net benefit against the defaults.

        A `b` that is not a non-empty 1-d array of zeros and ones, or that
        differs in length from the observation mask, raises `ValueError`.

        Args:
            y: Outcomes (NaN where unobserved).
            b: The baseline decision.
            model: The cost model.
            observed: Observation mask; defaults to `y` not NaN.

        Returns:
            A JSON-ready profile with the selective-label finding, five
            thresholds spread evenly over the cost range, and the net
            benefit of acting on no row. The net benefit of acting on every
            observed row is added only when some outcome is observed. The
            baseline's own net benefit is the string `not_computed` (with a
            `note`) when labels are selective or no outcome is observed,
            because the observed rows are then a biased sample of the ones
            it acted on.
        """
        outcomes = numpy.asarray(y, dtype=float)
        mask = (
            ~numpy.isnan(outcomes)
            if observed is None
            else numpy.asarray(observed)
        )
        selectivity = cls.screen(mask, b)
        grid = numpy.linspace(model.low, model.high, 5)
        profile: dict[str, Any] = {
            "selective_labels": selectivity.encode(),
            "thresholds": [float(t) for t in grid],
            "net_benefit_none": [costs.Outcomes.nobody()] * len(grid),
        }
        base = numpy.asarray(b, dtype=float)[mask.astype(bool)]
        seen = outcomes[mask.astype(bool)]
        if seen.size:
            rows = costs.Outcomes(seen)
            profile["net_benefit_all"] = [rows.everyone(t) for t in grid]
        if selectivity.flagged or not seen.size:
            profile["net_benefit_baseline"] = NOT_COMPUTED
            profile["note"] = (
                "outcome observation depends on the baseline decision: its "
                "net benefit is biased and not reported"
                if selectivity.flagged
                else "no outcome is observed"
            )
        else:
            profile["net_benefit_baseline"] = [
                costs.Outcomes(seen).benefit(base, t) for t in grid
            ]
        return profile


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Registration:
    """What is fixed before the confirmation set is read.

    Attributes:
        cost_model_hash: Hash of the cost model.
        rule_hash: Hash of the frozen action rule, as the caller computed it.
        alpha: Level of each endpoint test.
        t_lo: Lower endpoint of the range.
        t_hi: Upper endpoint of the range.
    """

    cost_model_hash: str
    rule_hash: str
    alpha: float
    t_lo: float
    t_hi: float

    @property
    def digest(self) -> str:
        """The SHA-256 hex digest of the registration."""
        return hashlib.sha256(
            signing.Signer.canonicalise(dataclasses.asdict(self))
        ).hexdigest()

    @staticmethod
    def fingerprint(rule: Mapping[str, Any]) -> str:
        """Hashes a rule description, for registering and re-checking it.

        `freeze` stores this digest and the evaluation recomputes it, so
        both sides hash the rule one way.

        Args:
            rule: A JSON-ready description of the action rule.

        Returns:
            The SHA-256 hex digest of the canonical payload of `rule`.
        """
        return hashlib.sha256(signing.Signer.canonicalise(rule)).hexdigest()

    @classmethod
    def freeze(
        cls,
        model: costs.Tariff,
        rule: Mapping[str, Any],
        alpha: float,
    ) -> Self:
        """Freezes the claim: the cost model, the rule and the level.

        Args:
            model: The cost model, fixed in the charter.
            rule: A JSON-ready description of the action rule chosen on `X`.
            alpha: The confirmation level, in (0, 1).

        Returns:
            The registration, to be built before `C` is opened.

        Raises:
            ValueError: If `alpha` is not a finite number strictly between 0
                and 1.
        """
        level = qualification.Field(name="alpha").probability(alpha)
        if not 0.0 < level < 1.0:
            logger.debug("refused a confirmation level outside (0, 1)")
            raise errors.InputError("alpha must be strictly between 0 and 1")
        return cls(
            cost_model_hash=model.digest,
            rule_hash=cls.fingerprint(rule),
            alpha=level,
            t_lo=model.low,
            t_hi=model.high,
        )

    def refused(self, selection: Mapping[str, Any]) -> dict[str, Any]:
        """Builds the report for a claim stopped by selective labels on `X`.

        Args:
            selection: The selective-label finding on `X` and the unlabeled
                rows.

        Returns:
            A report document with status `not_issued`, the reason, no
            endpoints or checks, and a claim at tier `unverified`.
        """
        reason = (
            "outcomes are observed depending on the baseline decision on the "
            "exploration and unlabeled rows (selective labels); the naive "
            "comparison is biased and was not run"
        )
        logger.info("baseline claim not issued: selective labels on X")
        return {
            records.KEY: Outcome.current,
            "status": "not_issued",
            "issued": False,
            "reasons": [reason],
            "p_value_intersection_union": None,
            "endpoints": [],
            "selective_labels": dict(selection),
            "digests": {"registration": self.digest},
            "checks": [],
            "claim": {
                "claim_id": CLAIM_ID,
                "tier": qualification.Tier.UNVERIFIED.value,
                "statement": "not evaluated: " + reason,
            },
        }


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Outcome of the one evaluation on `C`.

    Attributes:
        issued: Whether the claim is made (both endpoint nulls rejected).
        status: `issued`, `not_shown` or `not_issued`.
        reasons: Why the claim is not issued, if it is not.
        endpoints: One test per range endpoint (empty when not computed).
        p_value: Intersection-union p-value, the larger endpoint p-value.
        selectivity: The selective-label finding.
        registration: Hash of the registration the run used.
        checks: One check per endpoint, on `C`.
        claim: The claim, tier `confirmed` only if issued and every input
            may support that tier.
        current: The one schema version the kind reads and writes.
    """

    current: ClassVar[int] = 2

    issued: bool
    status: str
    reasons: tuple[str, ...]
    endpoints: tuple[Clustered, ...]
    p_value: float | None
    selectivity: Selectivity
    registration: str
    checks: tuple[qualification.Check, ...]
    claim: qualification.Claim

    def encode(self) -> dict[str, Any]:
        """Returns the `baseline_report.json` document.

        Returns:
            A JSON-ready mapping of the status, the reasons, the endpoint
            tests, the selective-label finding, the checks, the claim and the
            statement of the guarantee.
        """
        return {
            records.KEY: self.current,
            "status": self.status,
            "issued": self.issued,
            "reasons": list(self.reasons),
            "p_value_intersection_union": self.p_value,
            "endpoints": [dataclasses.asdict(e) for e in self.endpoints],
            "selective_labels": self.selectivity.encode(),
            "digests": {"registration": self.registration},
            "checks": [c.encode() for c in self.checks],
            "claim": self.claim.encode(),
            "guarantee": (
                "Pr(claim | no true gain at some t in the range) <= alpha "
                "under independent C, read once, a rule frozen on X and "
                "outcomes observed independently of the baseline; the "
                "cluster-robust error is asymptotic in the clusters"
            ),
        }


class Evaluator:
    """Evaluates the registered claim on `C` exactly once.

    Attributes:
        registration: The registration the evaluation must match.
        used: Whether the claim has already been evaluated.
    """

    def __init__(self, registration: Registration) -> None:
        """Binds the guard to a registration.

        Args:
            registration: What was fixed before the confirmation set was
                read.
        """
        self.registration = registration
        self.used = False

    def evaluate(
        self,
        y: ArrayLike,
        a: ArrayLike,
        b: ArrayLike,
        clusters: ArrayLike,
        *,
        rule: Mapping[str, Any],
        model: costs.Tariff,
        observed: ArrayLike | None = None,
        input_tier: qualification.Tier = qualification.Tier.CONFIRMED,
        seed: int = 0,
    ) -> Outcome:
        """Tests `Delta(t) > 0` at both endpoints on the confirmation rows.

        Args:
            y: Outcomes on `C` (NaN where unobserved).
            a: The frozen rule's actions on `C`.
            b: The baseline decisions on `C`.
            clusters: Grouping unit of each row.
            rule: The rule description that was registered.
            model: The cost model that was registered.
            observed: Observation mask; defaults to `y` not NaN.
            input_tier: Highest tier the inputs allow (see
                `provenance.Filling.grade`).
            seed: Run seed, recorded in the checks.

        Returns:
            The report. It is a result, not an exception, when the claim is
            not issued.

        Raises:
            BaselineError: On a second call, or when the rule or the cost
                model differ from what was registered.
        """
        if self.used:
            logger.debug("refused a second evaluation of the baseline claim")
            raise BaselineError(
                "the baseline claim was already evaluated on C; a second "
                "look at the confirmation set is not allowed"
            )
        if (
            Registration.fingerprint(rule) != self.registration.rule_hash
            or model.digest != self.registration.cost_model_hash
        ):
            logger.debug("refused a rule or cost model other than registered")
            raise BaselineError(
                "the rule or the cost model differs from what was registered "
                "before C was opened"
            )
        self.used = True
        return self.run(y, a, b, clusters, observed, input_tier, seed, model)

    def run(
        self,
        y: ArrayLike,
        a: ArrayLike,
        b: ArrayLike,
        clusters: ArrayLike,
        observed: ArrayLike | None,
        input_tier: qualification.Tier,
        seed: int,
        model: costs.Tariff,
    ) -> Outcome:
        """Computes the report once the call has been authorised.

        Args:
            y: Outcomes on `C` (NaN where unobserved).
            a: The frozen rule's actions on `C`.
            b: The baseline decisions on `C`.
            clusters: Grouping unit of each row.
            observed: Observation mask; defaults to `y` not NaN.
            input_tier: Highest tier the inputs allow.
            seed: Run seed, recorded in the checks.
            model: The cost model that was registered.

        Returns:
            The report. No endpoint test is run, and the claim is not
            issued, when outcomes are selective or the observed rows span
            fewer than `MIN_CLUSTERS` clusters.
        """
        outcomes = numpy.asarray(y, dtype=float)
        mask = (
            ~numpy.isnan(outcomes)
            if observed is None
            else numpy.asarray(observed).astype(bool)
        )
        selectivity = Selectivity.screen(mask, b)
        labels = numpy.asarray(clusters)
        reasons: list[str] = []
        if selectivity.flagged:
            reasons.append(
                "outcomes are observed depending on the baseline decision "
                "(selective labels); the naive comparison is biased"
            )
        else:
            warrant = Selectivity.authority()
            if not warrant.gating:
                reasons.append(
                    "the selective-labels screen is not certified ("
                    f"{warrant.reason}), so finding no selection does not "
                    "show outcomes are observed independently of the baseline"
                )
        n_clusters = int(numpy.unique(labels[mask]).size) if mask.any() else 0
        if n_clusters < MIN_CLUSTERS:
            reasons.append(
                f"{n_clusters} clusters is below the measured minimum of "
                f"{MIN_CLUSTERS} for a calibrated test"
            )
        endpoints: tuple[Clustered, ...] = ()
        if not reasons:
            endpoints = tuple(
                Clustered.ttest(
                    costs.Outcomes(outcomes[mask]).advantage(
                        numpy.asarray(a)[mask],
                        numpy.asarray(b)[mask],
                        t,
                    ),
                    labels[mask],
                )
                for t in (self.registration.t_lo, self.registration.t_hi)
            )
        return self.assemble(
            endpoints, reasons, selectivity, input_tier, seed, model
        )

    def examine(
        self,
        endpoints: tuple[Clustered, ...],
        tier: qualification.Tier,
        seed: int,
    ) -> tuple[qualification.Check, ...]:
        """Builds one check per endpoint test.

        Args:
            endpoints: The tests at `t_lo` and `t_hi`, or empty when none
                was run.
            tier: Tier of the checks.
            seed: Run seed, recorded in the checks.

        Returns:
            The checks, in endpoint order; a test whose p-value is at most
            the registered level warns, any other passes.
        """
        alpha = self.registration.alpha
        points = (self.registration.t_lo, self.registration.t_hi)
        return tuple(
            qualification.Check(
                identifier=f"{CHECK_PREFIX}:delta@t={t:.4f}",
                null=f"Delta(t) <= 0 at t = {t:.4f}",
                statistic=e.statistic if numpy.isfinite(e.statistic) else 0.0,
                p_value=e.p_value,
                interval=None,
                effect=e.mean,
                n=e.n,
                decision=(
                    qualification.Decision.WARN
                    if e.p_value <= alpha
                    else qualification.Decision.PASS
                ),
                subset=qualification.Subset.CONFIRMATION,
                seeds=(seed, "framing.baseline", index),
                tier=tier,
            )
            for index, (t, e) in enumerate(zip(points, endpoints, strict=False))
        )

    def assemble(
        self,
        endpoints: tuple[Clustered, ...],
        reasons: list[str],
        selectivity: Selectivity,
        input_tier: qualification.Tier,
        seed: int,
        model: costs.Tariff,
    ) -> Outcome:
        """Builds the checks, the claim and the report.

        Args:
            endpoints: The tests at `t_lo` and `t_hi`, or empty when none
                was run.
            reasons: Why no test was run; empty when the tests were run.
            selectivity: The selective-label finding.
            input_tier: Highest tier the inputs allow.
            seed: Run seed, recorded in the checks.
            model: The cost model that was registered.

        Returns:
            The report. Its status is `not_issued` when there are reasons,
            `issued` when the larger endpoint p-value is at most the
            registered level, and `not_shown` otherwise. The claim keeps
            `input_tier` only when it is issued and is `unverified` if not.
        """
        alpha = self.registration.alpha
        p_value = max((e.p_value for e in endpoints), default=None)
        issued = bool(endpoints) and p_value is not None and p_value <= alpha
        if reasons:
            status = "not_issued"
        elif issued:
            status = "issued"
        else:
            status = "not_shown"
            reasons = [
                (
                    "the gain is not shown to be positive at both ends of the "
                    f"cost range at level {alpha}"
                )
            ]
        tier = input_tier if issued else qualification.Tier.UNVERIFIED
        logger.info("baseline claim evaluated on C: %s", status)
        points = (self.registration.t_lo, self.registration.t_hi)
        checks = self.examine(endpoints, tier, seed)
        claim = qualification.Claim(
            identifier=CLAIM_ID,
            statement=(
                "net benefit of the model exceeds net benefit of the current "
                f"process over thresholds [{points[0]:.4f}, {points[1]:.4f}]"
            ),
            checks=tuple(c.identifier for c in checks)
            or (f"{CHECK_PREFIX}:not_computed",),
            adjusted_p_value=p_value if issued else None,
            effect=min((e.mean for e in endpoints), default=0.0),
            tier=tier,
            assumptions=(
                "outcomes observed independently of the baseline decision",
                "the action rule was frozen on X before C was opened",
                "cluster-robust standard error, asymptotic in the clusters",
                f"cost model {model.digest[:12]} fixed before C",
            ),
        )
        return Outcome(
            issued=issued,
            status=status,
            reasons=tuple(reasons),
            endpoints=endpoints,
            p_value=p_value,
            selectivity=selectivity,
            registration=self.registration.digest,
            checks=checks,
            claim=claim,
        )
