"""Strata and permutations of the conditional skill test, and its result."""

import dataclasses
import logging
from typing import Any
from typing import Self

import numpy
import pandas
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor

from scmle.assurance.admissibility.leakage.fitting import Fitting
from scmle.assurance.admissibility.leakage.settings import CONDITIONAL
from scmle.assurance.admissibility.leakage.settings import Config
from scmle.contracts import qualification
from scmle.runtime import randomness

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Conditional:
    """Conditional permutation test of one feature.

    Attributes:
        feature: Feature name.
        skill: Observed single-feature skill.
        null: Mean skill over stratum-preserving permutations.
        p_value: Permutation p-value.
        strata: Number of strata used.
        signal: p <= alpha: the feature keeps predictive value given
            the others, to the extent the strata capture them.
        check: Ledger record.
    """

    feature: str
    skill: float
    null: float
    p_value: float
    strata: int
    signal: bool
    check: qualification.Check

    @classmethod
    def condition(
        cls,
        feature: pandas.Series,
        others: pandas.DataFrame,
        target: pandas.Series,
        task: str,
        cfg: Config,
        groups: pandas.Series | None = None,
        block: int | None = None,
        subset: qualification.Subset = qualification.Subset.EXPLORATION,
    ) -> Self:
        """Tests whether the feature keeps predictive value given the others.

        Args:
            feature: The feature under test.
            others: The other admitted features (the conditioning set).
            target: The outcome.
            task: `classification` or `regression`.
            cfg: Settings.
            groups: Group label per row, for the cross-fitting folds.
            block: Consecutive rows per time block, for the folds.
            subset: Set the rows belong to.

        Returns:
            The test. It never gates: it only supports an escalation.

        Raises:
            ValueError: If both `groups` and `block` are given, or the
                target is invalid (see `Target.vectorize`).
        """
        fitting = Fitting.build(task, cfg, groups, block)
        name = str(feature.name)
        y = fitting.target.vectorize(target)
        x = Fitting.design(feature)
        path = f"{CONDITIONAL}.{name}"
        labels = cls.stratify(feature, others, cfg)
        members = [numpy.flatnonzero(labels == v) for v in numpy.unique(labels)]
        measured = fitting.measure(
            x,
            y,
            path,
            lambda rng: (x[cls.scramble(len(y), members, rng)], y),
        )
        skill, null = measured[0], measured[2]
        p_value = Fitting.significance(skill, null)
        keeps = p_value <= cfg.alpha
        check = qualification.Check(
            identifier=path,
            null=(
                "given the other features, the feature has no predictive skill "
                "beyond permutation within strata"
            ),
            statistic=skill,
            p_value=p_value,
            interval=None,
            effect=skill - float(numpy.mean(null)),
            n=len(y),
            decision=(
                qualification.Decision.WARN
                if keeps
                else qualification.Decision.PASS
            ),
            subset=subset,
            seeds=randomness.Stream(
                seed=cfg.seed, component=path, index=1
            ).path(),
            tier=qualification.Tier.UNVERIFIED,
        )
        return cls(
            feature=name,
            skill=skill,
            null=float(numpy.mean(null)),
            p_value=p_value,
            strata=len(members),
            signal=keeps,
            check=check,
        )

    @staticmethod
    def stratify(
        feature: pandas.Series, others: pandas.DataFrame, cfg: Config
    ) -> numpy.ndarray:
        """Strata for the conditional permutation: leaves of a small tree.

        The tree predicts the feature from the other features (a crude
        estimate of its conditional mean or class): a regression tree for a
        numeric, non-boolean feature, whose missing values are filled with
        the median for the fit, and a classification tree otherwise. The
        strata depend only on the other features, so missingness of the
        feature is not itself a stratum: a feature recorded only for some
        outcomes must be able to move. With no other features there is one
        stratum.

        Args:
            feature: The feature to be permuted.
            others: The other admitted features; may have no columns.
            cfg: Settings (`strata`, `min_samples_leaf`).

        Returns:
            An integer label per row (the tree leaf of the row, at most
            `strata` distinct values).
        """
        if others.shape[1] == 0:
            return numpy.zeros(len(feature), dtype="int64")
        z = numpy.hstack([Fitting.design(others[c]) for c in others.columns])
        if pandas.api.types.is_numeric_dtype(feature) and not (
            pandas.api.types.is_bool_dtype(feature)
        ):
            values = feature.to_numpy(dtype="float64")
            filled = numpy.where(
                numpy.isnan(values), numpy.nanmedian(values), values
            )
            tree: Any = DecisionTreeRegressor(
                max_leaf_nodes=cfg.strata,
                min_samples_leaf=cfg.min_samples_leaf,
                random_state=0,
            ).fit(z, filled)
        else:
            codes = pandas.factorize(feature.astype("object"))[0]
            tree = DecisionTreeClassifier(
                max_leaf_nodes=cfg.strata,
                min_samples_leaf=cfg.min_samples_leaf,
                random_state=0,
            ).fit(z, codes)
        leaves: numpy.ndarray = tree.apply(z).astype("int64")
        return leaves

    @staticmethod
    def scramble(
        n: int, members: list[numpy.ndarray], rng: numpy.random.Generator
    ) -> numpy.ndarray:
        """Draws a row order that permutes rows within each stratum.

        Args:
            n: Number of rows.
            members: Row positions of each stratum.
            rng: Random generator.

        Returns:
            Integer positions; rows move only within their stratum.
        """
        order = numpy.arange(n)
        for where in members:
            order[where] = where[rng.permutation(len(where))]
        return order
