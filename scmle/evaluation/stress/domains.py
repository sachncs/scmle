"""The domain-held-out gap and the worst domain (I5).

`Domains` holds each domain out in turn: a refit that never saw the
domain predicts it (out of domain), and refits that saw the rest of the
domain predict it fold by fold (in domain). The gap between the two
losses on the same rows says how much worse the model does on a domain
it has not met, and the worst domain is named (Gulrajani and Lopez-Paz
[10]). The domains are the declared groups of the evaluation rows (sites,
regions, devices) or, for a series, contiguous periods.
"""

import itertools
import logging
from typing import Any
from typing import cast
from typing import ClassVar

import numpy
import pandas
from sklearn import base
from sklearn import model_selection

from scmle.contracts import models
from scmle.contracts import tasks
from scmle.evaluation import diagnostics
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict
from scmle.evaluation.stress import concept

logger = logging.getLogger(__name__)


class Domains(probe.Probe):
    """I5: how much worse the model does on a domain it has not seen.

    The domains are the groups of the evaluation rows (`inputs.groups`),
    merged into `domains` group folds when there are more, or, for a
    series, `domains` contiguous periods. For each domain the candidate is
    refitted (`sklearn.base.clone`) on the other domains and scored on it
    (each row's out-of-domain loss), and refitted `folds` times on the
    other domains plus the rest of the domain (each row's in-domain loss).
    In a domain merged from several groups the in-domain folds are whole
    groups (`clusters`), so neither refit has seen the scored row's own
    group: otherwise the gap would measure seen against unseen groups
    (K8's question), not the domain. A domain's gap is the mean of
    out-of-domain less in-domain loss over its rows (`concept.Loss`), with
    a paired percentile bootstrap at the Bonferroni level
    1 - (1 - `probe.LEVEL`) / m over the m domains, so the worst-domain
    claim holds family-wise; the bootstrap resamples whole groups in a
    merged domain, since rows of one group are not independent, and rows
    otherwise. The statistic is
    the worst domain's gap, held to `gap`. Opt-in group `shift`. Catalogue
    id I5, references [10] [1] of ml_testing.md.

    Attributes:
        domains: Most domains, 5. Derivation: the K-fold default of the
            refitting tests (`Splits.folds`); more groups are merged into
            this many group folds so the refits stay at `domains` * (1 +
            `folds`).
        folds: In-domain folds, 5. Derivation: the same K-fold default.
        gap: Ceiling on the worst domain's gap, 0.0. Derivation: any gap
            the family-wise interval shows at size `alpha` = 0.05 (section
            0); a practical margin is left to the release configuration.
    """

    name = "shift_domains"
    ids = ("I5",)
    axis = verdict.Axis.SHIFT
    cost = verdict.Cost.MID
    citations = ("[10]", "[1]")
    tasks = tasks.STANDARD_TASKS
    domains: ClassVar[int] = 5
    folds: ClassVar[int] = 5
    gap: ClassVar[float] = 0.0
    passes = 0.0
    units = domains * (1 + folds)

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Holds each domain out and holds the worst gap to `gap`.

        Args:
            inputs: The fitted candidate and evaluation data.

        Returns:
            Fail when the worst domain's gap is shown above `gap`, pass
            otherwise; unassessable without groups or a time order, with
            fewer than two domains or a domain too small to fold, or for
            a model that cannot be cloned; truncated when the deadline cut
            the refits.
        """
        if inputs.groups is None and not inputs.temporal:
            return self.refuse(
                "no domain declared: neither groups nor a time order"
            )
        try:
            base.clone(inputs.estimator)
        except TypeError:
            # handled: returned as an unassessable verdict
            return self.refuse("the model cannot be cloned for refits")
        frame = inputs.features.reset_index(drop=True)
        target = inputs.target.reset_index(drop=True)
        labels = self.label(inputs, len(frame))
        found = numpy.unique(labels)
        sizes = numpy.bincount(labels)
        if len(found) < 2 or sizes.min() < self.folds:  # noqa: PLR2004 -- a gap needs two domains
            return self.refuse(
                f"{len(found)} domains, the smallest of {int(sizes.min())} "
                f"rows: two domains of at least {self.folds} rows are needed"
            )
        members = self.clusters(inputs, len(frame))
        losses: list[numpy.ndarray] = []
        memberships: list[numpy.ndarray] = []
        planned = len(found) * (1 + self.folds)
        for domain in found:
            late = self.cutoff(
                inputs, done=len(losses) * (1 + self.folds), planned=planned
            )
            if late is not None:
                return late
            inside = labels == domain
            losses.append(
                self.held(inputs, frame, target, inside, members[inside])
            )
            memberships.append(members[inside])
        return self.worst(inputs, losses, memberships)

    @staticmethod
    def clusters(inputs: diagnostics.Input, rows: int) -> numpy.ndarray:
        """Each evaluation row's independent unit.

        Args:
            inputs: The evaluation data, with its groups.
            rows: Evaluation rows.

        Returns:
            The group codes when groups are declared, else each row's own
            position.
        """
        if inputs.groups is None:
            return numpy.arange(rows)
        groups = inputs.groups.reset_index(drop=True).to_numpy()
        return pandas.factorize(groups, use_na_sentinel=False)[0]

    def label(self, inputs: diagnostics.Input, rows: int) -> numpy.ndarray:
        """Each evaluation row's domain number.

        Args:
            inputs: The evaluation data, with its groups or time order.
            rows: Evaluation rows.

        Returns:
            Domain numbers from zero: the groups themselves when there are
            at most `domains`, else group folds; contiguous periods for a
            series.
        """
        if inputs.groups is None:
            return numpy.repeat(
                numpy.arange(self.domains),
                [
                    len(p)
                    for p in numpy.array_split(numpy.arange(rows), self.domains)
                ],
            )
        groups = inputs.groups.reset_index(drop=True).to_numpy()
        codes = pandas.factorize(groups, use_na_sentinel=False)[0]
        if codes.max() < self.domains:
            return codes
        labels = numpy.zeros(rows, dtype=int)
        splitter = model_selection.GroupKFold(self.domains)
        for number, fold in enumerate(
            splitter.split(numpy.zeros(rows), groups=codes)
        ):
            labels[fold[1]] = number
        return labels

    def held(
        self,
        inputs: diagnostics.Input,
        frame: pandas.DataFrame,
        target: pandas.Series,
        inside: numpy.ndarray,
        owners: numpy.ndarray,
    ) -> numpy.ndarray:
        """The out-of-domain less in-domain loss of each row of one domain.

        Args:
            inputs: The candidate and its seed.
            frame: The evaluation features, indexed from zero.
            target: The evaluation target, indexed alike.
            inside: Whether each row is in the domain.
            owners: Each domain row's group (`clusters`); the in-domain
                folds keep a group whole when the domain holds two or more,
                and are shuffled rows otherwise.

        Returns:
            One loss difference per row of the domain.
        """
        loss = concept.Loss(task=inputs.task)
        rows = numpy.flatnonzero(inside)
        others = numpy.flatnonzero(~inside)
        outside = self.fit(inputs, frame, target, others)
        away = loss.rows(outside, frame.iloc[rows], target.iloc[rows])
        home = numpy.zeros(len(rows))
        count = len(numpy.unique(owners))
        splitter = (
            model_selection.KFold(
                self.folds, shuffle=True, random_state=inputs.seed
            )
            if count < 2  # noqa: PLR2004 -- a group fold needs two groups
            else model_selection.GroupKFold(min(self.folds, count))
        )
        for train, test in splitter.split(rows, groups=owners):
            model = self.fit(
                inputs, frame, target, numpy.r_[others, rows[train]]
            )
            home[test] = loss.rows(
                model, frame.iloc[rows[test]], target.iloc[rows[test]]
            )
        return away - home

    @staticmethod
    def fit(
        inputs: diagnostics.Input,
        frame: pandas.DataFrame,
        target: pandas.Series,
        rows: numpy.ndarray,
    ) -> Any:
        """A clone of the candidate fitted on some evaluation rows.

        Args:
            inputs: The candidate.
            frame: The evaluation features, indexed from zero.
            target: The evaluation target, indexed alike.
            rows: The positions to fit on.

        Returns:
            The fitted clone.
        """
        return cast("models.Estimator", base.clone(inputs.estimator)).fit(
            frame.iloc[rows], target.iloc[rows]
        )

    def worst(
        self,
        inputs: diagnostics.Input,
        losses: list[numpy.ndarray],
        memberships: list[numpy.ndarray],
    ) -> verdict.Verdict:
        """Bootstraps every domain's gap and holds the worst to `gap`.

        Args:
            inputs: The evaluation data, with its seed.
            losses: Each domain's per-row loss differences.
            memberships: Each domain's per-row groups (`clusters`).

        Returns:
            The decision on the domain with the largest gap.
        """
        rng = numpy.random.default_rng(inputs.seed)
        tail = (1.0 - probe.LEVEL) / (2.0 * len(losses))
        intervals = []
        for differences, members in zip(losses, memberships, strict=True):
            means = self.resample(rng, differences, members)
            intervals.append(
                probe.Interval(
                    estimate=float(differences.mean()),
                    low=float(numpy.quantile(means, tail)),
                    high=float(numpy.quantile(means, 1.0 - tail)),
                )
            )
        leader = int(numpy.argmax([i.estimate for i in intervals]))
        return self.decide(
            intervals[leader],
            verdict.Ceiling(name="gap", value=self.gap),
            {
                "gaps": [i.estimate for i in intervals],
                "worst": leader,
                "domains": len(losses),
                "design": "groups" if inputs.groups is not None else "periods",
                "level": 1.0 - 2.0 * tail,
            },
        )

    @staticmethod
    def resample(
        rng: numpy.random.Generator,
        differences: numpy.ndarray,
        members: numpy.ndarray,
    ) -> list[float]:
        """Bootstrap means of one domain's loss differences.

        Args:
            rng: The seeded source of randomness.
            differences: The domain's per-row loss differences.
            members: Each row's group (`clusters`).

        Returns:
            `probe.RESAMPLES` means, each over whole groups drawn with
            replacement when the domain holds two or more groups, else
            over rows drawn with replacement.
        """
        codes, rows = numpy.unique(members, return_inverse=True)
        if len(codes) < 2:  # noqa: PLR2004 -- a cluster bootstrap needs two groups
            return [
                float(rng.choice(pool, len(pool)).mean())
                for pool in itertools.repeat(differences, probe.RESAMPLES)
            ]
        sums = numpy.bincount(rows, weights=differences)
        sizes = numpy.bincount(rows).astype(float)
        drawn = rng.integers(0, len(codes), (probe.RESAMPLES, len(codes)))
        return list(sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1))
