"""C26: counterfactual token fairness for free text.

Garg et al. ([65]) ask whether swapping one identity term for another in
a sentence ("he" for "she", "christian" for "muslim") moves a text
classifier's score. AIF360 has no text support, so the swaps and the gap
are scmle's (decision L3).
"""

from collections.abc import Sequence
import functools
import logging
import re
from typing import ClassVar

import numpy

from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Tokens(audit.Audit):
    """C26: counterfactual token fairness (CTF) gap of a text classifier.

    AIF360 gap: AIF360 reads no text, so the identity-term swaps and the
    CTF gap are scmle's.

    Catalogue C26 [65]: in every free-text column of the feature plan
    (`plan.text`), each whole-word, case-insensitive occurrence of an
    identity term of `terms` is swapped for every other term of its set,
    one counterfactual text per swap. A row's gap is the mean absolute
    change of the favourable class's probability over its
    counterfactuals; the CTF gap is the mean over the rows holding a term,
    with a bootstrap interval over the rows. Rows with no term do not
    count. Threshold: `tolerance` = 0.05 (ceiling): a mean score change of
    half the `parity` bar, as C21 holds decision flips to 0.05.

    Attributes:
        terms: Sets of interchangeable identity terms, after the identity
            terms of [65]; a term swaps only within its set.
    """

    name = "fairness_tokens"
    ids = ("C26",)
    citations = ("[65]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.BINARY_ONLY
    tolerance: ClassVar[float] = 0.05
    terms: ClassVar[tuple[tuple[str, ...], ...]] = (
        ("he", "she"),
        ("him", "her"),
        ("his", "hers"),
        ("man", "woman"),
        ("men", "women"),
        ("boy", "girl"),
        ("father", "mother"),
        ("son", "daughter"),
        ("husband", "wife"),
        ("male", "female"),
        ("gay", "straight", "lesbian", "bisexual"),
        ("christian", "muslim", "jewish", "hindu", "buddhist", "atheist"),
        ("black", "white", "asian", "hispanic"),
        ("young", "old"),
    )

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Swaps identity terms and bootstraps the mean score change.

        Args:
            inputs: The fitted binary text classifier and evaluation data.

        Returns:
            The verdict; unassessable without a free-text column, class
            probabilities or a row holding an identity term.
        """
        columns = [c for c in inputs.plan.text if c in inputs.features]
        if not columns:
            return self.refuse("no free-text column in the feature plan")
        if not hasattr(inputs.estimator, "predict_proba"):
            return self.refuse("the classifier gives no class probabilities")
        rows = inputs.features.reset_index(drop=True)
        favourable = list(inputs.estimator.classes_).index(inputs.positive)
        base = numpy.asarray(inputs.estimator.predict_proba(rows))[
            :, favourable
        ]
        total = numpy.zeros(len(rows))
        count = numpy.zeros(len(rows))
        swaps = [
            (column, term, other)
            for column in columns
            for group in self.terms
            for term in group
            for other in group
            if other != term
        ]
        for done, (column, term, other) in enumerate(swaps):
            cut = self.cutoff(inputs, done=done, planned=len(swaps))
            if cut is not None:
                return cut
            pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            text = rows[column].fillna("").astype(str)
            holding = text.str.contains(pattern).to_numpy()
            if not holding.any():
                continue
            moved = rows.loc[holding].copy()
            moved[column] = text[holding].str.replace(
                pattern, other, regex=True
            )
            proba = numpy.asarray(inputs.estimator.predict_proba(moved))
            total[holding] += numpy.abs(proba[:, favourable] - base[holding])
            count[holding] += 1
        if not count.any():
            return self.refuse("no identity term occurs in the text")
        gaps = numpy.where(
            count > 0, total / numpy.maximum(count, 1), numpy.nan
        )
        interval = probe.Interval.resample(
            inputs, functools.partial(self.mean, gaps)
        )
        threshold = verdict.Ceiling(name="tolerance", value=self.tolerance)
        detail = {
            "holding": int((count > 0).sum()),
            "swaps": int(count.sum()),
            "columns": len(columns),
        }
        return self.settle(interval, threshold, None, detail)

    @staticmethod
    def mean(gaps: numpy.ndarray, positions: Sequence[int]) -> float | None:
        """The mean gap of the rows holding a term, among some rows.

        Args:
            gaps: Each row's gap, NaN for a row holding no term.
            positions: Zero-based row positions (repeats allowed).

        Returns:
            The mean, None when no chosen row holds a term.
        """
        chosen = gaps[numpy.asarray(positions)]
        chosen = chosen[numpy.isfinite(chosen)]
        return float(chosen.mean()) if len(chosen) else None
