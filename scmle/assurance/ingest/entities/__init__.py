"""Entity resolution: Fellegi-Sunter with blocking, checked by sampled labels.

Records are compared on a field vector. For comparison level `k` of a field,
`m_k = Pr(level | match)` and `u_k = Pr(level | non-match)`; the pair weight is
`sum log2(m_k / u_k)` under conditional independence of the fields given
match status (Fellegi and Sunter 1969, JASA 64(328), eqs. 24-28, read; they
write `log` without a base, and any monotone transform of `m/u` gives the
same rule, so `log2` is this module's choice). Pairs are classified as link,
possible link (clerical review) or non-link by an upper and a lower
threshold on the weight (their Corollary 1, eq. 19). The parameters are
estimated by EM on the blocked pairs, which is Winkler's approach and not
Fellegi and Sunter's: they estimate `m` and `u` from a labelled sample
(Method I) or from moment equations over at least three conditionally
independent fields (Method II). Winkler's EM paper was not read.

Blocking limits comparisons to pairs sharing a key in at least one of
several passes and reports the reduction ratio and, where truth is known,
pair completeness.

The independence assumption is false in practice, so the model's own
probabilities are not trusted. Precision and recall are estimated from a
stratified clerical sample of pairs by score band, labelled by the benchmark
(validation) or a named reviewer (use), with Clopper-Pearson band intervals
carried through by simulation. Without labels the result is `unverified`
and the links serve only to prevent leakage: link-then-group joins every pair
above the lower threshold into one group, which errs toward keeping more rows
together, and never merges attribute values.

What matters to the instrument is cross-split link recall: the share of
true-match pairs that end in one group, because the evaluation splits the
data by group.
"""

from collections.abc import Sequence
import dataclasses
import logging

import numpy
import pandas

from scmle.assurance.ingest.entities.blocking import Blocking
from scmle.assurance.ingest.entities.blocking import Exact
from scmle.assurance.ingest.entities.blocking import Field
from scmle.assurance.ingest.entities.blocking import MAX_BLOCK
from scmle.assurance.ingest.entities.blocking import Pair
from scmle.assurance.ingest.entities.blocking import Pass
from scmle.assurance.ingest.entities.blocking import Prefix
from scmle.assurance.ingest.entities.blocking import Soundex
from scmle.assurance.ingest.entities.fitting import AGREE
from scmle.assurance.ingest.entities.fitting import DISAGREE
from scmle.assurance.ingest.entities.fitting import Forest
from scmle.assurance.ingest.entities.fitting import LEVELS
from scmle.assurance.ingest.entities.fitting import MISSING
from scmle.assurance.ingest.entities.fitting import Model
from scmle.assurance.ingest.entities.fitting import SIMILAR
from scmle.assurance.ingest.entities.fitting import SIMILAR_AT
from scmle.assurance.ingest.entities.resolution import Quality
from scmle.assurance.ingest.entities.resolution import Resolution
from scmle.assurance.ingest.entities.sampling import Band
from scmle.assurance.ingest.entities.sampling import BANDS
from scmle.assurance.ingest.entities.sampling import Estimate
from scmle.assurance.ingest.entities.sampling import GROUP_PROBABILITY
from scmle.assurance.ingest.entities.sampling import Labeler
from scmle.assurance.ingest.entities.sampling import Sample
from scmle.assurance.ingest.entities.similarity import Text
from scmle.contracts import errors

logger = logging.getLogger(__name__)

__all__ = [
    "AGREE",
    "BANDS",
    "DISAGREE",
    "GROUP_PROBABILITY",
    "LEVELS",
    "MAX_BLOCK",
    "MISSING",
    "SIMILAR",
    "SIMILAR_AT",
    "Band",
    "Blocking",
    "Estimate",
    "Exact",
    "Field",
    "Forest",
    "Labeler",
    "Model",
    "Pair",
    "Pass",
    "Prefix",
    "Quality",
    "Resolution",
    "Resolver",
    "Sample",
    "Soundex",
    "Text",
]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Resolver:
    """How one record set is resolved: fields, passes and the clerical sample.

    Attributes:
        fields: Fields compared.
        passes: Blocking passes.
        labeler: Gives the true match status of a record pair; with it the
            thresholds come from the clerical sample, without it they come
            from the model's weights and the result is `unverified`.
        reviewer: Who labels; required with a labeler.
        quota: Pairs sampled per score band.
        precision: Target precision of the match call (`1 - mu`).
        seed: Seed of the sample.
    """

    fields: Sequence[Field]
    passes: Sequence[Pass] = ()
    labeler: Labeler | None = None
    reviewer: str = ""
    quota: int = 60
    precision: float = 0.95
    seed: int = 0

    def compare(
        self, records: pandas.DataFrame, pairs: Sequence[Pair]
    ) -> numpy.ndarray:
        """Compares every pair on every field.

        Args:
            records: One row per record.
            pairs: Record-index pairs.

        Returns:
            An int8 array of shape (pairs, fields) holding `AGREE`, `SIMILAR`
            or `DISAGREE`, or `MISSING` where either value is empty.
        """
        fields = self.fields
        columns = {
            f.name: [Text.normalize(v) for v in records[f.name]] for f in fields
        }
        out = numpy.full((len(pairs), len(fields)), MISSING, dtype=numpy.int8)
        for row, (i, j) in enumerate(pairs):
            for col, field in enumerate(fields):
                a, b = columns[field.name][i], columns[field.name][j]
                if not a or not b:
                    continue
                if a == b:
                    out[row, col] = AGREE
                elif field.fuzzy and Text(a).jarowinkler(b) >= SIMILAR_AT:
                    out[row, col] = SIMILAR
                else:
                    out[row, col] = DISAGREE
        return out

    def resolve(self, records: pandas.DataFrame) -> Resolution:
        """Resolves entities within one record set.

        Args:
            records: One row per record (stack two sources before calling).

        Returns:
            The resolution. Grouping uses the lower threshold `t_group`, the
            smallest weight at which sampled precision is still above half,
            so possible matches are grouped too.

        Raises:
            InputError: If a labeler is given without a non-blank reviewer.
        """
        if self.labeler is not None and not self.reviewer.strip():
            logger.debug("refused a labeler without a named reviewer")
            raise errors.InputError("a labeler needs a named reviewer")
        count = len(records)
        pairs, skipped = Blocking(passes=self.passes).pairs(records)
        total = count * (count - 1) / 2
        reduction = 1.0 - len(pairs) / total if total else 1.0
        if not pairs:
            return Resolution.isolate(
                count, len(self.fields), reduction, skipped
            )
        levels = self.compare(records, pairs)
        model = Model.fit(levels)
        weights = model.weights(levels)
        sample = Sample(
            weights=weights,
            pairs=pairs,
            labeler=self.labeler,
            reviewer=self.reviewer,
            quota=self.quota,
            seed=self.seed,
        )
        t_match, t_group, estimate, tier = sample.calibrate(
            model.prior, self.precision
        )
        t_group = min(t_group, t_match)
        links = tuple(
            p for p, w in zip(pairs, weights, strict=True) if w >= t_group
        )
        logger.info(
            "resolved %d records into %d links over %d compared pairs",
            count,
            len(links),
            len(pairs),
        )
        return Resolution(
            groups=Forest(count).components(links),
            links=links,
            group=t_group,
            t_match=t_match,
            model=model,
            compared=len(pairs),
            reduction=reduction,
            blocks=skipped,
            estimate=estimate,
            tier=tier,
        )
