"""How purely one column's values sort the rows into the target's classes.

`scmle.data.validation.columns` scores each feature's association with the
target by these two measures for the dataset fingerprint. Both count
integers, so a vectorised count gives exactly the score of the grouped
count or the fitted tree's `score` it replaces: on arcene (100 x 10,000)
the per-column association took 9.9 s of preparation, most of it in the
per-group value counts and in the tree's per-call input validation, not in
the fits (2026-12-04, one thread).
"""

import logging
from typing import Any

import numpy
import pandas
import sklearn
import sklearn.tree

logger = logging.getLogger(__name__)

# Most leaves of `stump`'s tree: enough to place a split at each change of
# class along a threshold rule's few cut points, while leaves of at least
# `max(3, rows // 100)` rows keep a noise column's in-sample gain low.
TREE_LEAVES = 20


class Purity:
    """Scores how purely one column sorts the rows into the target's classes.

    Attributes:
        target: Class labels the columns are scored against; missing
            labels are not counted.
    """

    def __init__(self, target: Any) -> None:
        """Holds the class labels every score is measured against.

        Args:
            target: Class labels aligned with the columns to score.
        """
        self.target = target

    def determinacy(self, key: Any) -> float:
        """Measures how well `key` groups determine the target class.

        One contingency table counts the classes of every group; the counts
        and so the score are those of a grouped value count, at a fraction of
        its cost on a wide table.

        Args:
            key: Grouping of rows (category values or numeric bins); rows
                whose key is missing belong to no group.

        Returns:
            A score in [0, 1]; 1 means every group maps to a single class,
            0 means no improvement over predicting the majority class.
        """
        groups = pandas.factorize(key)[0]
        labels = pandas.factorize(self.target)[0]
        counted = labels >= 0
        majority = numpy.bincount(labels[counted]).max()
        if len(labels) == majority:
            return 0.0
        width = int(labels.max()) + 1
        kept = counted & (groups >= 0)
        table = numpy.bincount(
            groups[kept] * width + labels[kept],
            minlength=(int(groups.max()) + 1) * width,
        ).reshape(-1, width)
        hits = table.max(axis=1).sum()
        return float((hits - majority) / (len(labels) - majority))

    def stump(self, values: pandas.Series) -> float:
        """Class-separation gain of a small decision tree on one feature.

        Fixed-width or quantile bins blur a sharp threshold (the bin that
        straddles it is impure), so a feature that separates the classes
        perfectly could score below the leakage cut-off. A depth-limited tree
        places its splits where the classes change, so a threshold rule scores
        1.0 while noise stays low (leaves must hold several rows).

        The labels are encoded as the tree encodes them and its accuracy is
        counted from the leaf each row falls in, the leaf `predict` reads: the
        tree's `score` without its validation, which cost more than the fit.

        Args:
            values: Numeric feature values aligned with the target.

        Returns:
            In-sample accuracy gain over predicting the majority class, in
            [0, 1].
        """
        classes, codes = numpy.unique(
            numpy.asarray(self.target), return_inverse=True
        )
        counts = numpy.bincount(codes)
        if counts.max() == len(codes):
            return 0.0
        majority = counts.max() / counts.sum()
        column = values.to_numpy().reshape(-1, 1)
        tree = sklearn.tree.DecisionTreeClassifier(
            max_leaf_nodes=TREE_LEAVES,
            min_samples_leaf=max(3, len(values) // 100),
            random_state=0,
        )
        # The parameters are the constants above; checking them each fit was
        # a fifth of the fit (arcene, 2026-12-04). The data is still checked.
        with sklearn.config_context(skip_parameter_validation=True):
            tree.fit(column, codes)
        leaves = tree.tree_.apply(
            numpy.ascontiguousarray(column, numpy.float32)
        )
        table = numpy.bincount(
            leaves * len(classes) + codes,
            minlength=tree.tree_.node_count * len(classes),
        )
        hits = table.reshape(-1, len(classes)).max(axis=1).sum()
        accuracy = float(hits / len(codes))
        return max(0.0, (accuracy - majority) / (1.0 - majority))
