"""Preprocessing steps chosen by name: imputers and categorical encoders.

Each strategy is a subclass registered under its configured name, so the
column kinds pick a step by looking the name up instead of branching on it.
"""

import abc
import importlib
import logging
from typing import Any
from typing import ClassVar

from sklearn import impute
from sklearn import preprocessing

from scmle.contracts import errors

logger = logging.getLogger(__name__)


class Imputation(abc.ABC):
    """A missing-value strategy for numeric columns.

    Attributes:
        strategy: The configured name of the strategy.
        members: Each registered strategy name to its class.
    """

    strategy: ClassVar[str]
    members: ClassVar[dict[str, type["Imputation"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass under its strategy name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Imputation.members[cls.strategy] = cls

    @classmethod
    def choose(cls, strategy: str) -> "Imputation":
        """Builds the strategy registered under a name.

        Args:
            strategy: One of `median`, `indicator` (median plus missing
                indicator columns) or `iterative`.

        Returns:
            The strategy.

        Raises:
            ConfigError: For an unknown strategy.
        """
        member = cls.members.get(strategy)
        if member is None:
            logger.debug("refused an unknown missing-value strategy")
            raise errors.ConfigError(
                f"unknown missing-value strategy '{strategy}'"
            )
        return member()

    @abc.abstractmethod
    def imputer(self) -> Any:
        """Builds the imputer of this strategy.

        Returns:
            An unfitted scikit-learn imputer.
        """


class Median(Imputation):
    """Imputes the training median."""

    strategy = "median"

    def imputer(self) -> Any:
        """Builds a median imputer that keeps empty columns.

        Returns:
            An unfitted `SimpleImputer`.
        """
        return impute.SimpleImputer(strategy="median", keep_empty_features=True)


class Indicator(Imputation):
    """Imputes the training median and adds missing-indicator columns."""

    strategy = "indicator"

    def imputer(self) -> Any:
        """Builds a median imputer with missing indicators.

        Returns:
            An unfitted `SimpleImputer` with `add_indicator` set.
        """
        return impute.SimpleImputer(
            strategy="median", keep_empty_features=True, add_indicator=True
        )


class Iterative(Imputation):
    """Imputes each column from the others, round by round."""

    strategy = "iterative"

    def imputer(self) -> Any:
        """Builds a seeded iterative imputer.

        Returns:
            An unfitted `IterativeImputer` of five rounds.
        """
        # Imported for its side effect (it enables the experimental imputer)
        # and kept lazy so it runs only when the imputer is requested.
        importlib.import_module("sklearn.experimental.enable_iterative_imputer")
        return impute.IterativeImputer(
            max_iter=5,
            keep_empty_features=True,
            random_state=0,
            sample_posterior=False,
        )


class Encoding(abc.ABC):
    """An encoder for high-cardinality categorical columns.

    Attributes:
        name: The configured name of the encoding.
        members: Each registered encoding name to its class.
    """

    name: ClassVar[str]
    members: ClassVar[dict[str, type["Encoding"]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Registers a subclass under its encoding name.

        Args:
            **kwargs: Passed on to `object.__init_subclass__`.
        """
        super().__init_subclass__(**kwargs)
        Encoding.members[cls.name] = cls

    @abc.abstractmethod
    def encoder(self, seed: int) -> Any:
        """Builds the encoder of this encoding.

        Args:
            seed: Random seed for any cross-fitting folds.

        Returns:
            An unfitted scikit-learn encoder.
        """


class Target(Encoding):
    """Smoothed, cross-fitted target encoding.

    The encoding of a training row never sees its own label.
    """

    name = "target"

    def encoder(self, seed: int) -> Any:
        """Builds a five-fold target encoder.

        Args:
            seed: Random seed for the cross-fitting folds.

        Returns:
            An unfitted `TargetEncoder`.
        """
        return preprocessing.TargetEncoder(
            smooth="auto",
            cv=5,
            random_state=seed,  # pyright: ignore[reportArgumentType]  # scikit-learn infers this parameter as str from its default
        )


class Ordinal(Encoding):
    """Integer codes, unseen levels -1.

    For models that treat the codes as categories natively.
    """

    name = "ordinal"

    def encoder(self, seed: int) -> Any:  # noqa: ARG002 -- Encoding hook; every encoding shares this signature
        """Builds an ordinal encoder.

        Args:
            seed: Ignored; the codes are not random.

        Returns:
            An unfitted `OrdinalEncoder`.
        """
        return preprocessing.OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
