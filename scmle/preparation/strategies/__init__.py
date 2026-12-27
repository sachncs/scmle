"""Data strategies: end-to-end variants of how a candidate is prepared.

A strategy decides *whether it applies* (with a reason when it does not) and
*how to build* the complete candidate pipeline. The search evaluates each
applicable strategy as its own independent, comparable candidate on the
original validation distribution, so a technique is adopted only on evidence.
Every concrete strategy registers itself on `Strategy`; `Strategy.lookup`
finds one by the name a trial records.
"""

import logging

from scmle.preparation.strategies.features import Construction
from scmle.preparation.strategies.features import Encoding
from scmle.preparation.strategies.features import Features
from scmle.preparation.strategies.features import Imputation
from scmle.preparation.strategies.features import Indicators
from scmle.preparation.strategies.features import Interactions
from scmle.preparation.strategies.features import Iterative
from scmle.preparation.strategies.features import Logarithm
from scmle.preparation.strategies.features import Rarity
from scmle.preparation.strategies.features import Selection
from scmle.preparation.strategies.features import Transformation
from scmle.preparation.strategies.interface import CALIBRATION_FOLDS
from scmle.preparation.strategies.interface import Default
from scmle.preparation.strategies.interface import MAX_INTERACTION_FEATURES
from scmle.preparation.strategies.interface import MAX_ITERATIVE_FEATURES
from scmle.preparation.strategies.interface import MIN_IMBALANCE_RATIO
from scmle.preparation.strategies.interface import MIN_INTERACTION_FEATURES
from scmle.preparation.strategies.interface import MIN_MISSING_RATE
from scmle.preparation.strategies.interface import MIN_SELECTION_FEATURES
from scmle.preparation.strategies.interface import SKEW_THRESHOLD
from scmle.preparation.strategies.interface import Strategy
from scmle.preparation.strategies.interface import TARGET_SKEW_THRESHOLD
from scmle.preparation.strategies.rebalancing import Adasyn
from scmle.preparation.strategies.rebalancing import Borderline
from scmle.preparation.strategies.rebalancing import Classic
from scmle.preparation.strategies.rebalancing import Copula
from scmle.preparation.strategies.rebalancing import Jitter
from scmle.preparation.strategies.rebalancing import Oversampling
from scmle.preparation.strategies.rebalancing import Rebalancing
from scmle.preparation.strategies.rebalancing import Recalibration
from scmle.preparation.strategies.rebalancing import Resampling
from scmle.preparation.strategies.rebalancing import Smote
from scmle.preparation.strategies.rebalancing import Undersampling
from scmle.preparation.strategies.rebalancing import Weighting

logger = logging.getLogger(__name__)

__all__ = [
    "CALIBRATION_FOLDS",
    "MAX_INTERACTION_FEATURES",
    "MAX_ITERATIVE_FEATURES",
    "MIN_IMBALANCE_RATIO",
    "MIN_INTERACTION_FEATURES",
    "MIN_MISSING_RATE",
    "MIN_SELECTION_FEATURES",
    "SKEW_THRESHOLD",
    "TARGET_SKEW_THRESHOLD",
    "Adasyn",
    "Borderline",
    "Classic",
    "Construction",
    "Copula",
    "Default",
    "Encoding",
    "Features",
    "Imputation",
    "Indicators",
    "Interactions",
    "Iterative",
    "Jitter",
    "Logarithm",
    "Oversampling",
    "Rarity",
    "Rebalancing",
    "Recalibration",
    "Resampling",
    "Selection",
    "Smote",
    "Strategy",
    "Transformation",
    "Undersampling",
    "Weighting",
]
