"""Identifiers, limits and settings of the leakage tests.

`CERTIFIED` holds the settings the skill test was certified with.
"""

import dataclasses
import importlib
import logging
import pkgutil

import numpy

from scmle.assurance.detectors import certificates
from scmle.assurance.detectors import hashing
from scmle.assurance.ledger import budget
from scmle.contracts import errors
from scmle.contracts import qualification

logger = logging.getLogger(__name__)

DETECTOR_ID = "f4-leakage-skill"


LEAK_DEFECTS = (
    "leak_copy",
    "leak_noisy_copy",
    "leak_threshold",
    "leak_missing_for_class",
)


TASKS = ("classification", "regression")


MAX_LEVELS = 50


EXPECTED_FISHER = 5.0


TARGET_BINS = 4


MIN_STRATUM_ROWS = 2


SKILL = "leakage.skill"


CONDITIONAL = "leakage.conditional"


MISSING = "leakage.missingness"


MIN_CLASSES = 2


BINARY_CLASSES = 2


Splits = list[tuple[numpy.ndarray, numpy.ndarray]]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """Pre-registered settings of the leakage tests.

    Attributes:
        skill: Highest skill (AUC or R^2) plausible for a legitimate
            single feature in this domain. Set by the charter; no default.
        ceiling: Cramer's V of missingness against the target
            above which missingness is suspect. Set by the charter.
        alpha: Level of the permutation tests.
        permutations: `B`; at least `budget.MIN_PERMUTATIONS` and at least
            `1 / alpha - 1`, so the level is reachable.
        folds: Cross-fitting folds.
        confidence: Level of the one-sided lower bound.
        bootstrap: Bootstrap draws for the lower bound.
        minimum: Fewer rows than this is reported as low power.
        max_leaf_nodes: Size of the small tree.
        min_samples_leaf: Smallest leaf of the small tree.
        strata: Leaves of the tree that defines strata.
        seed: Run seed for every random stream.
    """

    skill: float
    ceiling: float
    alpha: float = 0.05
    permutations: int = 199
    folds: int = 5
    confidence: float = 0.95
    bootstrap: int = 200
    minimum: int = 100
    max_leaf_nodes: int = 8
    min_samples_leaf: int = 5
    strata: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        """Validates the settings.

        Raises:
            ValueError: If a ceiling is outside (0, 1], `alpha` or
                `confidence` is outside (0, 1), `permutations` is too few
                to reach `alpha` (`permutations + 1 < 1 / alpha`), or a
                count is not an integer at or above its minimum.
        """
        for name in ("skill", "ceiling"):
            value = qualification.Field(name=name).finite(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise errors.InputError(f"{name} must be within (0, 1]")
        for name in ("alpha", "confidence"):
            value = qualification.Field(name=name).finite(getattr(self, name))
            if not 0.0 < value < 1.0:
                raise errors.InputError(f"{name} must be within (0, 1)")
        qualification.Field(name="permutations").count(
            self.permutations, minimum=budget.MIN_PERMUTATIONS
        )
        if self.permutations + 1 < 1.0 / self.alpha:
            raise errors.InputError(
                "permutations too few to reach alpha: need B + 1 >= 1 / alpha"
            )
        qualification.Field(name="folds").count(self.folds, minimum=2)
        qualification.Field(name="bootstrap").count(self.bootstrap, minimum=2)
        qualification.Field(name="minimum").count(self.minimum, minimum=1)
        qualification.Field(name="max_leaf_nodes").count(
            self.max_leaf_nodes, minimum=2
        )
        qualification.Field(name="min_samples_leaf").count(
            self.min_samples_leaf, minimum=1
        )
        qualification.Field(name="strata").count(self.strata, minimum=2)
        qualification.Field(name="seed").count(self.seed)

    def adjudicate(
        self,
        store: certificates.Store,
        task: str = "classification",
        classes: int = BINARY_CLASSES,
    ) -> certificates.Authority:
        """Decides whether the skill test may quarantine, from the certificates.

        Gating needs a current certificate whose every required leak type
        passed, and settings equal to the certified ones (`CERTIFIED`, any
        run seed). Only a binary classification target was certified; any
        other target is descriptive.

        Args:
            store: Certificates on file.
            task: `classification` or `regression`.
            classes: Classes of a classification target.

        Returns:
            `GATING` or `DESCRIPTIVE`.
        """
        if task != "classification" or classes != BINARY_CLASSES:
            return certificates.Authority.DESCRIPTIVE
        if dataclasses.replace(self, seed=CERTIFIED.seed) != CERTIFIED:
            logger.info("leakage settings differ from the certified ones")
            return certificates.Authority.DESCRIPTIVE
        digest = self.fingerprint()
        for defect in LEAK_DEFECTS:
            if store.status(DETECTOR_ID, digest, defect) is not (
                certificates.Authority.GATING
            ):
                logger.info("no gating certificate for %s", defect)
                return certificates.Authority.DESCRIPTIVE
        return certificates.Authority.GATING

    @classmethod
    def fingerprint(cls) -> str:
        """Hashes the leakage package's source, the key of its certificate.

        The modules are listed from the package folder, not read from
        `sys.modules`: the screen's certificate key (`trace.Trace.digest`)
        reaches this class and hashes the text of every module value its
        source names, and the text of `sys.modules` changes with what a
        process has imported.

        Returns:
            The code hash of the package and each of its modules, in name
            order, as computed by `hashing.Code`.
        """
        package = importlib.import_module(cls.__module__.rpartition(".")[0])
        names = sorted(
            found.name
            for found in pkgutil.iter_modules(
                package.__path__, f"{package.__name__}."
            )
        )
        modules = [importlib.import_module(name) for name in names]
        return hashing.Code(objects=(package, *modules)).digest()


CERTIFIED = Config(skill=0.95, ceiling=0.9)
