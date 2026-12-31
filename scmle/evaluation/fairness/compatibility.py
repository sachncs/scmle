"""C0: the AIF360 surface the fairness audits rely on, and its pinned gaps."""

from collections.abc import Mapping
import importlib.util
import inspect
import logging
import math
from typing import ClassVar

import numpy
from scipy import optimize

from scmle.contracts import errors
from scmle.evaluation import diagnostics
from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import probe
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Compatibility(audit.Audit):
    """C0: the AIF360 surface the audits rely on, and its pinned gaps.

    Catalogue C0 [39]: every AIF360 metric method the fairness probes call
    is run once on the evaluation rows; the statistic is the share that
    returned a finite value, and anything short of all fails, so an
    upstream change that breaks a metric surfaces here before it turns an
    audit unassessable. The algorithms known broken or unavailable on this
    platform (ml_testing.md section 4.1, decision L3) are listed with
    their pinned reasons; a pin whose cause has gone (its module now
    imports, or SciPy's L-BFGS-B takes `disp` again) is listed under
    `recheck`, so a fix upstream is seen. Threshold: `surface` = 1.0
    (floor, exact): every metric must run.
    """

    name = "fairness_compatibility"
    ids = ("C0",)
    citations = ("[39]",)
    cost = verdict.Cost.OPTIN
    tasks = diagnostics.CLASSIFICATION
    surface: ClassVar[float] = 1.0
    methods: ClassVar[tuple[str, ...]] = (
        "statistical_parity_difference",
        "disparate_impact",
        "equal_opportunity_difference",
        "equalized_odds_difference",
        "average_odds_difference",
        "average_abs_odds_difference",
        "generalized_equalized_odds_difference",
        "false_positive_rate_difference",
        "false_negative_rate_difference",
        "false_discovery_rate_difference",
        "false_omission_rate_difference",
        "error_rate_difference",
        "theil_index",
        "between_all_groups_theil_index",
        "smoothed_empirical_differential_fairness",
        "differential_fairness_bias_amplification",
    )
    pinned: ClassVar[Mapping[str, tuple[str, str]]] = {
        "LFR": ("scipy", "SciPy's fmin_l_bfgs_b no longer takes disp"),
        "PrejudiceRemover": ("", "it runs a bare python subprocess"),
        "MetaFairClassifier": ("", "fragile upstream"),
        "AdversarialDebiasing": ("tensorflow", "needs tensorflow"),
        "OptimPreproc": ("cvxpy", "needs cvxpy"),
        "ot_distance": ("ot", "needs POT"),
    }

    def assess(self, inputs: diagnostics.Input) -> verdict.Verdict:
        """Runs every metric once and reads the pins.

        Args:
            inputs: The fitted classifier and evaluation data.

        Returns:
            Pass when every metric returns a finite value, else fail.
        """
        try:
            panel = dataset.Panel.build(inputs)
        except errors.InputError as error:
            # handled: an unassessable verdict that carries the reason
            return self.refuse(str(error))
        bridge, item = panel.pairs()[0]
        metric = bridge.metric(item)
        failed = []
        for method in self.methods:
            with numpy.errstate(divide="ignore", invalid="ignore"):
                try:
                    value = float(getattr(metric, method)())
                except (
                    ArithmeticError,
                    LookupError,
                    TypeError,
                    ValueError,
                ) as error:
                    logger.warning(
                        "aif360 %s raised %s", method, type(error).__name__
                    )
                    value = math.nan
            if not math.isfinite(value):
                failed.append(method)
        share = 1 - len(failed) / len(self.methods)
        detail = {
            "failed": ",".join(failed),
            "pinned": {
                name: reason for name, (module, reason) in self.pinned.items()
            },
            "recheck": ",".join(self.recheck()),
        }
        exact = probe.Interval(estimate=share, low=share, high=share)
        threshold = verdict.Floor(name="surface", value=self.surface)
        return self.decide(exact, threshold, detail)

    def recheck(self) -> list[str]:
        """The pins whose cause has gone.

        Returns:
            Names of pinned algorithms to check again.
        """
        found = []
        for name, (module, reason) in self.pinned.items():
            if module == "scipy":
                takes = (
                    "disp"
                    in inspect.signature(optimize.fmin_l_bfgs_b).parameters
                )
                if takes:
                    found.append(name)
            elif module and importlib.util.find_spec(module) is not None:
                found.append(name)
            logger.debug("pin %s: %s", name, reason)
        return found
