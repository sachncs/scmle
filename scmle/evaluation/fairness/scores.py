"""Score-based group gaps: AIF360's generalized rates from probabilities.

`Generalized` (C6) holds AIF360's generalized equalized odds difference to
the parity bar, and `Missed` the generalized false negative rate gap that
`mitigation.Calibrated` (CM11) equalizes. Both read the favourable
class's predicted probability, so a model without `predict_proba` is
refused by name.
"""

import logging

from scmle.evaluation.fairness import audit
from scmle.evaluation.fairness import dataset
from scmle.evaluation.holistic import verdict

logger = logging.getLogger(__name__)


class Generalized(audit.Odds):
    """C6: generalized (score-based) equalized odds difference.

    Catalogue C6 [44]: the AIF360 `generalized_equalized_odds_difference`,
    max(|generalized FPR gap|, |generalized TPR gap|) from the predicted
    probability of the favourable class. Unassessable for a model without
    probabilities. Threshold: `parity` (ceiling), as C4.
    """

    name = "fairness_generalized"
    ids = ("C6",)
    citations = ("[44]",)
    cost = verdict.Cost.OPTIN

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """Generalized EqOddsD of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The generalized equalized odds difference.
        """
        return float(
            bridge.metric(attribute).generalized_equalized_odds_difference()
        )

    def prepare(self, panel: dataset.Panel) -> verdict.Verdict | None:
        """Refuses a model without probabilities.

        Args:
            panel: The panel.

        Returns:
            Unassessable without scores, else None.
        """
        if panel.bridges[0].scored:
            return None
        return self.refuse(
            "the model has no predict_proba; generalized rates need scores"
        )

    def report(
        self, panel: dataset.Panel
    ) -> dict[str, float | int | bool | str]:
        """No signed odds for the generalized rates.

        Args:
            panel: The panel on all rows.

        Returns:
            An empty mapping.
        """
        del panel
        return {}


class Missed(Generalized):
    """The generalized false negative rate gap, the cost CM11 equalizes.

    |AIF360 `difference(generalized_false_negative_rate)`| from the
    favourable class's scores; the other rules are `Generalized`'s
    (`parity`, ceiling). It declares no ids: it is the target of
    `mitigation.Calibrated`, not a test of its own.
    """

    name = "mitigation_missed"

    def measure(
        self, bridge: dataset.Bridge, attribute: dataset.Attribute
    ) -> float:
        """|Generalized FNR gap| of one comparison.

        Args:
            bridge: One binary task.
            attribute: The attribute.

        Returns:
            The absolute difference.
        """
        metric = bridge.metric(attribute)
        gap = metric.difference(metric.generalized_false_negative_rate)
        return abs(float(gap))
