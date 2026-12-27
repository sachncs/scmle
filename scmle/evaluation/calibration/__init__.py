"""Calibration tests, and the claim each structured task can support.

A probability is calibrated when, among the rows given probability `p`, a
share `p` turn out positive. Each task reduces its predictions to such
probabilities (or, for uplift, to effects) and tests them on held-out rows:

* ordinal (`labels.Labels.ordinal`): the cumulative probability
  `P(level <= k)` at every threshold `k`;
* multilabel (`labels.Labels.multilabel`): the probability of every label;
* survival (`hazard.Hazard`): the event-free probability at each horizon,
  against the Kaplan-Meier estimate within groups of similar predicted risk;
* ranking (`relevance.Relevance`): the NDCG gain of the scores' order over a
  random order, and the probability of relevance that an increasing
  logistic (Platt) map, learnt on other queries, gives each score;
* uplift (`treatment.Uplift`): the predicted effect against the treated-
  minus-control difference within groups of similar predicted effect,
  beside the Qini coefficient and the area under the uplift curve with
  bootstrap intervals.

Every test is the grouped chi-square of `verdict.Check`. The predictions
must come from a model that never saw the rows; in-sample predictions make
every test too lenient. A claim holds when no test rejects at
`verdict.LEVEL` after a Bonferroni split over its tests, and every interval
with a null value lies above it. A test that cannot run (too few rows,
events or arms) never supports a claim.
"""

import logging

logger = logging.getLogger(__name__)
