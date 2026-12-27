"""Hypothesis ledger and error-budget accounting.

Threat model: the analyst is adaptive (each hypothesis, claim or reuse query
may depend on every answer the ledger gave before) but reaches the data only
through the ledger API: registration and testing on the exploration set, the
single opening of the confirmation set and the reuse session answered on it.
Within that model the ledger freezes each candidate and its test before its
evidence opens, records which data each candidate has seen, refuses
promotion evidence from seen data, refuses and records a second opening of
the confirmation set, and keeps the exploration budget across truncated
ledgers and new run directories (`ledger.Anchor`). It cannot see an analyst
who reads the data around the API; that is assumed, not shown (a hash chain
proves order and content, not the absence of a peek).
"""

import logging

logger = logging.getLogger(__name__)
