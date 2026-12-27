"""Dataset identity, feature plan and profile contracts.

`findings` holds data-quality findings, `provenance` the identity of a
dataset and `profiles` its feature plan, profile, curation and datasheet.
"""

import logging

from scmle.contracts.data.findings import Disposition
from scmle.contracts.data.findings import Finding
from scmle.contracts.data.findings import Observation
from scmle.contracts.data.findings import Severity
from scmle.contracts.data.profiles import Blueprint
from scmle.contracts.data.profiles import CARDINALITY
from scmle.contracts.data.profiles import Curation
from scmle.contracts.data.profiles import Datasheet
from scmle.contracts.data.profiles import Portrait
from scmle.contracts.data.profiles import Preprocessing
from scmle.contracts.data.provenance import Ancestry
from scmle.contracts.data.provenance import Confidentiality
from scmle.contracts.data.provenance import Manifest
from scmle.contracts.data.provenance import Origin
from scmle.contracts.data.provenance import Passport

logger = logging.getLogger(__name__)

__all__ = [
    "CARDINALITY",
    "Ancestry",
    "Blueprint",
    "Confidentiality",
    "Curation",
    "Datasheet",
    "Disposition",
    "Finding",
    "Manifest",
    "Observation",
    "Origin",
    "Passport",
    "Portrait",
    "Preprocessing",
    "Severity",
]
