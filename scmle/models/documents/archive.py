"""Verified packages of a fitted document classifier."""

import logging

from scmle.models import packaging
from scmle.models.documents.estimator import Estimator
from scmle.models.documents.records import Package

logger = logging.getLogger(__name__)

# The package layout version save writes and load accepts.
MANIFEST = 1


class Archive(packaging.Archive, Estimator):
    """Saves and loads the fitted estimator as a verified package."""

    noun = "document"
    layout = MANIFEST
    record = Package
