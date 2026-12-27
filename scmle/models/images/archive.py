"""Verified packages of a fitted image classifier."""

import logging

from scmle.models import packaging
from scmle.models.images.estimator import Estimator
from scmle.models.images.records import Package

logger = logging.getLogger(__name__)

# The package layout version save writes and load accepts; version 2 writes
# the configuration with its single-word keys (`size`).
MANIFEST = 2


class Archive(packaging.Archive, Estimator):
    """Saves and loads the fitted estimator as a verified package."""

    noun = "image"
    layout = MANIFEST
    record = Package
