"""Video data contracts with explicit, caller-owned probing."""

import logging

from scmle.data.modalities.video.dataset import Dataset
from scmle.data.modalities.video.evidence import Chronology
from scmle.data.modalities.video.evidence import Features
from scmle.data.modalities.video.evidence import Split
from scmle.data.modalities.video.sample import Decoder
from scmle.data.modalities.video.sample import Metadata
from scmle.data.modalities.video.sample import Profile
from scmle.data.modalities.video.sample import Sample
from scmle.data.modalities.video.sample import SHA256_HEX_LENGTH
from scmle.data.modalities.video.sample import TemporalError
from scmle.data.modalities.video.sample import VideoError

logger = logging.getLogger(__name__)

__all__ = [
    "SHA256_HEX_LENGTH",
    "Chronology",
    "Dataset",
    "Decoder",
    "Features",
    "Metadata",
    "Profile",
    "Sample",
    "Split",
    "TemporalError",
    "VideoError",
]
