"""Document data contracts and dependency-light ingestion.

This module deliberately keeps parsing small and explicit. UTF-8 text
and Markdown are supported by the standard library. PDF support is an
optional injected reader so the core package never imports a document parser
implicitly or silently changes its dependency surface.
"""

import logging

from scmle.data.modalities.document.dataset import Dataset
from scmle.data.modalities.document.elements import Citation
from scmle.data.modalities.document.elements import DependencyError
from scmle.data.modalities.document.elements import DocumentError
from scmle.data.modalities.document.elements import Element
from scmle.data.modalities.document.elements import Format
from scmle.data.modalities.document.elements import Layout
from scmle.data.modalities.document.elements import Profile
from scmle.data.modalities.document.elements import SENSITIVE_PATTERNS
from scmle.data.modalities.document.elements import Span
from scmle.data.modalities.document.reader import Extractor
from scmle.data.modalities.document.reader import Paginator
from scmle.data.modalities.document.reader import Reader
from scmle.data.modalities.document.reader import Source
from scmle.data.modalities.document.report import Curation
from scmle.data.modalities.document.review import Review
from scmle.data.modalities.document.sample import Sample
from scmle.data.modalities.document.sample import Split
from scmle.data.modalities.document.text import ASCII_LETTER_MIN_SHARE
from scmle.data.modalities.document.text import DEVANAGARI_MIN_SHARE
from scmle.data.modalities.document.text import Text

logger = logging.getLogger(__name__)

__all__ = [
    "ASCII_LETTER_MIN_SHARE",
    "DEVANAGARI_MIN_SHARE",
    "SENSITIVE_PATTERNS",
    "Citation",
    "Curation",
    "Dataset",
    "DependencyError",
    "DocumentError",
    "Element",
    "Extractor",
    "Format",
    "Layout",
    "Paginator",
    "Profile",
    "Reader",
    "Review",
    "Sample",
    "Source",
    "Span",
    "Split",
    "Text",
]
