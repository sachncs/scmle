"""Sentence embeddings. Runs only inside the worker process.

Importing this module needs `sentence-transformers` (and PyTorch), so nothing
outside `worker` loads it. A string is embedded once per worker: results are
kept in a bounded cache, so repeated and unseen-before strings are the only
ones that cost a forward pass.
"""

import collections
import importlib
import logging
from typing import Any
from typing import ClassVar

import numpy

logger = logging.getLogger(__name__)

CACHE_STRINGS = 200_000
BATCH = 64


class Embedder:
    """A loaded sentence-embedding model with a string cache.

    Attributes:
        name: Model identifier.
        model: The loaded model.
        cache: Embedding per string, least recently used first.
        models: The embedders this worker has loaded, by model identifier.
    """

    models: ClassVar[dict[str, "Embedder"]] = {}

    def __init__(self, name: str) -> None:
        """Loads the model on the CPU.

        Importing `sentence_transformers` raises ImportError if the package
        is not installed.

        Args:
            name: Model identifier passed to `SentenceTransformer`.
        """
        module = importlib.import_module("sentence_transformers")
        self.name = name
        self.model = module.SentenceTransformer(name, device="cpu")
        self.cache: collections.OrderedDict[str, numpy.ndarray] = (
            collections.OrderedDict()
        )

    @classmethod
    def shared(cls, name: str) -> "Embedder":
        """The embedder of the model called `name`, loaded on first use.

        Args:
            name: Model identifier.

        Returns:
            The one embedder this worker keeps for `name`.
        """
        if name not in cls.models:
            logger.info("loading sentence-embedding model %s", name)
            cls.models[name] = cls(name)
        return cls.models[name]

    @staticmethod
    def available() -> bool:
        """Whether the embedding library can be imported here.

        Returns:
            True if `sentence_transformers` can be imported, else False.
        """
        try:
            importlib.import_module("sentence_transformers")
        except ImportError:
            # handled: optional sentence_transformers absent reported as False
            return False
        return True

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Which models are loaded and how many strings each has cached.

        Returns:
            Mapping from model identifier to its number of cached strings.
        """
        return {name: len(model.cache) for name, model in cls.models.items()}

    def embed(self, texts: list[str]) -> tuple[numpy.ndarray, int]:
        """Embeds texts, encoding only those not seen before.

        Args:
            texts: Strings to embed; duplicates are encoded once.

        Returns:
            A float32 matrix, one row per text in the given order, and how many
            texts had to be encoded (the rest came from the cache).
        """
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            vectors = self.model.encode(
                missing, batch_size=BATCH, show_progress_bar=False
            )
            for text, vector in zip(missing, vectors, strict=True):
                self.cache[text] = numpy.asarray(vector, dtype=numpy.float32)
        for text in texts:
            self.cache.move_to_end(text)
        while len(self.cache) > CACHE_STRINGS:
            self.cache.popitem(last=False)
        return numpy.vstack([self.cache[t] for t in texts]), len(missing)
