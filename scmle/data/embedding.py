"""Text columns as sentence embeddings, computed in the PyTorch worker.

The model's vectors place texts with similar meaning close together, so a
classifier can generalise to wording it never saw in training, which TF-IDF
terms cannot. The framework process never imports PyTorch: unique strings go
to the worker, which keeps a cache. If the embedding model cannot be used
(library missing, no network for the first download), the transformer falls
back to TF-IDF and says so in the log.
"""

import logging
from typing import Any
from typing import Self

import numpy
from sklearn import base

from scmle.data import transformers
from scmle.runtime import worker

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FALLBACK_TERMS = 200


class Remote:
    """Sentence embeddings computed in the PyTorch worker, which caches them.

    Attributes:
        model: Embedding model identifier.
        width: Number of embedding dimensions, set by `probe`.
        encoded: Strings the worker had to encode on the latest call.
    """

    def __init__(self, model: str) -> None:
        """Stores the model name.

        Args:
            model: Embedding model identifier.
        """
        self.model = model
        self.width = 0
        self.encoded = 0

    def transform(self, strings: list[str]) -> numpy.ndarray:
        """Embeds unique strings in the worker and maps them back to rows.

        Sets `encoded` to the number of strings the worker had to encode
        (the rest came from its cache).

        Args:
            strings: The texts to embed, one per row; duplicates are sent to
                the worker once.

        Returns:
            A matrix with one embedding row per input string, in input order.
        """
        unique = list(dict.fromkeys(strings))
        matrix, encoded = worker.Client.shared().request(
            "embed", (self.model, unique)
        )
        self.encoded = int(encoded)
        position = {text: index for index, text in enumerate(unique)}
        return numpy.asarray(matrix)[[position[t] for t in strings]]

    def probe(self, strings: list[str]) -> Self:
        """Embeds a few strings to learn the width and check the model works.

        Args:
            strings: The probe texts.

        Returns:
            This encoder, with `width` set.
        """
        self.width = int(self.transform(strings).shape[1])
        return self

    def get_feature_names_out(self) -> numpy.ndarray:
        """Names of the embedding dimensions.

        Returns:
            `embedding_<i>` for each embedding dimension.
        """
        return numpy.array([f"embedding_{i}" for i in range(self.width)])


class Embedder(base.TransformerMixin, base.BaseEstimator):  # type: ignore[misc]  # scikit-learn ships no type information, so its base classes are Any
    """Embeds a text column with a sentence-embedding model.

    Attributes:
        model: Embedding model identifier.
        fallback_terms: TF-IDF vocabulary size if embeddings are unavailable.
        mode_: `embedding` or `tfidf` after fitting.
        width_: Number of output columns in `embedding` mode.
        encoder_: The `Remote` embeddings, or the TF-IDF vectorizer when
            `mode_` is `tfidf`.
    """

    def __init__(
        self, model: str = DEFAULT_MODEL, fallback_terms: int = FALLBACK_TERMS
    ) -> None:
        """Stores the model name and fallback vocabulary size.

        Args:
            model: Embedding model identifier.
            fallback_terms: TF-IDF vocabulary size used if embeddings are
                unavailable.
        """
        self.model = model
        self.fallback_terms = fallback_terms

    @staticmethod
    def flatten(texts: Any) -> list[str]:
        """Converts a column, frame or array to one string per element.

        Args:
            texts: A column, frame or array of texts; it is flattened in
                row-major order.

        Returns:
            One string per element, in flattened order.
        """
        return [str(v) for v in numpy.asarray(texts, dtype=object).ravel()]

    @property
    def encoded_(self) -> int:
        """Strings the worker had to encode on the latest call.

        Returns:
            The count of the `Remote` encoder.

        Raises:
            AttributeError: In `tfidf` mode, which has no such count.
        """
        encoder = self.encoder_
        if not isinstance(encoder, Remote):
            raise AttributeError("the TF-IDF vectorizer counts no encodings")
        return int(encoder.encoded)

    def fit(self, texts: Any, target: Any = None) -> Self:  # noqa: ARG002 -- scikit-learn fit signature
        """Checks the model works; otherwise falls back to TF-IDF.

        Any failure of the worker while embedding up to two probe strings
        is logged as a warning and switches to a TF-IDF vectorizer fitted on
        all the texts.

        Args:
            texts: The training texts.
            target: Ignored; present for scikit-learn compatibility.

        Returns:
            The fitted transformer.
        """
        strings = self.flatten(texts)
        try:
            remote = Remote(self.model).probe(strings[:2] or [""])
        except Exception as error:  # noqa: BLE001 -- the embedding worker reports many kinds of failure
            logger.warning(
                "embedding model '%s' is unavailable (%s); falling back to "
                "TF-IDF terms",
                self.model,
                error,
            )
            self.mode_ = "tfidf"
            self.encoder_ = transformers.Vectorizer(
                max_terms=self.fallback_terms
            ).fit(strings)
            return self
        self.mode_ = "embedding"
        self.width_ = remote.width
        self.encoder_ = remote
        return self

    def transform(self, texts: Any) -> Any:
        """Embeds the texts, or computes TF-IDF terms in fallback mode.

        Args:
            texts: The texts to transform.

        Returns:
            A dense embedding matrix with `width_` columns, or the sparse
            TF-IDF matrix in fallback mode; one row per text.
        """
        return self.encoder_.transform(self.flatten(texts))

    def get_feature_names_out(
        self,
        input_features: Any = None,  # noqa: ARG002 -- scikit-learn get_feature_names_out signature
    ) -> numpy.ndarray:
        """Names of the output columns.

        Args:
            input_features: Ignored; the names do not depend on the input.

        Returns:
            `embedding_<i>` for each embedding dimension, or the TF-IDF terms
            in fallback mode.
        """
        return self.encoder_.get_feature_names_out()
