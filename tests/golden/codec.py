"""Which observed objects the golden converters may serialise with `encode`.

scmle records serialise themselves with a no-argument `encode`. The same
name also belongs to `str.encode` (reached through a class that subclasses
`str`) and to methods that encode data passed to them, such as a fitted
transformer's `encode(frame, inputs)`. Those are not serialisers, so the
converters ask `Codec.encodes` before calling it.
"""

import inspect
import logging

logger = logging.getLogger(__name__)


class Codec:
    """The test for a record's own serialiser."""

    OPTIONAL = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

    @classmethod
    def encodes(cls, value):
        """Whether `value` is an instance whose `encode` needs no argument.

        Args:
            value: Any observed object.

        Returns:
            True when `value` is neither a class nor text and its `encode`
            is callable with no argument, so it serialises the object
            itself.
        """
        method = getattr(value, "encode", None)
        if isinstance(value, type | str) or not callable(method):
            return False
        try:
            parameters = inspect.signature(method).parameters.values()
        except (TypeError, ValueError):
            logger.debug("no signature for %s.encode", type(value).__name__)
            return False
        return all(
            parameter.default is not parameter.empty
            or parameter.kind in cls.OPTIONAL
            for parameter in parameters
        )
