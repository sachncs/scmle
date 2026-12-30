"""Named, disjoint seed streams for the planted-defect studies.

docs/preregistration/README.md splits simulated evidence by seed stream:
the development stream is what smoke runs and tuning draw; the validation
stream `<module>.validation` is drawn only by the registered run. A seed is
the first 31 bits of SHA-256 over the stream's label and the cell (family,
index, ...), so two streams never share a seed by construction and adding a
cell never moves the seeds of another.
"""

import dataclasses
import enum
import hashlib
import logging

logger = logging.getLogger(__name__)

# Seeds are kept below 2^31 so every library that takes an int32 seed
# (scikit-learn's `random_state` included) accepts them.
BITS = 31


class Split(enum.StrEnum):
    """The split a stream belongs to.

    Simulated evidence has no acceptance split (docs/preregistration
    README, Splits).
    """

    DEVELOPMENT = "development"
    VALIDATION = "validation"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Stream:
    """One named seed stream.

    Attributes:
        module: The evidence module drawing it, such as "equity".
        split: Development or validation.
    """

    module: str
    split: Split = Split.DEVELOPMENT

    def __post_init__(self) -> None:
        """Refuses a module name that would blur the stream label.

        Raises:
            ValueError: If the module is empty or holds a dot or colon.
        """
        if not self.module or set(self.module) & {".", ":"}:
            raise ValueError("a stream's module is one non-empty name")

    @property
    def label(self) -> str:
        """The stream's name, `<module>.<split>`.

        Returns:
            For example `equity.development`.
        """
        return f"{self.module}.{self.split.value}"

    def seed(self, *cell: object) -> int:
        """The seed of one cell of the stream.

        Args:
            *cell: The cell's coordinates, such as the family name and the
                seed index.

        Returns:
            A 31-bit seed from SHA-256 of the label and the cell.
        """
        key = ":".join([self.label, *(str(part) for part in cell)])
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") >> (32 - BITS)

    @classmethod
    def development(cls, module: str) -> "Stream":
        """The development stream of a module.

        Args:
            module: The evidence module.

        Returns:
            `<module>.development`.
        """
        return cls(module=module, split=Split.DEVELOPMENT)

    @classmethod
    def validation(cls, module: str) -> "Stream":
        """The validation stream of a module, for the registered run only.

        Args:
            module: The evidence module.

        Returns:
            `<module>.validation`.
        """
        logger.info("validation stream %s.validation opened", module)
        return cls(module=module, split=Split.VALIDATION)
