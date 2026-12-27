"""Language detection, sensitive-value counts and page and section spans."""

import dataclasses
import logging
import re

from scmle.data.modalities.document.elements import SENSITIVE_PATTERNS
from scmle.data.modalities.document.elements import Span

logger = logging.getLogger(__name__)

DEVANAGARI_MIN_SHARE = 0.25
ASCII_LETTER_MIN_SHARE = 0.60


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Text:
    """Document text read for its language, sensitive values and spans.

    Attributes:
        content: The text; may be empty. Form feeds separate pages.
    """

    content: str

    def language(self) -> str:
        """Returns a conservative language code using Unicode script ratios.

        Returns:
            ``hi`` if at least 25% of the letters are Devanagari, else ``en``
            if at least 60% are ASCII, else ``unknown`` (also when there are
            no letters).
        """
        letters = [
            character for character in self.content if character.isalpha()
        ]
        if not letters:
            return "unknown"
        devanagari = sum(
            "\u0900" <= character <= "\u097f" for character in letters
        )
        basic = sum(character.isascii() for character in letters)
        if devanagari / len(letters) >= DEVANAGARI_MIN_SHARE:
            return "hi"
        if basic / len(letters) >= ASCII_LETTER_MIN_SHARE:
            return "en"
        return "unknown"

    def pii(self) -> dict[str, int]:
        """Counts supported sensitive-value patterns without returning values.

        Returns:
            A dict from pattern name (`email`, `phone`, `ssn`) to the number
            of matches in the content, sorted by name. Patterns with no match
            are omitted.
        """
        return {
            name: len(pattern.findall(self.content))
            for name, pattern in sorted(SENSITIVE_PATTERNS.items())
            if pattern.search(self.content) is not None
        }

    def spans(self) -> tuple[Span, ...]:
        """Builds page and Markdown-heading spans from character offsets.

        Returns:
            Page spans for every non-empty page, followed by section spans
            for each Markdown heading (levels 1 to 6). A section runs from
            its heading to the next heading or the end, and carries the page
            number of its heading.
        """
        spans: list[Span] = []
        starts = [0]
        ends: list[int] = []
        for match in re.finditer("\f", self.content):
            ends.append(match.start())
            starts.append(match.end())
        ends.append(len(self.content))
        for number, (start, end) in enumerate(
            zip(starts, ends, strict=True), start=1
        ):
            if end > start:
                spans.append(
                    Span(
                        kind="page",
                        start=start,
                        end=end,
                        label=f"page {number}",
                        page_number=number,
                    )
                )

        headings = list(
            re.finditer(
                r"(?m)(?:^|(?<=\f))[^\S\f\n]{0,3}#{1,6}[^\S\f\n]+([^\f\n]+?)\s*(?=\f|$)",
                self.content,
            )
        )
        for index, heading in enumerate(headings):
            end = (
                headings[index + 1].start()
                if index + 1 < len(headings)
                else len(self.content)
            )
            spans.append(
                Span(
                    kind="section",
                    start=heading.start(),
                    end=end,
                    label=heading.group(1).strip(),
                    page_number=self.content.count("\f", 0, heading.start())
                    + 1,
                )
            )
        logger.debug(
            "segmented %d characters into %d spans",
            len(self.content),
            len(spans),
        )
        return tuple(spans)
