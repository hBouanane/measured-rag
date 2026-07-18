"""Split a filing's plain text into its Item sections."""

import re
from dataclasses import dataclass

_HEADING = re.compile(
    r"^[ \t]*item[ \t]+(\d{1,2}[a-c]?)\.?[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE
)
_MIN_SECTION_CHARS = 200


@dataclass(frozen=True, slots=True)
class Section:
    item: str
    title: str
    text: str


def split_sections(text: str) -> list[Section]:
    # TODO(you): pair each _real_headings match with the next one's start (or end of text), slice
    # the body between them, and keep only bodies of at least _MIN_SECTION_CHARS — see
    # LEARNING_PATH.md
    raise NotImplementedError


def _real_headings(text: str) -> list[re.Match[str]]:
    """An item number usually appears twice (table of contents + body); the body
    occurrence is the one with the most content before the next heading."""
    # TODO(you): for duplicate item numbers keep the match with the largest span until the next
    # candidate heading, then return the winners sorted by position — see LEARNING_PATH.md
    raise NotImplementedError
