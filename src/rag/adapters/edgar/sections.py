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
    headings = _real_headings(text)
    sections: list[Section] = []
    for current, following in zip(headings, [*headings[1:], None], strict=False):
        end = following.start() if following else len(text)
        body = text[current.end() : end].strip()
        if len(body) < _MIN_SECTION_CHARS:
            continue
        sections.append(
            Section(
                item=current.group(1).upper(),
                title=current.group(2).strip().rstrip("."),
                text=body,
            )
        )
    return sections


def _real_headings(text: str) -> list[re.Match[str]]:
    """An item number usually appears twice (table of contents + body); the body
    occurrence is the one with the most content before the next heading."""
    candidates = list(_HEADING.finditer(text))
    best: dict[str, tuple[int, re.Match[str]]] = {}
    for match, following in zip(candidates, [*candidates[1:], None], strict=False):
        end = following.start() if following else len(text)
        span = end - match.end()
        item = match.group(1).upper()
        if item not in best or span > best[item][0]:
            best[item] = (span, match)
    return sorted((match for _, match in best.values()), key=lambda match: match.start())
