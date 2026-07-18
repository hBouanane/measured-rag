"""Separator-aware text splitting shared by the chunking strategies."""

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def split_text(
    text: str, max_chars: int, separators: tuple[str, ...] = DEFAULT_SEPARATORS
) -> list[str]:
    """Split into pieces of at most ``max_chars``, breaking at the coarsest separator that fits."""
    pieces = [piece for piece in _split(text, max_chars, separators) if piece.strip()]
    return [piece.strip() for piece in pieces]


def _split(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    if not separators:
        return _hard_split(text, max_chars)

    separator, *finer = separators
    if separator not in text:
        return _split(text, max_chars, tuple(finer))

    fitting: list[str] = []
    for part in _split_keeping_separator(text, separator):
        if len(part) <= max_chars:
            fitting.append(part)
        else:
            fitting.extend(_split(part, max_chars, tuple(finer)))
    return _pack(fitting, max_chars)


def _split_keeping_separator(text: str, separator: str) -> list[str]:
    parts = text.split(separator)
    return [part + separator for part in parts[:-1]] + [parts[-1]]


def _pack(pieces: list[str], max_chars: int) -> list[str]:
    """Greedily merge adjacent pieces so chunks stay close to ``max_chars``."""
    packed: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > max_chars:
            packed.append(current)
            current = piece
        else:
            current += piece
    if current:
        packed.append(current)
    return packed


def _hard_split(text: str, max_chars: int) -> list[str]:
    return [text[start : start + max_chars] for start in range(0, len(text), max_chars)]
