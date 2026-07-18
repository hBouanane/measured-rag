"""Separator-aware text splitting shared by the chunking strategies."""

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def split_text(
    text: str, max_chars: int, separators: tuple[str, ...] = DEFAULT_SEPARATORS
) -> list[str]:
    """Split into pieces of at most ``max_chars``, breaking at the coarsest separator that fits."""
    # TODO(you): recurse over separators coarsest-first, greedily re-pack pieces up to max_chars,
    # hard-split if no separator fits, strip and drop blanks — see LEARNING_PATH.md
    raise NotImplementedError
