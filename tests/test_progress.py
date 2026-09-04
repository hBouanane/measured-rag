from rag.observability import Progress


def collect() -> tuple[list[str], object]:
    lines: list[str] = []
    return lines, lines.append


def test_reports_the_first_step_immediately() -> None:
    """A long job must show life at once, not after the first interval elapses."""
    lines, sink = collect()
    progress = Progress("scoring", total=100, every_seconds=999, write=sink)

    progress.advance()

    assert lines and "1/100" in lines[0]


def test_throttles_intermediate_steps() -> None:
    lines, sink = collect()
    progress = Progress("scoring", total=100, every_seconds=999, write=sink)

    for _ in range(50):
        progress.advance()

    assert len(lines) == 1


def test_always_reports_the_final_step() -> None:
    lines, sink = collect()
    progress = Progress("scoring", total=3, every_seconds=999, write=sink)

    for _ in range(3):
        progress.advance()

    assert "3/3" in lines[-1]


def test_line_carries_label_percentage_and_a_bar() -> None:
    lines, sink = collect()
    progress = Progress("indexing", total=4, every_seconds=0, write=sink)

    progress.advance()

    assert "indexing" in lines[0]
    assert "25%" in lines[0]
    assert "█" in lines[0] or "#" in lines[0]


def test_zero_total_does_not_divide_by_zero() -> None:
    lines, sink = collect()
    progress = Progress("empty", total=0, every_seconds=0, write=sink)

    progress.advance()

    assert lines


def test_advancing_past_the_total_is_clamped() -> None:
    lines, sink = collect()
    progress = Progress("scoring", total=2, every_seconds=0, write=sink)

    for _ in range(5):
        progress.advance()

    assert "100%" in lines[-1]
