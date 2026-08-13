from rag.evaluation.self_supervised import build_probes

PROSE = (
    "Revenue increased sharply across the data center segment this year. "
    "Gross margin expanded on favourable product mix and pricing. "
    "Operating expenses grew more slowly than revenue during the period."
)


def chunk(chunk_id: str, content: str = PROSE, document_id: str = "d1") -> tuple[str, str, str]:
    return (chunk_id, document_id, content)


def test_query_is_a_sentence_lifted_from_the_chunk() -> None:
    (probe,) = build_probes([chunk("c1")], count=1)

    assert probe.query in PROSE
    assert probe.source_chunk_id == "c1"
    assert probe.source_document_id == "d1"


def test_remainder_excludes_the_query_sentence() -> None:
    (probe,) = build_probes([chunk("c1")], count=1)

    assert probe.query not in probe.remainder
    assert probe.remainder


def test_single_sentence_chunks_are_skipped() -> None:
    """Probing them would leave nothing behind to retrieve on."""
    probes = build_probes([chunk("c1", "Only one sentence lives inside this chunk here.")], count=1)

    assert probes == []


def test_table_rows_and_fragments_are_skipped() -> None:
    numbers = "Total 1,234 5,678 9,012. 4,444 5,555 6,666 7,777 8,888 9,999 1,111."

    assert build_probes([chunk("c1", numbers)], count=1) == []


def test_sampling_is_reproducible_for_a_seed() -> None:
    chunks = [chunk(f"c{i}") for i in range(20)]

    first = build_probes(chunks, count=5, seed=7)
    second = build_probes(chunks, count=5, seed=7)

    assert [p.source_chunk_id for p in first] == [p.source_chunk_id for p in second]


def test_returns_at_most_the_requested_count() -> None:
    chunks = [chunk(f"c{i}") for i in range(20)]

    assert len(build_probes(chunks, count=5)) == 5


def test_each_chunk_is_probed_at_most_once() -> None:
    chunks = [chunk(f"c{i}") for i in range(10)]

    probes = build_probes(chunks, count=10)

    assert len({p.source_chunk_id for p in probes}) == len(probes)
