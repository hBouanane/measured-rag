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


def test_headings_and_page_numbers_are_not_probed() -> None:
    """Extracted filings carry table-of-contents debris; a query made from it
    asks for a page number rather than for information."""
    mixed = (
        "Financial Statements and Supplementary Data\n\n46\n\nITEM 7A. "
        "The company repurchased shares worth two billion dollars during the year. "
        "Operating cash flow rose to eleven billion dollars over the same period."
    )

    many = [chunk(f"c{i}", mixed) for i in range(40)]

    probes = build_probes(many, count=40, seed=3)

    assert len(probes) == 40
    assert all("\n" not in p.query for p in probes)


def test_prose_spanning_one_line_is_still_probed() -> None:
    prose = (
        "The company repurchased shares worth two billion dollars during the year. "
        "Operating cash flow rose to eleven billion dollars over the same period."
    )

    probes = build_probes([chunk("c1", prose)], count=1)

    assert probes and "\n" not in probes[0].query


def test_sampling_is_reproducible_for_a_seed() -> None:
    chunks = [chunk(f"c{i}") for i in range(20)]

    first = build_probes(chunks, count=5, seed=7)
    second = build_probes(chunks, count=5, seed=7)

    assert [p.source_chunk_id for p in first] == [p.source_chunk_id for p in second]


def test_returns_at_most_the_requested_count() -> None:
    chunks = [chunk(f"c{i}") for i in range(20)]

    assert len(build_probes(chunks, count=5)) == 5


BOILERPLATE = (
    "A control system can provide only reasonable, not absolute, assurance. "
    "Acme reported segment revenue of four hundred million dollars this year."
)
SAME_BOILERPLATE_ELSEWHERE = (
    "A control system can provide only reasonable, not absolute, assurance. "
    "Globex closed two manufacturing plants in the eastern region this year."
)


def test_sentences_repeated_across_documents_are_not_probed() -> None:
    """Boilerplate identical in every filing cannot identify the filing it came from,
    so probing it measures the benchmark's own artifact rather than retrieval."""
    chunks = [
        ("c1", "acme", BOILERPLATE),
        ("c2", "globex", SAME_BOILERPLATE_ELSEWHERE),
    ]

    probes = build_probes(chunks, count=2, seed=1)

    shared = "A control system can provide only reasonable, not absolute, assurance."
    assert all(p.query != shared for p in probes)


def test_distinctive_sentences_are_still_probed() -> None:
    chunks = [
        ("c1", "acme", BOILERPLATE),
        ("c2", "globex", SAME_BOILERPLATE_ELSEWHERE),
    ]

    probes = build_probes(chunks, count=2, seed=1)

    assert probes
    assert all("Acme" in p.query or "Globex" in p.query for p in probes)


def test_repetition_within_one_document_is_still_distinctive() -> None:
    """A sentence repeated across a company's own filings still identifies that company."""
    chunks = [
        ("c1", "acme", BOILERPLATE),
        ("c2", "acme", BOILERPLATE),
    ]

    probes = build_probes(chunks, count=2, seed=1)

    assert probes


def test_each_chunk_is_probed_at_most_once() -> None:
    chunks = [chunk(f"c{i}") for i in range(10)]

    probes = build_probes(chunks, count=10)

    assert len({p.source_chunk_id for p in probes}) == len(probes)
