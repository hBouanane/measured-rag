from rag.adapters.chunking.parent_child import ParentChildChunker
from rag.adapters.chunking.recursive import RecursiveChunker
from rag.domain.models import Document

PARAGRAPHS = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
DOCUMENT = Document(id="doc-1", content=PARAGRAPHS, metadata={"company": "ACME"})


def test_short_document_yields_one_chunk() -> None:
    chunks = RecursiveChunker(max_chars=1000).chunk(Document(id="d", content="tiny text"))

    assert len(chunks) == 1
    assert chunks[0].content == "tiny text"
    assert chunks[0].parent_id is None


def test_chunks_respect_max_chars() -> None:
    chunks = RecursiveChunker(max_chars=300).chunk(DOCUMENT)

    assert len(chunks) > 1
    assert all(len(c.content) <= 300 for c in chunks)


def test_chunks_break_at_paragraph_boundaries() -> None:
    chunks = RecursiveChunker(max_chars=600).chunk(DOCUMENT)

    assert all(c.content.startswith("Paragraph") for c in chunks)


def test_chunk_ids_are_stable_and_ordered() -> None:
    chunks = RecursiveChunker(max_chars=300).chunk(DOCUMENT)

    assert [c.id for c in chunks] == [f"doc-1:{i}" for i in range(len(chunks))]
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_inherit_document_metadata() -> None:
    chunks = RecursiveChunker(max_chars=300).chunk(DOCUMENT)

    assert all(c.metadata["company"] == "ACME" for c in chunks)


def test_no_content_is_lost() -> None:
    chunks = RecursiveChunker(max_chars=300).chunk(DOCUMENT)

    assert "".join(c.content for c in chunks).replace(" ", "") == PARAGRAPHS.replace(
        " ", ""
    ).replace("\n\n", "")


def test_document_that_fits_whole_is_not_split() -> None:
    """Splitting a document the embedder could hold entire throws away context
    for nothing — the children compete with each other and each carries less."""
    short = Document(id="d", content="One sentence. " * 20, metadata={"company": "ACME"})

    chunks = ParentChildChunker(parent_chars=3000, child_chars=500, whole_below=1500).chunk(short)

    assert len(chunks) == 1
    assert chunks[0].parent_id is None
    assert chunks[0].content == short.content.strip()


def test_whole_document_chunk_keeps_document_metadata() -> None:
    short = Document(id="d", content="Short enough to keep.", metadata={"company": "ACME"})

    (chunk,) = ParentChildChunker(whole_below=1500).chunk(short)

    assert chunk.metadata["company"] == "ACME"
    assert chunk.id == "d:0"


def test_document_above_the_threshold_still_splits() -> None:
    chunks = ParentChildChunker(parent_chars=800, child_chars=200, whole_below=500).chunk(DOCUMENT)

    assert len(chunks) > 1
    assert any(c.parent_id for c in chunks)


def test_whole_below_zero_always_splits() -> None:
    short = Document(id="d", content="One sentence. " * 20)

    chunks = ParentChildChunker(parent_chars=100, child_chars=50, whole_below=0).chunk(short)

    assert len(chunks) > 1


def test_parent_child_links_children_to_existing_parents() -> None:
    chunks = ParentChildChunker(parent_chars=800, child_chars=200).chunk(DOCUMENT)

    parents = [c for c in chunks if c.parent_id is None]
    children = [c for c in chunks if c.parent_id is not None]
    parent_ids = {p.id for p in parents}

    assert parents and children
    assert all(child.parent_id in parent_ids for child in children)


def test_children_are_smaller_than_parents() -> None:
    chunks = ParentChildChunker(parent_chars=800, child_chars=200).chunk(DOCUMENT)

    assert all(len(c.content) <= 200 for c in chunks if c.parent_id is not None)
    assert all(len(c.content) <= 800 for c in chunks if c.parent_id is None)


def test_every_parent_content_is_covered_by_its_children() -> None:
    chunks = ParentChildChunker(parent_chars=800, child_chars=200).chunk(DOCUMENT)

    parents = {c.id: c for c in chunks if c.parent_id is None}
    for parent_id, parent in parents.items():
        child_text = "".join(c.content for c in chunks if c.parent_id == parent_id)
        assert child_text.replace(" ", "") == parent.content.replace(" ", "").replace("\n\n", "")
