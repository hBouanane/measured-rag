from rag.application.contextualizer import ChunkContextualizer
from tests.factories import make_chunk, make_document
from tests.fakes import FakeChat


async def test_fills_context_on_every_chunk() -> None:
    chat = FakeChat()
    chat.json_replies.extend([{"context": "ctx one"}, {"context": "ctx two"}])
    contextualizer = ChunkContextualizer(chat)

    result = await contextualizer.contextualize(
        make_document(), [make_chunk("c1"), make_chunk("c2")]
    )

    assert {chunk.context for chunk in result} == {"ctx one", "ctx two"}


async def test_failed_generation_keeps_chunk_bare() -> None:
    chat = FakeChat()
    chat.failing = True
    contextualizer = ChunkContextualizer(chat)

    result = await contextualizer.contextualize(make_document(), [make_chunk("c1")])

    assert result[0].context is None
    assert result[0].content == "content of c1"


async def test_failure_log_includes_the_actual_error(caplog) -> None:
    chat = FakeChat()
    chat.failing = True
    contextualizer = ChunkContextualizer(chat)

    with caplog.at_level("WARNING"):
        await contextualizer.contextualize(make_document(), [make_chunk("c1")])

    assert "scripted failure" in caplog.text


async def test_prompt_carries_document_metadata() -> None:
    """Without it the model invents a company name, which then gets embedded."""
    chat = FakeChat()
    chat.json_replies.append({"context": "ctx"})
    document = make_document(metadata={"company": "NVDA", "form_type": "10-K", "fiscal_year": 2026})

    await ChunkContextualizer(chat).contextualize(document, [make_chunk("c1")])

    prompt = chat.calls[0][-1].content
    assert "NVDA" in prompt
    assert "10-K" in prompt
    assert "2026" in prompt


async def test_blank_context_leaves_the_chunk_bare() -> None:
    chat = FakeChat()
    chat.json_replies.append({"context": "   "})
    contextualizer = ChunkContextualizer(chat)

    (chunk,) = await contextualizer.contextualize(make_document(), [make_chunk("c1")])

    assert chunk.context is None


async def test_context_changes_embedding_text_only() -> None:
    chat = FakeChat()
    chat.json_replies.append({"context": "Acme 10-K 2025, risk section"})
    contextualizer = ChunkContextualizer(chat)

    (chunk,) = await contextualizer.contextualize(make_document(), [make_chunk("c1")])

    assert chunk.embedding_text.startswith("Acme 10-K 2025")
    assert chunk.embedding_text.endswith(chunk.content)
