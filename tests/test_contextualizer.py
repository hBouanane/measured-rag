from rag.application.contextualizer import ChunkContextualizer
from tests.factories import make_chunk, make_document
from tests.fakes import FakeChat


async def test_fills_context_on_every_chunk() -> None:
    chat = FakeChat()
    chat.text_replies.extend(["ctx one", "ctx two"])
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


async def test_context_changes_embedding_text_only() -> None:
    chat = FakeChat()
    chat.text_replies.append("Acme 10-K 2025, risk section")
    contextualizer = ChunkContextualizer(chat)

    (chunk,) = await contextualizer.contextualize(make_document(), [make_chunk("c1")])

    assert chunk.embedding_text.startswith("Acme 10-K 2025")
    assert chunk.embedding_text.endswith(chunk.content)
