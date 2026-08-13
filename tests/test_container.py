from pathlib import Path

import pytest

from rag.adapters.chunking.parent_child import ParentChildChunker
from rag.adapters.chunking.recursive import RecursiveChunker
from rag.adapters.reranking.llm_reranker import LlmReranker
from rag.adapters.reranking.passthrough import PassthroughReranker
from rag.adapters.sources.jsonl import JsonlDirectorySource
from rag.config import Settings
from rag.container import build_container


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        document_store_path=tmp_path / "parents.sqlite3",
        **overrides,  # type: ignore[arg-type]
    )


def test_defaults_use_verified_model_slugs(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    assert settings.openrouter.embedding_model == "nvidia/llama-nemotron-embed-vl-1b-v2:free"
    assert settings.openrouter.rerank_model == "nvidia/llama-nemotron-rerank-vl-1b-v2:free"
    assert settings.openrouter.answer_model == "nvidia/nemotron-3-super-120b-a12b:free"
    assert settings.openrouter.answer_reasoning is True
    assert settings.openrouter.fast_reasoning is False
    assert settings.qdrant.url == "http://localhost:6333"


def test_env_overrides_nested_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_QDRANT__URL", "http://qdrant:6333")
    monkeypatch.setenv("RAG_OPENROUTER__API_KEY", "secret")

    settings = make_settings(tmp_path)

    assert settings.qdrant.url == "http://qdrant:6333"
    assert settings.openrouter.api_key == "secret"


def test_unrelated_env_file_keys_do_not_break_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """.env is shared with scripts that read their own keys directly (EDGAR_USER_AGENT)."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "RAG_OPENROUTER__API_KEY=secret\nEDGAR_USER_AGENT=Test User test@example.com\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    settings = Settings(document_store_path=tmp_path / "parents.sqlite3")

    assert settings.openrouter.api_key == "secret"


@pytest.mark.slow
async def test_container_wires_the_default_stack(tmp_path: Path) -> None:
    """Defaults load real on-device models, so this pays a model-load cost."""
    container = build_container(make_settings(tmp_path))

    services = container.services
    assert isinstance(services.source_factory(tmp_path), JsonlDirectorySource)
    assert isinstance(container.reranker, PassthroughReranker)  # measured: not worth 1.2s/query
    assert isinstance(container.chunker, ParentChildChunker)
    assert container.services.retrieval is not None
    await container.aclose()


async def test_strategy_switches_are_config_driven(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.embedding.provider = "openrouter"  # keeps this test off the model loader
    settings.retrieval.reranker = "llm"
    settings.chunking.strategy = "recursive"

    container = build_container(settings)

    assert isinstance(container.reranker, LlmReranker)
    assert isinstance(container.chunker, RecursiveChunker)
    await container.aclose()
