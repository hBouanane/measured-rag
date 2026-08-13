"""Local models must load from a caller-chosen directory, so a container can mount it."""

from pathlib import Path
from typing import Any

import pytest

from rag.adapters.local import embedder as embedder_module
from rag.adapters.local import reranker as reranker_module
from rag.adapters.local.embedder import LocalEmbedder
from rag.adapters.local.reranker import LocalReranker


class RecordingModel:
    last_kwargs: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        RecordingModel.last_kwargs = kwargs


@pytest.fixture(autouse=True)
def stub_models(monkeypatch: pytest.MonkeyPatch) -> None:
    RecordingModel.last_kwargs = {}
    monkeypatch.setattr(embedder_module, "TextEmbedding", RecordingModel)
    monkeypatch.setattr(reranker_module, "TextCrossEncoder", RecordingModel)


def test_embedder_forwards_the_cache_directory(tmp_path: Path) -> None:
    LocalEmbedder(model="m", dimensions=3, cache_dir=tmp_path)

    assert RecordingModel.last_kwargs["cache_dir"] == str(tmp_path)


def test_reranker_forwards_the_cache_directory(tmp_path: Path) -> None:
    LocalReranker(model="m", cache_dir=tmp_path)

    assert RecordingModel.last_kwargs["cache_dir"] == str(tmp_path)


def test_no_cache_directory_leaves_the_default_alone() -> None:
    LocalEmbedder(model="m", dimensions=3)

    assert RecordingModel.last_kwargs["cache_dir"] is None
