"""On-device embeddings via ONNX — no API, no quota, works offline."""

import asyncio
from pathlib import Path

from fastembed import TextEmbedding

from rag.domain.errors import EmbeddingError
from rag.ports.embeddings import EmbeddingProvider


class LocalEmbedder(EmbeddingProvider):
    """Embeds with a small ONNX model on the CPU.

    fastembed is synchronous and CPU-bound, so every call is handed to a worker
    thread — otherwise a batch would stall the event loop serving requests.
    """

    def __init__(self, model: str, dimensions: int, cache_dir: Path | None = None) -> None:
        """``cache_dir`` is where weights live; point it at a mounted volume so a
        container downloads them once instead of on every start."""
        self._model = TextEmbedding(
            model_name=model, cache_dir=str(cache_dir) if cache_dir else None
        )
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_documents([text])
        return vectors[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            return [vector.tolist() for vector in self._model.embed(texts)]
        except Exception as error:
            raise EmbeddingError(
                f"local embedding failed for {len(texts)} texts: {error}"
            ) from error
