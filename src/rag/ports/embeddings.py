"""Embedding port — text to dense vectors."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Turns text into dense vectors for semantic search."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Vector dimensionality — the vector store needs this to create collections."""

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for indexing. Implementations handle batching internally."""

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        """Embed a search query (some models use distinct query/passage modes)."""
