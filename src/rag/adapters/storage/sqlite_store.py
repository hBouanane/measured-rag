"""SQLite-backed chunk lookup for parent chunks."""

import json
from pathlib import Path

import aiosqlite

from rag.domain.models import Chunk, Metadata
from rag.ports.document_store import DocumentStore

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    content TEXT NOT NULL,
    idx INTEGER NOT NULL,
    parent_id TEXT,
    context TEXT,
    metadata TEXT NOT NULL
)
"""


class SqliteDocumentStore(DocumentStore):
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    async def put(self, chunks: list[Chunk]) -> None:
        rows = [
            (
                chunk.id,
                chunk.document_id,
                chunk.content,
                chunk.index,
                chunk.parent_id,
                chunk.context,
                json.dumps(chunk.metadata),
            )
            for chunk in chunks
        ]
        async with aiosqlite.connect(self._path) as db:
            await db.execute(_SCHEMA)
            await db.executemany("INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
            await db.commit()

    async def get(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ", ".join("?" for _ in chunk_ids)
        async with aiosqlite.connect(self._path) as db:
            await db.execute(_SCHEMA)
            cursor = await db.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})", chunk_ids
            )
            rows = await cursor.fetchall()
        chunks = [_to_chunk(row) for row in rows]
        return {chunk.id: chunk for chunk in chunks}

    async def window(self, document_id: str, first_index: int, last_index: int) -> list[Chunk]:
        async with aiosqlite.connect(self._path) as db:
            await db.execute(_SCHEMA)
            cursor = await db.execute(
                "SELECT * FROM chunks WHERE document_id = ? AND idx BETWEEN ? AND ? "
                "ORDER BY idx",
                (document_id, first_index, last_index),
            )
            rows = await cursor.fetchall()
        return [_to_chunk(row) for row in rows]


def _to_chunk(row: aiosqlite.Row) -> Chunk:
    chunk_id, document_id, content, index, parent_id, context, metadata_json = row
    metadata: Metadata = json.loads(metadata_json)
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        content=content,
        index=index,
        parent_id=parent_id,
        context=context,
        metadata=metadata,
    )
