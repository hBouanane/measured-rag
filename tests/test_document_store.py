from pathlib import Path

from rag.adapters.storage.sqlite_store import SqliteDocumentStore
from tests.factories import make_chunk


async def test_put_then_get_roundtrips_the_chunk(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")
    chunk = make_chunk("p1", content="parent text", metadata={"company": "ACME", "year": 2025})

    await store.put([chunk])
    fetched = await store.get(["p1"])

    assert fetched["p1"] == chunk


async def test_missing_ids_are_absent(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")

    await store.put([make_chunk("p1")])
    fetched = await store.get(["p1", "ghost"])

    assert set(fetched) == {"p1"}


async def test_put_overwrites_same_id(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")

    await store.put([make_chunk("p1", content="old")])
    await store.put([make_chunk("p1", content="new")])
    fetched = await store.get(["p1"])

    assert fetched["p1"].content == "new"


async def test_window_returns_the_range_in_reading_order(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")
    await store.put(
        [make_chunk(f"c{i}", document_id="d1", index=i, content=f"part {i}") for i in range(5)]
    )

    window = await store.window("d1", 1, 3)

    assert [c.content for c in window] == ["part 1", "part 2", "part 3"]


async def test_window_is_clipped_to_what_exists(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")
    await store.put([make_chunk("c0", document_id="d1", index=0)])

    window = await store.window("d1", -2, 7)

    assert [c.id for c in window] == ["c0"]


async def test_window_does_not_cross_documents(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")
    await store.put(
        [
            make_chunk("a0", document_id="d1", index=0),
            make_chunk("b0", document_id="d2", index=0),
        ]
    )

    window = await store.window("d1", 0, 5)

    assert [c.id for c in window] == ["a0"]


async def test_get_with_no_ids_is_empty(tmp_path: Path) -> None:
    store = SqliteDocumentStore(tmp_path / "store.sqlite3")

    assert await store.get([]) == {}
