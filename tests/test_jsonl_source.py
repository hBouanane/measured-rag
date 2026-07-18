import json
from pathlib import Path

from rag.adapters.sources.jsonl import JsonlDirectorySource


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_yields_documents_from_all_jsonl_files(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "a.jsonl", [{"id": "d1", "content": "one"}])
    write_jsonl(tmp_path / "b.jsonl", [{"id": "d2", "content": "two", "metadata": {"k": "v"}}])

    documents = {doc.id: doc for doc in JsonlDirectorySource(tmp_path).documents()}

    assert set(documents) == {"d1", "d2"}
    assert documents["d2"].metadata == {"k": "v"}
    assert documents["d1"].metadata == {}


def test_skips_blank_lines(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text(
        '{"id": "d1", "content": "one"}\n\n\n{"id": "d2", "content": "two"}\n', encoding="utf-8"
    )

    documents = list(JsonlDirectorySource(tmp_path).documents())

    assert [doc.id for doc in documents] == ["d1", "d2"]


def test_ignores_non_jsonl_files(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "a.jsonl", [{"id": "d1", "content": "one"}])
    (tmp_path / "notes.txt").write_text("not data", encoding="utf-8")

    assert len(list(JsonlDirectorySource(tmp_path).documents())) == 1
