import json
from pathlib import Path

from rag.evaluation.run_record import RunRecord, corpus_checksum, load_record


def test_record_round_trips_through_disk(tmp_path: Path) -> None:
    record = RunRecord(
        dataset="scifact",
        commit="abc1234",
        corpus_checksum="deadbeef",
        config={"search_mode": "dense"},
        per_query={"dense": [0.5, 0.6]},
        metric="ndcg@10",
    )

    path = record.write(tmp_path)

    assert load_record(path).per_query == {"dense": [0.5, 0.6]}


def test_record_names_itself_by_dataset_and_commit(tmp_path: Path) -> None:
    record = RunRecord(
        dataset="scifact",
        commit="abc1234",
        corpus_checksum="x",
        config={},
        per_query={},
        metric="ndcg@10",
    )

    path = record.write(tmp_path)

    assert "scifact" in path.name
    assert "abc1234" in path.name


def test_record_carries_provenance_so_a_number_can_be_traced(tmp_path: Path) -> None:
    """A result without its commit and corpus cannot be reproduced or challenged."""
    record = RunRecord(
        dataset="scifact",
        commit="abc1234",
        corpus_checksum="deadbeef",
        config={"k": 10},
        per_query={"dense": [0.5]},
        metric="ndcg@10",
    )

    written = json.loads(record.write(tmp_path).read_text(encoding="utf-8"))

    assert written["commit"] == "abc1234"
    assert written["corpus_checksum"] == "deadbeef"
    assert written["config"] == {"k": 10}
    assert written["metric"] == "ndcg@10"
    assert "written_at" in written


def test_checksum_is_stable_for_identical_content(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text('{"id": "1"}', encoding="utf-8")

    assert corpus_checksum(tmp_path) == corpus_checksum(tmp_path)


def test_checksum_changes_when_the_corpus_changes(tmp_path: Path) -> None:
    """Comparing runs over different data is the mistake this exists to catch."""
    (tmp_path / "a.jsonl").write_text('{"id": "1"}', encoding="utf-8")
    before = corpus_checksum(tmp_path)

    (tmp_path / "a.jsonl").write_text('{"id": "2"}', encoding="utf-8")

    assert corpus_checksum(tmp_path) != before


def test_checksum_ignores_file_ordering(tmp_path: Path) -> None:
    (tmp_path / "b.jsonl").write_text("second", encoding="utf-8")
    (tmp_path / "a.jsonl").write_text("first", encoding="utf-8")
    one = corpus_checksum(tmp_path)

    (tmp_path / "a.jsonl").write_text("first", encoding="utf-8")

    assert corpus_checksum(tmp_path) == one
