import json
from pathlib import Path

from rag.adapters.sources.beir import BeirCorpus, load_beir_queries


def write_dataset(root: Path) -> Path:
    dataset = root / "tiny"
    (dataset / "qrels").mkdir(parents=True)
    (dataset / "corpus.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"_id": "d1", "title": "Cell biology", "text": "Mitochondria make ATP."},
                {"_id": "d2", "title": "", "text": "Untitled passage."},
            ]
        ),
        encoding="utf-8",
    )
    (dataset / "queries.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"_id": "q1", "text": "what makes ATP"},
                {"_id": "q2", "text": "unjudged query"},
            ]
        ),
        encoding="utf-8",
    )
    (dataset / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\n", encoding="utf-8"
    )
    return dataset


def test_corpus_keeps_title_as_metadata_not_content(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path)

    documents = {d.id: d for d in BeirCorpus(dataset / "corpus.jsonl").documents()}

    assert documents["d1"].content == "Mitochondria make ATP."
    assert documents["d1"].metadata == {"title": "Cell biology"}


def test_missing_title_yields_no_metadata(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path)

    documents = {d.id: d for d in BeirCorpus(dataset / "corpus.jsonl").documents()}

    assert documents["d2"].metadata == {}


def test_only_judged_queries_are_loaded(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path)

    loaded = load_beir_queries(dataset)

    assert set(loaded.queries) == {"q1"}
    assert len(loaded) == 1


def test_zero_scored_judgements_are_not_relevant(tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path)

    loaded = load_beir_queries(dataset)

    assert loaded.relevant["q1"] == {"d1"}
