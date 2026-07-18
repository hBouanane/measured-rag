from rag.adapters.qdrant.sparse import SparseEncoder


def test_same_text_encodes_identically() -> None:
    encoder = SparseEncoder()

    first = encoder.encode("Net revenue increased in fiscal 2025")
    second = encoder.encode("Net revenue increased in fiscal 2025")

    assert first.indices == second.indices
    assert first.values == second.values
    assert len(first.indices) > 0


def test_repeated_terms_accumulate_frequency() -> None:
    vector = SparseEncoder().encode("revenue revenue revenue")

    assert vector.values == [3.0]


def test_case_does_not_matter() -> None:
    encoder = SparseEncoder()

    assert encoder.encode("Revenue").indices == encoder.encode("revenue").indices


def test_stopwords_are_dropped() -> None:
    vector = SparseEncoder().encode("the and of is")

    assert vector.indices == []


def test_empty_text_gives_empty_vector() -> None:
    vector = SparseEncoder().encode("")

    assert vector.indices == []
    assert vector.values == []


def test_indices_are_sorted_and_unique() -> None:
    vector = SparseEncoder().encode("gross margin declined due to inventory charges")

    assert vector.indices == sorted(set(vector.indices))
