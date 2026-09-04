import pytest

from rag.evaluation.beir_suite import DATASETS, resolve


def test_resolves_a_comma_separated_list() -> None:
    datasets = resolve("scifact,nfcorpus")

    assert [d.name for d in datasets] == ["scifact", "nfcorpus"]


def test_unknown_names_fail_before_anything_is_downloaded() -> None:
    with pytest.raises(ValueError, match="nosuchset"):
        resolve("scifact,nosuchset")


def test_whitespace_and_empty_entries_are_tolerated() -> None:
    assert [d.name for d in resolve(" scifact , ")] == ["scifact"]


def test_every_dataset_carries_published_baselines_to_compare_against() -> None:
    """A dataset with no published figures cannot place our result in context."""
    for dataset in DATASETS.values():
        assert dataset.published
        assert "BM25" in dataset.published


def test_download_url_is_derived_from_the_name() -> None:
    assert DATASETS["scifact"].url.endswith("/scifact.zip")
