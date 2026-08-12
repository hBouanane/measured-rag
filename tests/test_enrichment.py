from rag.application.enrichment.adaptive import AdaptiveEnricher
from rag.application.enrichment.metadata import MetadataEnricher
from tests.factories import make_chunk, make_document
from tests.fakes import FakeChat, RecordingEnricher

SEC_METADATA = {
    "company": "NVDA",
    "form_type": "10-K",
    "fiscal_year": 2026,
    "section": "Item 7A",
}


async def test_metadata_enricher_puts_identity_into_the_embedded_text() -> None:
    document = make_document(metadata=SEC_METADATA)

    (chunk,) = await MetadataEnricher().enrich(document, [make_chunk("c1")])

    assert "NVDA" in chunk.embedding_text
    assert "2026" in chunk.embedding_text
    assert chunk.embedding_text.endswith(chunk.content)


async def test_metadata_enricher_leaves_content_untouched() -> None:
    document = make_document(metadata=SEC_METADATA)

    (chunk,) = await MetadataEnricher().enrich(document, [make_chunk("c1")])

    assert chunk.content == "content of c1"


async def test_metadata_enricher_selects_configured_fields_in_order() -> None:
    document = make_document(metadata=SEC_METADATA)

    enricher = MetadataEnricher(fields=("company", "fiscal_year"))
    (chunk,) = await enricher.enrich(document, [make_chunk("c1")])

    assert chunk.context == "company: NVDA | fiscal_year: 2026"


async def test_metadata_enricher_skips_missing_fields() -> None:
    document = make_document(metadata={"company": "NVDA"})

    enricher = MetadataEnricher(fields=("company", "fiscal_year"))
    (chunk,) = await enricher.enrich(document, [make_chunk("c1")])

    assert chunk.context == "company: NVDA"


async def test_metadata_enricher_without_metadata_leaves_chunk_bare() -> None:
    (chunk,) = await MetadataEnricher().enrich(make_document(), [make_chunk("c1")])

    assert chunk.context is None


async def test_adaptive_uses_metadata_when_the_document_is_described() -> None:
    metadata_path, llm_path = RecordingEnricher("meta"), RecordingEnricher("llm")
    enricher = AdaptiveEnricher(metadata_path, llm_path, required_fields=("company",))

    (chunk,) = await enricher.enrich(
        make_document(metadata=SEC_METADATA), [make_chunk("c1")]
    )

    assert chunk.context == "meta"
    assert llm_path.calls == 0


async def test_adaptive_falls_back_to_the_llm_when_metadata_is_absent() -> None:
    metadata_path, llm_path = RecordingEnricher("meta"), RecordingEnricher("llm")
    enricher = AdaptiveEnricher(metadata_path, llm_path, required_fields=("company",))

    (chunk,) = await enricher.enrich(make_document(metadata={}), [make_chunk("c1")])

    assert chunk.context == "llm"
    assert metadata_path.calls == 0


async def test_adaptive_falls_back_when_a_required_field_is_missing() -> None:
    metadata_path, llm_path = RecordingEnricher("meta"), RecordingEnricher("llm")
    enricher = AdaptiveEnricher(
        metadata_path, llm_path, required_fields=("company", "fiscal_year")
    )

    (chunk,) = await enricher.enrich(
        make_document(metadata={"company": "NVDA"}), [make_chunk("c1")]
    )

    assert chunk.context == "llm"


async def test_llm_enricher_still_satisfies_the_port() -> None:
    from rag.application.enrichment.llm import LlmEnricher

    chat = FakeChat()
    chat.json_replies.append({"context": "situating blurb"})

    (chunk,) = await LlmEnricher(chat).enrich(make_document(), [make_chunk("c1")])

    assert chunk.context == "situating blurb"
