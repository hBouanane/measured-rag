"""All tunables in one place, overridable via environment (RAG_SECTION__FIELD) or .env."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.adapters.qdrant.store import IndexKind


class OpenRouterSettings(BaseModel):
    api_key: str = ""
    base_url: str = "https://openrouter.ai/api/v1"
    embedding_model: str = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
    embedding_dimensions: int = 2048
    answer_model: str = "nvidia/nemotron-3-super-120b-a12b:free"
    fast_model: str = "nvidia/nemotron-3.5-lightning:free"
    answer_reasoning: bool = True
    fast_reasoning: bool = False
    """fast_model runs short, templated, high-volume tasks (context blurbs, query
    routing) — reasoning there mostly burns tokens on invisible thinking and, with
    a fixed max_tokens budget, can starve the real output entirely. Reserve
    reasoning for answer synthesis, where it earns its cost."""
    rerank_model: str = "nvidia/llama-nemotron-rerank-vl-1b-v2:free"
    timeout_seconds: float = 120.0
    requests_per_minute: float | None = 15.0
    """Paces every embed/chat/rerank call through one shared limiter — the account-wide
    :free cap is 20 req/min, so this stays under it with margin. Set null to disable
    (e.g. once you've swapped to paid models)."""


class EmbeddingSettings(BaseModel):
    provider: Literal["local", "openrouter"] = "local"
    """Local runs a small ONNX model on the CPU: no API quota, works offline, and
    embedding is by far the highest-volume call in the pipeline."""

    local_model: str = "BAAI/bge-small-en-v1.5"
    local_dimensions: int = 384


class QdrantSettings(BaseModel):
    url: str = "http://localhost:6333"
    path: Path | None = None
    """Set to run Qdrant embedded, storing to this directory instead of talking to
    a server — no container needed for development, CI, or a quick evaluation.
    Embedded mode holds an exclusive lock, so only one process may open it."""

    collection: str = "filings"
    timeout_seconds: int = 60
    """The client's own default is a few seconds — enough for a warm query, not
    enough for a cold segment or a host under I/O pressure."""


class ChunkingSettings(BaseModel):
    strategy: Literal["recursive", "parent_child"] = "parent_child"
    max_chars: int = 1200
    parent_chars: int = 3000
    child_chars: int = 500
    whole_below: int = 1500
    """Documents shorter than this are indexed entire rather than split. Roughly
    the usable context of a 512-token embedding model; raise it for longer ones."""


class RetrievalSettings(BaseModel):
    search_mode: Literal["hybrid", "dense", "sparse"] = "dense"
    """Measured on the SEC corpus: the lexical leg scores 0.263 nDCG@5 alone and
    drags fused results down 0.030, because every filer uses the same vocabulary.
    Corpora with distinctive terms may well prefer "hybrid" — re-run the benchmark."""

    expansion: Literal["parents", "neighbors", "none"] = "parents"
    """How a match is widened into a readable passage. "parents" follows the
    chunker's hierarchy; "neighbors" takes the text either side of the match,
    which no chunk boundary can cut in half."""

    neighbor_window: int = 1
    """Chunks to include either side of a match when expanding by neighbours."""

    reranker: Literal["local", "rerank_api", "llm", "none"] = "none"
    """Worth +0.006 nDCG@5 for +1.2s/query once chunks describe themselves. Enable
    it where first-stage precision is genuinely poor, not by reflex."""

    local_rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    first_stage_k: int = 40
    rerank_candidates: int = 24


class IngestionSettings(BaseModel):
    enrichment: Literal["adaptive", "metadata", "llm", "none"] = "adaptive"
    """How each chunk learns to describe itself. "metadata" is deterministic and
    free; "llm" writes a blurb per chunk; "adaptive" uses metadata where the
    document declares itself and a model everywhere else."""

    enrichment_fields: tuple[str, ...] = ()
    """Metadata to render into the embedded text, in order; empty means all of it."""

    requires_fields: tuple[str, ...] = ("company",)
    """Fields a document must carry for "adaptive" to trust its metadata."""

    document_concurrency: int = 4


class CorpusSettings(BaseModel):
    """Describes whatever corpus is loaded. The defaults below are an example —
    they suit SEC filings, and any other collection replaces them via .env."""

    description: str = "SEC EDGAR filings (10-K and 10-Q sections) for US public companies"
    filterable_fields: dict[str, str] = {
        "company": "stock ticker symbol, uppercase, e.g. NVDA",
        "form_type": "SEC form type, either 10-K or 10-Q",
        "fiscal_year": "four-digit fiscal year as an integer",
        "section": "filing section, e.g. 'Item 1A'",
    }
    payload_index_fields: dict[str, IndexKind] = {
        "company": "keyword",
        "form_type": "keyword",
        "fiscal_year": "integer",
        "section": "keyword",
    }


class Settings(BaseSettings):
    """RAG_-prefixed settings. ``.env`` also carries unrelated keys read directly by
    scripts (e.g. EDGAR_USER_AGENT) — extra="ignore" keeps those from breaking this model."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    openrouter: OpenRouterSettings = OpenRouterSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    qdrant: QdrantSettings = QdrantSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    ingestion: IngestionSettings = IngestionSettings()
    corpus: CorpusSettings = CorpusSettings()
    document_store_path: Path = Path("data/parents.sqlite3")
    model_cache_dir: Path | None = None
    """Where on-device model weights are kept. Unset uses the library default, which
    inside a container is temporary — set it to a mounted volume there."""
