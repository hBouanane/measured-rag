"""Domain errors.

Adapters catch vendor-specific exceptions and raise these, so the application
layer never needs to know which vendor is behind a port.
"""


class RagError(Exception):
    """Base class for all errors raised by this system."""


class EmbeddingError(RagError):
    """The embedding provider failed or returned malformed vectors."""


class VectorStoreError(RagError):
    """The vector store rejected an operation or is unreachable."""


class GenerationError(RagError):
    """The chat model failed to produce a usable completion."""


class IngestionError(RagError):
    """A document could not be ingested (bad source data, chunking failure)."""


class RetrievalError(RagError):
    """A query could not be executed against the index."""
