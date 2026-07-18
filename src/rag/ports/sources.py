"""Document source port — where corpora come from."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from rag.domain.models import Document


class DocumentSource(ABC):
    """Normalizes a corpus into ``Document`` objects, streamed one at a time."""

    @abstractmethod
    def documents(self) -> Iterator[Document]: ...
