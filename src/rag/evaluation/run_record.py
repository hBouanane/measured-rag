"""A result that can be traced back to what produced it.

A number in a README is worth as little as the reader's trust in whoever wrote
it. A number in a file that carries the commit, the corpus it ran against, the
full configuration and every per-query score can be regenerated, challenged, and
re-tested for significance by someone who was not there.
"""

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class RunRecord:
    dataset: str
    commit: str
    corpus_checksum: str
    config: dict[str, Any]
    per_query: dict[str, list[float]]
    """System name to its score on each query, in query order, so two systems
    can be compared per query rather than only on their means."""

    metric: str
    written_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.dataset}-{self.commit}-{self.metric.replace('@', '')}.json"
        path.write_text(json.dumps(_as_dict(self), indent=2), encoding="utf-8")
        return path


def load_record(path: Path) -> RunRecord:
    return RunRecord(**json.loads(path.read_text(encoding="utf-8")))


def corpus_checksum(directory: Path) -> str:
    """Fingerprints a corpus so runs over different data are never compared."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def current_commit() -> str:
    try:
        result = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _as_dict(record: RunRecord) -> dict[str, Any]:
    return {
        "dataset": record.dataset,
        "commit": record.commit,
        "corpus_checksum": record.corpus_checksum,
        "config": record.config,
        "per_query": record.per_query,
        "metric": record.metric,
        "written_at": record.written_at,
    }
