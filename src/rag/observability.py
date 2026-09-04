"""Making long-running work legible while it runs.

Indexing a corpus or scoring a benchmark takes minutes to hours. Without output
there is no way to tell slow progress from a hang except by inspecting CPU
counters, and a job that reports nothing until it finishes cannot be interrupted
on an informed basis.
"""

import logging
import sys
import time
from collections.abc import Callable

_BAR_WIDTH = 24
_DEFAULT_INTERVAL = 5.0


class Progress:
    """Reports a throttled progress line: first step, last step, and periodically.

    Throttling matters because these runs are usually redirected to a file, where
    a line per item would produce megabytes of noise.
    """

    def __init__(
        self,
        label: str,
        total: int,
        every_seconds: float = _DEFAULT_INTERVAL,
        write: Callable[[str], object] | None = None,
    ) -> None:
        self._label = label
        self._total = total
        self._every = every_seconds
        self._write = write or _print
        self._done = 0
        self._last_report = 0.0

    def advance(self, steps: int = 1) -> None:
        self._done = min(self._done + steps, self._total) if self._total else self._done + steps
        now = time.monotonic()
        first = self._last_report == 0.0
        finished = bool(self._total) and self._done >= self._total
        if first or finished or now - self._last_report >= self._every:
            self._last_report = now
            self._write(self._line())

    def _line(self) -> str:
        fraction = self._done / self._total if self._total else 1.0
        filled = int(fraction * _BAR_WIDTH)
        bar = "█" * filled + "·" * (_BAR_WIDTH - filled)
        return f"  {self._label:<22} {bar} {fraction:>4.0%}  {self._done}/{self._total}"


def _print(line: str) -> None:
    print(line, flush=True)


def configure_logging(level: int = logging.INFO) -> None:
    """Send library log output to the console.

    The ingestion pipeline reports its progress through ``logging``; without this
    a script inherits Python's default of discarding anything below WARNING, so
    the work runs silently.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
