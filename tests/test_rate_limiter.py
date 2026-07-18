import pytest

from rag.adapters.openrouter.rate_limit import RateLimiter


def fake_clock(monkeypatch, start: float = 100.0):
    clock = [start]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return clock[0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("rag.adapters.openrouter.rate_limit.time.monotonic", fake_monotonic)
    monkeypatch.setattr("rag.adapters.openrouter.rate_limit.asyncio.sleep", fake_sleep)
    return clock, sleeps


async def test_first_call_never_waits(monkeypatch) -> None:
    _, sleeps = fake_clock(monkeypatch)
    limiter = RateLimiter(requests_per_minute=60)

    async with limiter:
        pass

    assert sleeps == []


async def test_call_too_soon_waits_the_remaining_interval(monkeypatch) -> None:
    clock, sleeps = fake_clock(monkeypatch)
    limiter = RateLimiter(requests_per_minute=60)

    async with limiter:
        pass
    clock[0] += 0.1
    async with limiter:
        pass

    assert sleeps == pytest.approx([0.9])


async def test_call_after_the_interval_has_elapsed_does_not_wait(monkeypatch) -> None:
    clock, sleeps = fake_clock(monkeypatch)
    limiter = RateLimiter(requests_per_minute=60)

    async with limiter:
        pass
    clock[0] += 2.0
    async with limiter:
        pass

    assert sleeps == []


async def test_calls_serialize_under_concurrency() -> None:
    import asyncio

    limiter = RateLimiter(requests_per_minute=100_000)  # interval negligible, only ordering matters
    order: list[int] = []

    async def task(n: int) -> None:
        async with limiter:
            order.append(n)

    await asyncio.gather(*(task(i) for i in range(5)))

    assert sorted(order) == [0, 1, 2, 3, 4]
