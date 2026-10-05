from datetime import UTC, datetime
from time import perf_counter_ns


class HostClock:
    def now_ns(self) -> int:
        return perf_counter_ns()

    def utc(self) -> datetime:
        return datetime.now(UTC)


def elapsed_ns(start: int, end: int) -> int:
    if end < start:
        raise ValueError("Monotonic clock moved backwards")
    return end - start
