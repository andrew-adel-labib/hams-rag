"""Per-stage latency measurement with monotonic, high-resolution clocks."""
from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    """Records named stages in milliseconds.

    >>> t = StageTimer()
    >>> with t.stage("search"):
    ...     pass
    >>> t.finish()["total"] >= 0
    True
    """

    def __init__(self) -> None:
        self._t0 = time.perf_counter_ns()
        self._stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self._stages[name] = self._stages.get(name, 0.0) + (time.perf_counter_ns() - start) / 1e6

    def mark(self, name: str) -> None:
        """Record a point in time (ms since start), e.g. time_to_first_token."""
        self._stages.setdefault(name, (time.perf_counter_ns() - self._t0) / 1e6)

    def set(self, name: str, value_ms: float) -> None:
        self._stages[name] = value_ms

    def elapsed_ms(self) -> float:
        return (time.perf_counter_ns() - self._t0) / 1e6

    def finish(self) -> dict[str, float]:
        out = {k: round(v, 3) for k, v in self._stages.items()}
        out["total"] = round(self.elapsed_ms(), 3)
        return out
