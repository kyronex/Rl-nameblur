# core/timebase.py
"""Shared capture-frame time helpers for business-time decisions."""

from __future__ import annotations

import threading


def is_elapsed(now_ts: float, ref_ts: float, duration_s: float) -> bool:
    """Return whether ``duration_s`` has elapsed between frame timestamps.

    Negative timestamp differences are treated as zero and therefore are not
    elapsed. Equality at a non-negative duration is elapsed. This function is
    pure; diagnostic counting is owned by injected counter instances.
    """
    dt = now_ts - ref_ts
    if dt < 0.0:
        return False
    return dt >= duration_s


class NegativeDtCounter:
    """Thread-safe, instance-owned counter for negative frame deltas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0

    def increment(self) -> None:
        with self._lock:
            self._total += 1

    @property
    def total(self) -> int:
        with self._lock:
            return self._total


def is_elapsed_counted(now_ts: float, ref_ts: float, duration_s: float, counter: NegativeDtCounter) -> bool:
    """Return whether ``now - ref >= duration``; count negative deltas on the injected instance.

    Never creates a counter.
    """
    if now_ts - ref_ts < 0:
        counter.increment()
    return is_elapsed(now_ts, ref_ts, duration_s)


class MissingTimestampCounter:
    """Thread-safe, instance-owned counter for updates skipped without frame_ts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0

    def increment(self) -> None:
        with self._lock:
            self._total += 1

    @property
    def total(self) -> int:
        with self._lock:
            return self._total
