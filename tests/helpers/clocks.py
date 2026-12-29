"""Clocks that a test moves by hand, for the engine modules that read the time."""

from __future__ import annotations

import time


class SubRunClock:
    """A monotonic clock the sub-run stub advances by hand.

    Attributes:
        t: The seconds it reads.
    """

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


class WallClock:
    """The pipeline module's clock, whose wall time moves only when told.

    Attributes:
        now: The wall time it reads, in seconds. ``monotonic`` is the real one.
    """

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()


class RegistryClock:
    """A monotonic clock the test moves by hand.

    Attributes:
        now: The seconds it reads.
    """

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now
