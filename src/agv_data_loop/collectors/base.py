"""Base collector lifecycle interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Any, Dict, Optional


class RateMeter:
    """Ultra-lightweight O(1) hardware arrival-rate estimator (zero allocation per tick)."""

    def __init__(self, window_s: float = 1.0, stale_after_s: float = 2.0) -> None:
        self.window_s = max(0.2, float(window_s))
        self.stale_after_s = max(0.5, float(stale_after_s))
        self._win_start: float = 0.0
        self._win_count: int = 0
        self._last_tick: float = 0.0
        self._hz: float = 0.0

    def tick(self, now_mono: Optional[float] = None) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self._win_start == 0.0:
            self._win_start = now
            self._win_count = 0
            self._last_tick = now
            return
        self._win_count += 1
        self._last_tick = now
        dt = now - self._win_start
        if dt >= self.window_s:
            self._hz = self._win_count / dt
            self._win_start = now
            self._win_count = 0

    def hz(self, now_mono: Optional[float] = None) -> float:
        if self._last_tick == 0.0:
            return 0.0
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_tick) > self.stale_after_s:
            return 0.0
        if self._hz > 0.0:
            return round(self._hz, 2)
        dt = self._last_tick - self._win_start
        if dt > 0.05 and self._win_count > 0:
            return round(self._win_count / dt, 2)
        return 0.0


class BaseCollector(ABC):
    """Abstract sensor/bus collector lifecycle."""

    @abstractmethod
    def start(self) -> None:
        """Start background acquisition threads/subscriptions."""

    @abstractmethod
    def stop(self) -> None:
        """Stop background acquisition cleanly."""

    @abstractmethod
    def status(self) -> Dict[str, Any]:
        """Return diagnostic & connection state dictionary."""
