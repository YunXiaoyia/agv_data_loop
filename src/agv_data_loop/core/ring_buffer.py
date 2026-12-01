"""Thread-safe sensor ring buffers with lazy payload decoding and live Hz telemetry."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple


@dataclass
class BufferSample:
    """Single sensor sample supporting thread-safe deferred/lazy decoding."""

    timestamp: float
    raw_payload: Any
    decoder: Optional[Callable[[Any], Any]] = None
    arrival_timestamp: float = field(default_factory=time.time)
    seq: int = 0
    _decoded_cache: Any = field(default=None, init=False, repr=False)
    _is_decoded: bool = field(default=False, init=False, repr=False)
    _decode_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def decode(self) -> Any:
        if self._is_decoded:
            return self._decoded_cache
        with self._decode_lock:
            if not self._is_decoded:
                if self.decoder is not None:
                    payload = self.raw_payload
                    self._decoded_cache = self.decoder(payload)
                    self.raw_payload = None  # Free raw compressed/ROS buffer once decoded
                else:
                    self._decoded_cache = self.raw_payload
                self._is_decoded = True
            return self._decoded_cache


class SensorRingBuffer:
    """Bounded thread-safe ring buffer for asynchronous multi-rate sensor streams."""

    def __init__(self, name: str, kind: str, maxlen: int = 120) -> None:
        self.name = name
        self.kind = kind
        self.maxlen = max(4, int(maxlen))
        self._lock = threading.Lock()
        self._samples: Deque[BufferSample] = deque(maxlen=self.maxlen)
        self._arrival_times: Deque[float] = deque(maxlen=60)
        self._total_received: int = 0
        self._last_summary: Dict[str, Any] = {}

    def push(
        self,
        timestamp: float,
        payload: Any,
        decoder: Optional[Callable[[Any], Any]] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._total_received += 1
            sample = BufferSample(
                timestamp=float(timestamp),
                raw_payload=payload,
                decoder=decoder,
                arrival_timestamp=now,
                seq=self._total_received,
            )
            self._samples.append(sample)
            self._arrival_times.append(now)
            if summary is not None:
                self._last_summary = dict(summary)

    def latest_seq(self) -> int:
        with self._lock:
            return self._total_received

    def drain_since(self, after_seq: int) -> Tuple[List[BufferSample], int]:
        """Return buffered samples strictly newer than `after_seq` along with latest sequence id."""
        with self._lock:
            new_samples = [s for s in self._samples if s.seq > after_seq]
            return new_samples, self._total_received

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._arrival_times.clear()

    def latest_timestamp(self) -> Optional[float]:
        with self._lock:
            if not self._samples:
                return None
            return self._samples[-1].timestamp

    def latest_sample(self) -> Optional[BufferSample]:
        with self._lock:
            if not self._samples:
                return None
            return self._samples[-1]

    def latest_decoded(self) -> Optional[Tuple[float, Any]]:
        sample = self.latest_sample()
        if sample is None:
            return None
        return sample.timestamp, sample.decode()

    def find_nearest(
        self,
        target_t: float,
        tolerance_s: float,
        min_exclusive_ts: Optional[float] = None,
    ) -> Optional[BufferSample]:
        """Return sample closest to target_t within [target_t - tolerance_s, target_t + tolerance_s]."""
        with self._lock:
            if not self._samples:
                return None
            best: Optional[BufferSample] = None
            best_diff = tolerance_s + 1e-12
            for s in self._samples:
                if min_exclusive_ts is not None and s.timestamp <= min_exclusive_ts + 1e-9:
                    continue
                diff = abs(s.timestamp - target_t)
                if diff <= tolerance_s and diff < best_diff:
                    best = s
                    best_diff = diff
            return best

    def health_snapshot(self, now: Optional[float] = None, stale_after_s: float = 2.0) -> Dict[str, Any]:
        cur = now if now is not None else time.time()
        with self._lock:
            total = self._total_received
            last_sample_ts = self._samples[-1].timestamp if self._samples else None
            last_arrival = self._arrival_times[-1] if self._arrival_times else None
            summary = dict(self._last_summary)

            hz = 0.0
            if len(self._arrival_times) >= 2 and last_arrival is not None and (cur - last_arrival) <= stale_after_s:
                span = self._arrival_times[-1] - self._arrival_times[0]
                if span > 1e-4:
                    hz = (len(self._arrival_times) - 1) / span

        online = last_arrival is not None and (cur - last_arrival) <= stale_after_s
        return {
            "name": self.name,
            "kind": self.kind,
            "online": bool(online),
            "hz": round(hz, 2),
            "total_received": total,
            "last_timestamp": last_sample_ts,
            "age_s": round(cur - last_arrival, 3) if last_arrival is not None else None,
            "summary": summary,
        }
