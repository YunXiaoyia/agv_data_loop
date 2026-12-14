"""Multi-sensor fixed-rate time aligner with strict monotonic timestamp guard, bounded hold, and lazy decode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .ring_buffer import BufferSample, SensorRingBuffer


@dataclass
class RegisteredSensor:
    name: str
    buffer: SensorRingBuffer
    tolerance_s: float
    allow_hold: bool = True
    max_hold_s: float = 1.0


@dataclass
class AlignedSensorValue:
    status: str  # "new" | "hold" | "skip"
    timestamp: float
    offset_ms: float
    data: Any


@dataclass
class AlignedFrame:
    slot_time: float
    anchor_source: str  # master sensor name, "clock", or "explicit"
    sensors: Dict[str, AlignedSensorValue] = field(default_factory=dict)


class MultiSensorAligner:
    """Aligns asynchronous multi-rate sensors onto a strictly monotonic target rate grid."""

    def __init__(
        self,
        rate_hz: float = 10.0,
        master_sensor: str = "front_cam",
        fallback_to_clock: bool = True,
    ) -> None:
        if rate_hz <= 0:
            raise ValueError("rate_hz must be > 0")
        self.rate_hz = float(rate_hz)
        self.period_s = 1.0 / self.rate_hz
        self.master_sensor = master_sensor
        self.fallback_to_clock = bool(fallback_to_clock)

        self._sensors: Dict[str, RegisteredSensor] = {}
        self.reset_episode_state()

    def register_sensor(
        self,
        name: str,
        buffer: SensorRingBuffer,
        tolerance_ms: float = 100.0,
        allow_hold: bool = True,
        max_hold_s: float = 1.0,
    ) -> None:
        self._sensors[name] = RegisteredSensor(
            name=name,
            buffer=buffer,
            tolerance_s=max(0.001, float(tolerance_ms) / 1000.0),
            allow_hold=allow_hold,
            max_hold_s=max(0.0, float(max_hold_s)),
        )
        self._stats.setdefault(name, {"new": 0, "hold": 0, "skip": 0})

    def unregister_sensor(self, name: str) -> None:
        self._sensors.pop(name, None)
        self._last_matched_sample.pop(name, None)
        self._last_decoded_data.pop(name, None)
        self._last_data_ts.pop(name, None)
        self._stats.pop(name, None)

    def set_master_sensor(self, master_sensor: str) -> None:
        self.master_sensor = str(master_sensor or "").strip()
        self.last_master_ts = None

    def reset_episode_state(self) -> None:
        """Full reset for starting a fresh recording session."""
        self.last_slot_t: Optional[float] = None
        self.last_master_ts: Optional[float] = None
        self._last_matched_sample: Dict[str, BufferSample] = {}
        self._last_decoded_data: Dict[str, Any] = {}
        self._last_data_ts: Dict[str, float] = {}
        self._stats: Dict[str, Dict[str, int]] = {
            name: {"new": 0, "hold": 0, "skip": 0} for name in self._sensors
        }

    def reset_for_split(self) -> None:
        """Reset per-episode counters while keeping continuity state across seamless auto-splits."""
        self._stats = {name: {"new": 0, "hold": 0, "skip": 0} for name in self._sensors}

    def get_stats_snapshot(self) -> Dict[str, Dict[str, int]]:
        return {k: dict(v) for k, v in self._stats.items()}

    def _select_slot_time(self, clock_now: float) -> Optional[tuple[float, str]]:
        """Determine a strictly monotonic slot timestamp, protecting against stalled master sensors."""
        master_reg = self._sensors.get(self.master_sensor)
        master_sample = master_reg.buffer.latest_sample() if master_reg is not None else None
        master_ts = master_sample.timestamp if master_sample is not None else None

        # Master is fresh if a new sample arrived whose timestamp is strictly advancing
        # and within reasonable wall-clock proximity (so cross-sensor timestamps align).
        master_fresh = (
            master_ts is not None
            and (self.last_master_ts is None or master_ts > self.last_master_ts + 1e-6)
            and (self.last_slot_t is None or master_ts > self.last_slot_t + 1e-6)
            and abs(clock_now - master_ts) <= max(1.0, 3.0 * self.period_s)
        )

        if master_fresh and master_ts is not None:
            if self.last_slot_t is not None and (master_ts - self.last_slot_t) < 0.4 * self.period_s:
                return None
            self.last_master_ts = master_ts
            return master_ts, self.master_sensor

        if not self.fallback_to_clock:
            return None

        if self.last_slot_t is not None:
            if clock_now <= self.last_slot_t + 1e-6:
                return None
            if (clock_now - self.last_slot_t) < 0.5 * self.period_s:
                return None

        return clock_now, "clock"

    def step(self, clock_now: float, explicit_slot_time: Optional[float] = None) -> Optional[AlignedFrame]:
        """Produce one aligned multi-sensor frame or None if monotonic/period guard blocks it."""
        if explicit_slot_time is not None:
            if self.last_slot_t is not None and explicit_slot_time <= self.last_slot_t + 1e-6:
                return None
            slot_t = float(explicit_slot_time)
            anchor = "explicit"
        else:
            chosen = self._select_slot_time(clock_now)
            if chosen is None:
                return None
            slot_t, anchor = chosen

        self.last_slot_t = slot_t
        aligned: Dict[str, AlignedSensorValue] = {}

        for name, spec in self._sensors.items():
            stat = self._stats.setdefault(name, {"new": 0, "hold": 0, "skip": 0})
            prev_sample = self._last_matched_sample.get(name)
            min_ts = prev_sample.timestamp if (not spec.allow_hold and prev_sample is not None) else None
            sample = spec.buffer.find_nearest(slot_t, spec.tolerance_s, min_exclusive_ts=min_ts)

            if sample is not None:
                is_same = prev_sample is sample or (
                    prev_sample is not None and abs(prev_sample.timestamp - sample.timestamp) < 1e-9
                )
                decoded = sample.decode()
                self._last_matched_sample[name] = sample
                self._last_decoded_data[name] = decoded
                self._last_data_ts[name] = sample.timestamp
                offset_ms = (sample.timestamp - slot_t) * 1000.0

                if is_same and spec.allow_hold:
                    stat["hold"] += 1
                    aligned[name] = AlignedSensorValue(
                        status="hold", timestamp=sample.timestamp, offset_ms=offset_ms, data=decoded
                    )
                elif is_same and not spec.allow_hold:
                    stat["skip"] += 1
                    aligned[name] = AlignedSensorValue(
                        status="skip", timestamp=0.0, offset_ms=0.0, data=None
                    )
                else:
                    stat["new"] += 1
                    aligned[name] = AlignedSensorValue(
                        status="new", timestamp=sample.timestamp, offset_ms=offset_ms, data=decoded
                    )
            else:
                prev_ts = self._last_data_ts.get(name)
                can_hold = (
                    spec.allow_hold
                    and name in self._last_decoded_data
                    and prev_ts is not None
                    and 0.0 <= (slot_t - prev_ts) <= spec.max_hold_s
                )
                if can_hold and prev_ts is not None:
                    stat["hold"] += 1
                    aligned[name] = AlignedSensorValue(
                        status="hold",
                        timestamp=prev_ts,
                        offset_ms=(prev_ts - slot_t) * 1000.0,
                        data=self._last_decoded_data[name],
                    )
                else:
                    stat["skip"] += 1
                    aligned[name] = AlignedSensorValue(
                        status="skip", timestamp=0.0, offset_ms=0.0, data=None
                    )

        return AlignedFrame(slot_time=slot_t, anchor_source=anchor, sensors=aligned)
