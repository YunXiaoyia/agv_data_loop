"""Zero-hardware black placeholder camera collector (`source: "mock_black"`).

Used when physical cameras are temporarily unplugged on a vehicle so the closed-loop
recorder still emits schema-compatible multi-camera MP4 files alongside live CAN/LiDAR
data without launching ROS2 camera drivers or consuming V4L2/GPU resources.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CameraSpec
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector


class MockBlackCameraCollector(BaseCollector):
    """Pushes shared read-only all-black RGB frames into configured `mock_black` camera buffers."""

    def __init__(
        self,
        cameras: Sequence[CameraSpec],
        camera_buffers: Dict[str, SensorRingBuffer],
        record_hz: float = 10.0,
        idle_hz: float = 2.0,
        output_width: int = 0,
        output_height: int = 0,
    ) -> None:
        self.cameras: List[CameraSpec] = [
            c for c in cameras if c.enabled and str(c.source).strip().lower() == "mock_black"
        ]
        self.camera_buffers = camera_buffers
        self.record_hz = max(1.0, float(record_hz))
        self.idle_hz = max(1.0, min(self.record_hz, float(idle_hz)))
        self.output_width = max(0, int(output_width))
        self.output_height = max(0, int(output_height))

        # Share one immutable zero-filled RGB buffer per distinct (height, width)
        self._frames_by_shape: Dict[Tuple[int, int], np.ndarray] = {}
        self._shape_by_cam: Dict[str, Tuple[int, int]] = {}
        for cam in self.cameras:
            w = self.output_width if self.output_width > 0 else int(cam.width)
            h = self.output_height if self.output_height > 0 else int(cam.height)
            shape = (h, w)
            self._shape_by_cam[cam.name] = shape
            if shape not in self._frames_by_shape:
                arr = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
                arr.setflags(write=False)
                self._frames_by_shape[shape] = arr

        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._state_lock = threading.Lock()
        self._recording_active: bool = False
        self._thread: Optional[threading.Thread] = None

    def _push_once(self, ts: Optional[float] = None) -> None:
        now = float(ts) if ts is not None else time.time()
        for cam in self.cameras:
            buf = self.camera_buffers.get(cam.name)
            if buf is None:
                continue
            shape = self._shape_by_cam[cam.name]
            frame = self._frames_by_shape[shape]
            buf.push(
                timestamp=now,
                payload=frame,
                decoder=None,
                summary={
                    "source": "mock_black",
                    "mode": "全黑模拟",
                    "res": f"{shape[1]}x{shape[0]}",
                },
            )

    def set_recording_active(self, active: bool) -> None:
        with self._state_lock:
            changed = self._recording_active != bool(active)
            self._recording_active = bool(active)
        if active:
            self._push_once()
        if changed:
            self._wake_evt.set()

    def start(self) -> None:
        if not self.cameras:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._wake_evt.clear()
        self._push_once()
        self._thread = threading.Thread(
            target=self._run_loop, name="mock-black-cam", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def _run_loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop_evt.is_set():
            with self._state_lock:
                rate = self.record_hz if self._recording_active else self.idle_hz
            period = 1.0 / rate
            now_mono = time.monotonic()
            wait_s = next_t - now_mono
            if wait_s > 0.0:
                if self._wake_evt.wait(timeout=min(wait_s, 0.25)):
                    self._wake_evt.clear()
                    next_t = time.monotonic()
                continue
            self._push_once()
            next_t = max(now_mono, next_t + period)

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            active = self._recording_active
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "recording_active": active,
            "cameras": [c.name for c in self.cameras],
            "record_hz": self.record_hz,
            "idle_hz": self.idle_hz,
        }
