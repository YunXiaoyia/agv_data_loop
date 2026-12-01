"""Standalone direct V4L2 / USB / GMSL camera capture collector (`/dev/video*`).

Used when running `agv_data_loop` completely independently without any ROS2 camera driver node.
Supports optional camera intrinsics undistortion (`fx, fy, cx, cy` + `dist_coeffs`).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from ..config import CameraSpec
from ..core.png_utils import resize_rgb_nearest
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector, RateMeter


class V4l2CameraCollector(BaseCollector):
    """Captures camera frames directly via OpenCV / V4L2 device node.

    Uses lightweight `cap.grab()` + rate-limited `cap.retrieve()` so idle standby
    does not burn multi-core OpenCV CPU on 30fps software YUYV->BGR conversions.
    """

    def __init__(
        self,
        spec: CameraSpec,
        buffer: SensorRingBuffer,
        record_max_hz: float = 15.0,
        preserve_native_resolution: bool = False,
    ) -> None:
        self.spec = spec
        self.buffer = buffer
        self.record_max_hz = max(1.0, float(record_max_hz))
        self.preserve_native_resolution = bool(preserve_native_resolution)
        self._stop_evt = threading.Event()
        self._state_lock = threading.Lock()
        self._recording_active: bool = True
        self._preview_until: float = 0.0
        self._raw_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._thread: Optional[threading.Thread] = None
        self.opened: bool = False
        self.last_error: str = ""

    def raw_hz(self) -> float:
        return self._raw_rate.hz()

    def set_recording_active(self, active: bool) -> None:
        with self._state_lock:
            self._recording_active = bool(active)

    def request_preview(self, ttl_s: float = 6.0) -> None:
        deadline = time.monotonic() + max(1.0, float(ttl_s))
        with self._state_lock:
            self._preview_until = max(self._preview_until, deadline)

    def _target_retrieve_interval_s(self, now_mono: float) -> float:
        with self._state_lock:
            if self._recording_active:
                hz = min(float(max(1, self.spec.fps)), self.record_max_hz)
                return 1.0 / max(1.0, hz)
            if self._preview_until > now_mono:
                return 0.35
            return 0.5

    def start(self) -> None:
        if not self.spec.enabled or self.spec.source != "v4l2":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name=f"v4l2-{self.spec.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self.opened = False

    def _capture_loop(self) -> None:
        try:
            import cv2  # type: ignore
        except Exception as exc:
            self.last_error = f"OpenCV not installed for V4L2 capture ({exc})"
            return

        dev: Any = self.spec.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)

        map1 = map2 = None
        if self.spec.undistort and len(self.spec.intrinsics) == 4 and self.spec.dist_coeffs:
            fx, fy, cx, cy = [float(x) for x in self.spec.intrinsics]
            k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_vec = np.array(self.spec.dist_coeffs, dtype=np.float64)
            map1, map2 = cv2.initUndistortRectifyMap(
                k_mat, d_vec, None, k_mat, (self.spec.width, self.spec.height), cv2.CV_16SC2
            )

        while not self._stop_evt.is_set():
            cap = None
            try:
                v4l2_backend = getattr(cv2, "CAP_V4L2", None)
                if v4l2_backend is not None and (
                    isinstance(dev, int) or (isinstance(dev, str) and dev.startswith("/dev/video"))
                ):
                    cap = cv2.VideoCapture(dev, v4l2_backend)
                else:
                    cap = cv2.VideoCapture(dev)
                if not cap.isOpened():
                    self.opened = False
                    self.last_error = f"Cannot open device {self.spec.device}"
                    self._stop_evt.wait(2.5)
                    continue

                cap.set(cv2.CAP_PROP_FPS, float(self.spec.fps))
                self.opened = True
                self.last_error = ""
                last_retrieve_mono = 0.0

                while not self._stop_evt.is_set():
                    ok = cap.grab()
                    if not ok:
                        time.sleep(0.02)
                        continue

                    now_mono = time.monotonic()
                    self._raw_rate.tick(now_mono)
                    min_interval = self._target_retrieve_interval_s(now_mono)
                    if (now_mono - last_retrieve_mono) < min_interval:
                        continue

                    ok, bgr = cap.retrieve()
                    ts = time.time()
                    if not ok or bgr is None:
                        time.sleep(0.01)
                        continue
                    last_retrieve_mono = now_mono

                    def _decode_bgr(frame_bgr: np.ndarray) -> np.ndarray:
                        rgb = frame_bgr[:, :, ::-1]
                        if map1 is not None and map2 is not None:
                            resized = resize_rgb_nearest(rgb, self.spec.width, self.spec.height)
                            return cv2.remap(resized, map1, map2, cv2.INTER_LINEAR)
                        if self.preserve_native_resolution:
                            return np.ascontiguousarray(rgb, dtype=np.uint8)
                        return resize_rgb_nearest(rgb, self.spec.width, self.spec.height)

                    self.buffer.push(
                        timestamp=ts,
                        payload=bgr,
                        decoder=_decode_bgr,
                        summary={
                            "device": str(self.spec.device),
                            "res": f"{self.spec.width}x{self.spec.height}",
                        },
                    )
            except Exception as exc:
                self.opened = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._stop_evt.wait(2.5)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                self.opened = False

    def status(self) -> Dict[str, Any]:
        return {
            "name": self.spec.name,
            "device": self.spec.device,
            "opened": self.opened,
            "last_error": self.last_error,
        }
