"""Standalone direct V4L2 / USB / GMSL camera capture collector (`/dev/video*`).

Used when running `agv_data_loop` completely independently without any ROS2 camera driver node.
Supports optional camera intrinsics undistortion (`fx, fy, cx, cy` + `dist_coeffs`),
uniform/solid-green dead-frame detection (common on unconnected Miivii GMSL2 ports),
and parallel multi-port hardware probing.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import CameraSpec
from ..core.png_utils import resize_rgb_nearest
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector, RateMeter
from .miivii_sync import (
    DEFAULT_SYNC_DEVICE,
    MiiviiSyncOutMonitor,
    clock_monotonic_raw_s,
    get_miivii_sync_monitor,
    read_tegra_clocksource_offset_ns,
    resolve_v4l2_eof_realtime_s,
    should_retrieve_on_sync_grid,
)


_GMSL_NAME_TOKENS = ("max9296", "vi-output", "gmsl", "tegra-video")


def read_v4l2_device_name(device: Any) -> str:
    """Read human-readable V4L2 device name from `/sys/class/video4linux/<dev>/name` on Linux."""
    if os.name == "nt":
        return ""
    dev_str = str(device or "").strip()
    if dev_str.isdigit():
        base = f"video{dev_str}"
    elif dev_str.startswith("/dev/"):
        base = os.path.basename(dev_str)
    else:
        return ""
    sys_path = f"/sys/class/video4linux/{base}/name"
    try:
        with open(sys_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return ""


def _is_gmsl_vi_device(device_name: str) -> bool:
    low = str(device_name or "").lower()
    return any(tok in low for tok in _GMSL_NAME_TOKENS)


def _video_dev_sort_key(path: str) -> tuple[int, str]:
    m = re.search(r"video(\d+)$", path)
    return (int(m.group(1)), path) if m else (10_000, path)


def list_v4l2_devices(max_devices: int = 8) -> List[Dict[str, str]]:
    """Enumerate Linux `/dev/video*` capture nodes sorted by numeric device index."""
    if os.name == "nt":
        return []
    paths = sorted(glob.glob("/dev/video*"), key=_video_dev_sort_key)
    if max_devices > 0:
        paths = paths[: int(max_devices)]
    return [{"path": p, "name": read_v4l2_device_name(p)} for p in paths]


def frame_signal_stats(frame: np.ndarray, std_thresh: float = 1.5, is_bgr: bool = True) -> Dict[str, Any]:
    """Compute fast subsampled RGB mean/std and detect unconnected solid-color dead frames.

    Unconnected Miivii GMSL2 ports return `ok=True` with a solid green frame (`RGB=[0, 154, 0], std=0`).
    """
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim < 2:
        return {
            "is_dead": True,
            "reason": "空帧",
            "rgb_mean": [0.0, 0.0, 0.0],
            "rgb_std": [0.0, 0.0, 0.0],
            "max_std": 0.0,
        }

    step_y = 16 if arr.shape[0] >= 32 else 1
    step_x = 16 if arr.shape[1] >= 32 else 1
    sub = arr[::step_y, ::step_x]
    if sub.ndim == 2:
        val_mean = float(np.mean(sub))
        val_std = float(np.std(sub))
        rgb_mean = [round(val_mean, 1)] * 3
        rgb_std = [round(val_std, 1)] * 3
        max_std = val_std
    else:
        sub3 = sub[:, :, :3]
        if is_bgr:
            sub3 = sub3[:, :, ::-1]
        sub_f = sub3.astype(np.float32, copy=False)
        means = np.mean(sub_f, axis=(0, 1))
        stds = np.std(sub_f, axis=(0, 1))
        rgb_mean = [round(float(x), 1) for x in means]
        rgb_std = [round(float(x), 1) for x in stds]
        max_std = float(np.max(stds))

    is_dead = max_std < float(std_thresh)
    if is_dead:
        r_m, g_m, b_m = rgb_mean
        if g_m >= 90.0 and r_m <= 20.0 and b_m <= 20.0:
            reason = "纯绿无信号帧(未接相机)"
        elif max(rgb_mean) <= 5.0:
            reason = "纯黑无信号帧(未接相机/遮挡)"
        else:
            reason = "纯色无有效画面"
    else:
        reason = "正常实拍画面"

    return {
        "is_dead": is_dead,
        "reason": reason,
        "rgb_mean": rgb_mean,
        "rgb_std": rgb_std,
        "max_std": round(max_std, 2),
    }


def is_uniform_dead_frame(frame: np.ndarray, std_thresh: float = 1.5, is_bgr: bool = True) -> bool:
    """Return True if a frame is spatially uniform (e.g. solid green/black dead GMSL2 output)."""
    return bool(frame_signal_stats(frame, std_thresh=std_thresh, is_bgr=is_bgr)["is_dead"])


def _probe_single_v4l2_device(path: str, dev_name: str, std_thresh: float = 1.5) -> Dict[str, Any]:
    t0 = time.monotonic()
    try:
        import cv2  # type: ignore
    except Exception as exc:
        return {
            "path": path,
            "name": dev_name,
            "opened": False,
            "has_signal": False,
            "res": "",
            "rgb_mean": None,
            "rgb_std": None,
            "in_use_by": "",
            "reason": f"未安装 OpenCV ({exc})",
            "probe_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    cap = None
    try:
        v4l2_backend = getattr(cv2, "CAP_V4L2", None)
        if v4l2_backend is not None and path.startswith("/dev/video"):
            cap = cv2.VideoCapture(path, v4l2_backend)
        else:
            cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return {
                "path": path,
                "name": dev_name,
                "opened": False,
                "has_signal": False,
                "res": "",
                "rgb_mean": None,
                "rgb_std": None,
                "in_use_by": "",
                "reason": "无法打开设备(可能被其他进程占用)",
                "probe_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
        ok, frame = cap.read()
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if not ok or frame is None:
            return {
                "path": path,
                "name": dev_name,
                "opened": True,
                "has_signal": False,
                "res": "",
                "rgb_mean": None,
                "rgb_std": None,
                "in_use_by": "",
                "reason": "取帧超时/无画面",
                "probe_ms": dt_ms,
            }
        h, w = int(frame.shape[0]), int(frame.shape[1])
        stats = frame_signal_stats(frame, std_thresh=std_thresh, is_bgr=True)
        return {
            "path": path,
            "name": dev_name,
            "opened": True,
            "has_signal": not stats["is_dead"],
            "res": f"{w}x{h}",
            "rgb_mean": stats["rgb_mean"],
            "rgb_std": stats["rgb_std"],
            "in_use_by": "",
            "reason": stats["reason"],
            "probe_ms": dt_ms,
        }
    except Exception as exc:
        return {
            "path": path,
            "name": dev_name,
            "opened": False,
            "has_signal": False,
            "res": "",
            "rgb_mean": None,
            "rgb_std": None,
            "in_use_by": "",
            "reason": f"{type(exc).__name__}: {exc}",
            "probe_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def probe_v4l2_devices(
    devices: Optional[Sequence[str]] = None,
    active_collectors: Optional[Dict[str, "V4l2CameraCollector"]] = None,
    max_devices: int = 8,
    max_workers: int = 8,
    std_thresh: float = 1.5,
) -> List[Dict[str, Any]]:
    """Probe V4L2 `/dev/video*` ports in parallel while reusing already-open collectors.

    Probing unconnected Miivii GMSL2 ports sequentially takes ~5s per port (40s for 8 ports);
    running them in parallel completes all 8 ports in ~5-6s without conflicting with active streams.
    """
    if devices is not None:
        dev_entries = [{"path": str(d), "name": read_v4l2_device_name(d)} for d in devices]
    else:
        dev_entries = list_v4l2_devices(max_devices=max_devices)

    active_by_path: Dict[str, tuple[str, V4l2CameraCollector]] = {}
    for cam_name, col in (active_collectors or {}).items():
        dev_path = str(col.spec.device or "").strip()
        if dev_path.isdigit():
            dev_path = f"/dev/video{dev_path}"
        if dev_path:
            active_by_path[dev_path] = (cam_name, col)

    results: List[Dict[str, Any]] = []
    to_probe: List[Dict[str, str]] = []
    for ent in dev_entries:
        path = ent["path"]
        if path in active_by_path:
            cam_name, col = active_by_path[path]
            st = col.status()
            has_sig = bool(st.get("opened") and st.get("signal_ok"))
            reason = "正在实拍采集" if has_sig else (str(st.get("last_error") or "") or "已打开但无有效画面")
            results.append(
                {
                    "path": path,
                    "name": ent["name"] or str(st.get("device_name") or ""),
                    "opened": bool(st.get("opened")),
                    "has_signal": has_sig,
                    "res": str(st.get("actual_resolution") or ""),
                    "rgb_mean": st.get("rgb_mean"),
                    "rgb_std": st.get("rgb_std"),
                    "in_use_by": cam_name,
                    "reason": reason,
                    "probe_ms": 0.0,
                }
            )
        else:
            to_probe.append(ent)

    if to_probe:
        # Pre-import cv2 once on the calling thread to avoid concurrent first-import races in worker threads
        try:
            import cv2 as _cv2_preload  # type: ignore # noqa: F401
        except Exception:
            pass
        workers = max(1, min(int(max_workers), len(to_probe)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_probe_single_v4l2_device, ent["path"], ent["name"], std_thresh)
                for ent in to_probe
            ]
            for fut in futs:
                results.append(fut.result())

    results.sort(key=lambda item: _video_dev_sort_key(str(item.get("path") or "")))
    return results


class V4l2CameraCollector(BaseCollector):
    """Captures camera frames directly via OpenCV / V4L2 device node.

    Uses lightweight `cap.grab()` + rate-limited `cap.retrieve()` so idle standby
    does not burn multi-core OpenCV CPU on 30fps software YUYV->BGR conversions,
    and rejects solid-color dead frames from unconnected GMSL2 ports.
    """

    def __init__(
        self,
        spec: CameraSpec,
        buffer: SensorRingBuffer,
        record_max_hz: float = 15.0,
        preserve_native_resolution: bool = False,
        dead_frame_std_thresh: float = 1.5,
        enable_hw_sync: bool = True,
        sync_device: str = DEFAULT_SYNC_DEVICE,
    ) -> None:
        self.spec = spec
        self.buffer = buffer
        self.record_max_hz = max(1.0, float(record_max_hz))
        self.preserve_native_resolution = bool(preserve_native_resolution)
        self.dead_frame_std_thresh = float(dead_frame_std_thresh)
        self.enable_hw_sync = bool(enable_hw_sync)
        self.sync_device = str(sync_device or DEFAULT_SYNC_DEVICE)
        self._stop_evt = threading.Event()
        self._state_lock = threading.Lock()
        self._recording_active: bool = True
        self._preview_until: float = 0.0
        self._raw_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._thread: Optional[threading.Thread] = None
        self._sync_monitor: Optional[MiiviiSyncOutMonitor] = None
        self.opened: bool = False
        self.signal_ok: bool = False
        self.device_name: str = read_v4l2_device_name(spec.device)
        self.actual_resolution: str = ""
        self.last_rgb_mean: Optional[List[float]] = None
        self.last_rgb_std: Optional[List[float]] = None
        self.last_timestamp_source: str = ""
        self.last_eof_delay_ms: Optional[float] = None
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

    def _recording_target_hz(self) -> Optional[float]:
        with self._state_lock:
            if not self._recording_active:
                return None
            return min(float(max(1, self.spec.fps)), self.record_max_hz)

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
            # Allow up to 6s so an unconnected GMSL2 port blocked in VIDIOC_DQBUF finishes cap.release() cleanly
            self._thread.join(timeout=6.0)
            self._thread = None
        self.opened = False
        self.signal_ok = False

    def _capture_loop(self) -> None:
        try:
            import cv2  # type: ignore
        except Exception as exc:
            self.last_error = f"OpenCV not installed for V4L2 capture ({exc})"
            return

        dev: Any = self.spec.device
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)

        is_gmsl = _is_gmsl_vi_device(self.device_name)
        tegra_offset_ns = read_tegra_clocksource_offset_ns() if is_gmsl else None
        sync_monitor = (
            get_miivii_sync_monitor(self.sync_device, auto_start=True)
            if (is_gmsl and self.enable_hw_sync)
            else None
        )
        self._sync_monitor = sync_monitor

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
                    self.signal_ok = False
                    self.last_error = f"无法打开设备 {self.spec.device}"
                    self._stop_evt.wait(2.5)
                    continue

                if not is_gmsl:
                    if int(self.spec.width) > 0:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.spec.width))
                    if int(self.spec.height) > 0:
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.spec.height))
                    cap.set(cv2.CAP_PROP_FPS, float(self.spec.fps))
                buf_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
                if buf_prop is not None:
                    try:
                        # GMSL VI 设 2 块缓冲避免 cap.retrieve() 耗时 ~4ms 时丢失下一帧 DMA，
                        # 实测零额外队列滞后（pos_ms 与 grab 差 ~0.16 ms）；普通 USB 保持 1。
                        cap.set(buf_prop, 2 if is_gmsl else 1)
                    except Exception:
                        pass
                pos_prop = getattr(cv2, "CAP_PROP_POS_MSEC", None)

                self.opened = True
                self.last_error = ""
                last_retrieve_mono = 0.0
                last_sync_slot: Optional[int] = None
                last_retrieved_trig_ts: Optional[float] = None

                while not self._stop_evt.is_set():
                    ok = cap.grab()
                    if not ok:
                        self.signal_ok = False
                        self.last_error = f"取帧失败/超时 ({self.spec.device})"
                        self._stop_evt.wait(0.05)
                        continue

                    # 在 cap.grab() (底层 VIDIOC_DQBUF) 返回瞬间锁定内核帧尾时刻，
                    # 彻底剥离 cap.retrieve() 软件转码 (UYVY->BGR) 及 Python 调度滞后。
                    now_mono = time.monotonic()
                    grab_real = time.time()
                    grab_mono_raw = clock_monotonic_raw_s()
                    pos_msec = 0.0
                    if pos_prop is not None:
                        try:
                            pos_msec = float(cap.get(pos_prop) or 0.0)
                        except Exception:
                            pos_msec = 0.0
                    eof_real = resolve_v4l2_eof_realtime_s(
                        pos_msec=pos_msec,
                        grab_realtime_s=grab_real,
                        grab_mono_raw_s=grab_mono_raw,
                        grab_mono_s=now_mono,
                        tegra_offset_ns=tegra_offset_ns,
                    )

                    ts = eof_real
                    ts_source = "v4l2_eof"
                    eof_delay_ms: Optional[float] = None
                    if sync_monitor is not None:
                        matched_ts, match_src = sync_monitor.match(eof_real)
                        if matched_ts is not None:
                            ts = matched_ts
                            ts_source = match_src
                            eof_delay_ms = round((eof_real - matched_ts) * 1000.0, 2)

                    rec_hz = self._recording_target_hz()
                    if rec_hz is None:
                        last_sync_slot = None
                    min_interval = self._target_retrieve_interval_s(now_mono)
                    next_sync_slot = last_sync_slot
                    if self.signal_ok:
                        self._raw_rate.tick(now_mono)
                        if (
                            rec_hz is not None
                            and sync_monitor is not None
                            and ts_source.startswith("miivii_sync_out_a")
                            and rec_hz < (0.85 / max(1e-3, sync_monitor.period_s()))
                        ):
                            take, next_sync_slot = should_retrieve_on_sync_grid(
                                trig_ts=ts,
                                target_hz=rec_hz,
                                last_slot_idx=last_sync_slot,
                                last_retrieved_trig_ts=last_retrieved_trig_ts,
                                period_s=sync_monitor.period_s(),
                            )
                            if not take:
                                continue
                        elif (now_mono - last_retrieve_mono) < min_interval:
                            continue

                    ok, bgr = cap.retrieve()
                    if not ok or bgr is None:
                        self.signal_ok = False
                        self._stop_evt.wait(0.02)
                        continue
                    last_retrieve_mono = now_mono
                    last_sync_slot = next_sync_slot
                    if ts_source.startswith("miivii_sync_out_a"):
                        last_retrieved_trig_ts = ts
                    self.last_timestamp_source = ts_source
                    self.last_eof_delay_ms = eof_delay_ms

                    h, w = int(bgr.shape[0]), int(bgr.shape[1])
                    self.actual_resolution = f"{w}x{h}"
                    stats = frame_signal_stats(
                        bgr, std_thresh=self.dead_frame_std_thresh, is_bgr=True
                    )
                    self.last_rgb_mean = stats["rgb_mean"]
                    self.last_rgb_std = stats["rgb_std"]
                    if stats["is_dead"]:
                        self.signal_ok = False
                        self.last_error = f"{stats['reason']} ({self.spec.device})"
                        self._stop_evt.wait(0.5)
                        continue

                    if not self.signal_ok:
                        self._raw_rate.tick(now_mono)
                    self.signal_ok = True
                    self.last_error = ""

                    def _decode_bgr(frame_bgr: np.ndarray) -> np.ndarray:
                        rgb = frame_bgr[:, :, ::-1]
                        if map1 is not None and map2 is not None:
                            resized = resize_rgb_nearest(rgb, self.spec.width, self.spec.height)
                            return cv2.remap(resized, map1, map2, cv2.INTER_LINEAR)
                        if self.preserve_native_resolution:
                            return np.ascontiguousarray(rgb, dtype=np.uint8)
                        return resize_rgb_nearest(rgb, self.spec.width, self.spec.height)

                    res_str = (
                        f"{w}x{h}"
                        if self.preserve_native_resolution
                        else f"{self.spec.width}x{self.spec.height}"
                    )
                    self.buffer.push(
                        timestamp=ts,
                        payload=bgr,
                        decoder=_decode_bgr,
                        summary={
                            "source": "v4l2",
                            "device": str(self.spec.device),
                            "res": res_str,
                            "ts_source": ts_source,
                        },
                    )
            except Exception as exc:
                self.opened = False
                self.signal_ok = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._stop_evt.wait(2.5)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                self.opened = False
                self.signal_ok = False

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.spec.name,
            "device": self.spec.device,
            "device_name": self.device_name,
            "opened": self.opened,
            "signal_ok": self.signal_ok,
            "actual_resolution": self.actual_resolution,
            "rgb_mean": self.last_rgb_mean,
            "rgb_std": self.last_rgb_std,
            "hz": round(self.raw_hz(), 2),
            "timestamp_source": self.last_timestamp_source,
            "eof_delay_ms": self.last_eof_delay_ms,
            "last_error": self.last_error,
        }
        if self._sync_monitor is not None:
            out["hw_sync"] = self._sync_monitor.status()
        return out
