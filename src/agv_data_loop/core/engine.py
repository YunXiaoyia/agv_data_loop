"""Top-level AGV Data Closed-Loop Engine orchestrating collectors, alignment, catalog, and upload."""

from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..catalog.sqlite_store import SQLiteEpisodeStore, normalize_tags
from ..collectors.base import BaseCollector
from ..collectors.can_chassis import ChassisCanCollector
from ..collectors.can_ins_rtk import InsRtkCanCollector
from ..collectors.can_manager import bring_up_can_interfaces, inspect_can_status
from ..collectors.mock_camera import MockBlackCameraCollector
from ..collectors.perception_launcher import PerceptionLauncher
from ..collectors.raw_can_recorder import RawCanSidecarCollector
from ..collectors.ros2_std_bridge import (
    Ros2StdBridgeCollector,
    decode_ros_compressed_image_msg,
    decode_ros_image_msg,
)
from ..collectors.sim_generator import SimVehicleCollector
from ..collectors.v4l2_camera import V4l2CameraCollector, probe_v4l2_devices
from ..config import (
    VALID_CAMERA_SOURCES,
    AppConfig,
    _normalize_camera_overrides,
    apply_user_settings,
    find_project_root,
)
from ..uploader.manager import UploadManager
from .aligner import MultiSensorAligner
from .episode_manager import ActiveEpisodeRecorder
from .png_utils import encode_rgb_to_jpeg, encode_rgb_to_png, resize_rgb_nearest
from .ring_buffer import SensorRingBuffer
from .video_writer import is_image_sequence_backend


class DataLoopEngine:
    """Unified runtime controller used by both the Web Console UI and CLI."""

    def __init__(self, cfg: AppConfig, base_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.base_dir = base_dir or find_project_root()

        storage_root = self.cfg.storage.resolved_root(self.base_dir)
        storage_root.mkdir(parents=True, exist_ok=True)
        db_path = self.cfg.storage.resolved_db_path(self.base_dir)

        self.store = SQLiteEpisodeStore(db_path)
        self.upload_manager = UploadManager(self.cfg, self.store, base_dir=self.base_dir)
        self.perception_launcher = PerceptionLauncher(self.cfg, base_dir=self.base_dir)

        # Initialize ring buffers
        self.buffers: Dict[str, SensorRingBuffer] = {}
        self.camera_buffers: Dict[str, SensorRingBuffer] = {}
        self.lidar_buffers: Dict[str, SensorRingBuffer] = {}

        if cfg.can_chassis.enabled:
            self.buffers["chassis"] = SensorRingBuffer("chassis", "can_chassis", maxlen=600)
            self.buffers["arm"] = SensorRingBuffer("arm", "can_arm", maxlen=600)
            self.buffers["action_cmd"] = SensorRingBuffer("action_cmd", "can_action_cmd", maxlen=600)

        if cfg.can_ins.enabled:
            self.buffers["imu"] = SensorRingBuffer("imu", "can_imu", maxlen=600)
            self.buffers["rtk"] = SensorRingBuffer("rtk", "can_rtk", maxlen=600)
            if cfg.can_ins.compute_localization:
                self.buffers["localization"] = SensorRingBuffer(
                    "localization", "can_localization", maxlen=600
                )

        for cam in cfg.enabled_cameras():
            cbuf = SensorRingBuffer(cam.name, "camera", maxlen=12)
            self.buffers[cam.name] = cbuf
            self.camera_buffers[cam.name] = cbuf

        for lid in cfg.enabled_lidars():
            lbuf = SensorRingBuffer(lid.name, "lidar", maxlen=12)
            self.buffers[lid.name] = lbuf
            self.lidar_buffers[lid.name] = lbuf

        # Initialize multi-sensor aligner
        self.aligner = MultiSensorAligner(
            rate_hz=cfg.alignment.rate_hz,
            master_sensor=cfg.effective_master_sensor(),
            fallback_to_clock=cfg.alignment.fallback_to_clock,
        )
        self._register_aligner_sensors()

        # Initialize collectors
        self.collectors: List[BaseCollector] = []
        self.chassis_collector: Optional[ChassisCanCollector] = None
        self.ins_collector: Optional[InsRtkCanCollector] = None
        self.raw_can_collector: Optional[RawCanSidecarCollector] = None
        self.ros2_collector: Optional[Ros2StdBridgeCollector] = None
        self.v4l2_collectors: Dict[str, V4l2CameraCollector] = {}
        self.mock_camera_collector: Optional[MockBlackCameraCollector] = None
        self.sim_collector: Optional[SimVehicleCollector] = None

        use_hw_sockets = not cfg.simulation_mode
        if cfg.can_chassis.enabled:
            self.chassis_collector = ChassisCanCollector(
                cfg.can_chassis,
                self.buffers["chassis"],
                self.buffers["arm"],
                enable_socket=use_hw_sockets,
                action_cmd_buffer=self.buffers.get("action_cmd"),
            )
            if use_hw_sockets:
                self.chassis_collector.set_recording_active(False)
            self.collectors.append(self.chassis_collector)

        if cfg.can_ins.enabled:
            self.ins_collector = InsRtkCanCollector(
                cfg.can_ins,
                self.buffers["imu"],
                self.buffers["rtk"],
                self.buffers.get("localization"),
                enable_socket=use_hw_sockets,
            )
            if use_hw_sockets:
                self.ins_collector.set_recording_active(False)
            self.collectors.append(self.ins_collector)

        raw_can_specs = self._raw_can_channel_specs()
        if cfg.alignment.enable_raw_can and raw_can_specs:
            self.raw_can_collector = RawCanSidecarCollector(
                channel_specs=raw_can_specs,
                enable_socket=use_hw_sockets,
            )
            self.collectors.append(self.raw_can_collector)

        if cfg.simulation_mode:
            self.sim_collector = SimVehicleCollector(
                chassis_collector=self.chassis_collector,
                ins_collector=self.ins_collector,
                cameras=cfg.enabled_cameras(),
                lidars=cfg.enabled_lidars(),
                camera_buffers=self.camera_buffers,
                lidar_buffers=self.lidar_buffers,
                raw_can_collector=self.raw_can_collector,
            )
            self.collectors.append(self.sim_collector)
        else:
            keep_native_res = self._keep_native_camera_resolution()
            ros_cams = [c for c in cfg.enabled_cameras() if c.source == "ros2"]
            ros_lids = [l for l in cfg.enabled_lidars() if l.source == "ros2"]
            if ros_cams or ros_lids:
                discovered_ws = [
                    Path(w["path"]) for w in self.perception_launcher._get_discovered()
                ]
                self.ros2_collector = Ros2StdBridgeCollector(
                    ros2_rmw=cfg.ros2_rmw,
                    cameras=ros_cams,
                    lidars=ros_lids,
                    camera_buffers=self.camera_buffers,
                    lidar_buffers=self.lidar_buffers,
                    preserve_native_resolution=keep_native_res,
                    extra_workspaces=discovered_ws,
                    extra_probe_topics={c.name: c.topic for c in cfg.cameras if c.topic},
                )
                self.collectors.append(self.ros2_collector)

            for cam in cfg.enabled_cameras():
                if cam.source == "v4l2":
                    vcol = V4l2CameraCollector(
                        cam,
                        self.camera_buffers[cam.name],
                        record_max_hz=max(12.0, cfg.alignment.rate_hz * 1.5),
                        preserve_native_resolution=keep_native_res,
                    )
                    vcol.set_recording_active(False)
                    self.v4l2_collectors[cam.name] = vcol
                    self.collectors.append(vcol)

            mock_cams = [c for c in cfg.enabled_cameras() if c.source == "mock_black"]
            if mock_cams:
                self.mock_camera_collector = MockBlackCameraCollector(
                    cameras=mock_cams,
                    camera_buffers=self.camera_buffers,
                    record_hz=cfg.alignment.rate_hz,
                    idle_hz=2.0,
                    output_width=cfg.alignment.video_width,
                    output_height=cfg.alignment.video_height,
                )
                self.collectors.append(self.mock_camera_collector)

        # Recording & finalization threads
        self._rec_lock = threading.Lock()
        self._camera_lock = threading.RLock()
        self._reconfiguring_cameras: bool = False
        self._started: bool = False
        self._active_recorder: Optional[ActiveEpisodeRecorder] = None
        self._finalize_queue: "queue.Queue[Optional[Tuple[ActiveEpisodeRecorder, Dict[str, Any], Optional[threading.Event], List[Any]]]]" = queue.Queue()
        self._stop_evt = threading.Event()
        self._tick_thread: Optional[threading.Thread] = None
        self._finalize_thread: Optional[threading.Thread] = None
        self._auto_bringup_thread: Optional[threading.Thread] = None
        self._bringup_lock = threading.Lock()
        self._bringup_state: Dict[str, Any] = {
            "running": False,
            "last_finished_mono": 0.0,
            "ok": True,
            "message": "",
        }
        self._preview_cache: Dict[Tuple[str, str], Tuple[float, bytes]] = {}
        self._last_finalized_episode: Optional[Dict[str, Any]] = None
        self._last_camera_probe: Optional[Dict[str, Any]] = None

    def _keep_native_camera_resolution(self) -> bool:
        raw_image_mode = is_image_sequence_backend(self.cfg.alignment.video_backend)
        return (
            raw_image_mode
            or float(self.cfg.alignment.keyframe_interval_s) > 0.0
            or int(self.cfg.alignment.video_width) > 0
            or int(self.cfg.alignment.video_height) > 0
        )

    def _register_aligner_sensors(self) -> None:
        if "chassis" in self.buffers:
            self.aligner.register_sensor(
                "chassis", self.buffers["chassis"], self.cfg.can_chassis.tolerance_ms, allow_hold=True
            )
            self.aligner.register_sensor(
                "arm", self.buffers["arm"], self.cfg.can_chassis.tolerance_ms, allow_hold=True
            )
        if "action_cmd" in self.buffers:
            self.aligner.register_sensor(
                "action_cmd",
                self.buffers["action_cmd"],
                self.cfg.can_chassis.tolerance_ms,
                allow_hold=True,
                max_hold_s=0.35,
            )
        if "imu" in self.buffers:
            self.aligner.register_sensor(
                "imu", self.buffers["imu"], self.cfg.can_ins.tolerance_ms, allow_hold=True
            )
            self.aligner.register_sensor(
                "rtk", self.buffers["rtk"], self.cfg.can_ins.tolerance_ms, allow_hold=True
            )
        if "localization" in self.buffers:
            self.aligner.register_sensor(
                "localization", self.buffers["localization"], self.cfg.can_ins.tolerance_ms, allow_hold=True
            )
        for cam in self.cfg.enabled_cameras():
            self.aligner.register_sensor(
                cam.name, self.camera_buffers[cam.name], cam.tolerance_ms, allow_hold=True
            )
        for lid in self.cfg.enabled_lidars():
            self.aligner.register_sensor(
                lid.name, self.lidar_buffers[lid.name], lid.tolerance_ms, allow_hold=False
            )

    @property
    def episodes_dir(self) -> Path:
        return self.cfg.storage.resolved_root(self.base_dir) / "episodes"

    def start(self) -> None:
        """Start all sensor collectors, alignment loop, finalizer worker, and upload manager."""
        self._stop_evt.clear()
        self._started = True
        for col in list(self.collectors):
            col.start()

        if self._finalize_thread is None or not self._finalize_thread.is_alive():
            self._finalize_thread = threading.Thread(
                target=self._finalizer_loop, name="ep-finalizer", daemon=True
            )
            self._finalize_thread.start()

        if self._tick_thread is None or not self._tick_thread.is_alive():
            self._tick_thread = threading.Thread(
                target=self._alignment_loop, name="align-ticker", daemon=True
            )
            self._tick_thread.start()

        self.upload_manager.start()

        if (
            self.cfg.auto_bringup_sensors
            and not self.cfg.simulation_mode
            and os.name != "nt"
            and (self._auto_bringup_thread is None or not self._auto_bringup_thread.is_alive())
        ):
            self._auto_bringup_thread = threading.Thread(
                target=self._auto_bringup_loop, name="auto-sensor-bringup", daemon=True
            )
            self._auto_bringup_thread.start()

    def stop(self) -> None:
        """Gracefully finalize any active recording and stop all background threads."""
        if self.is_recording():
            self.stop_recording(wait=True)

        self._stop_evt.set()
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=3.0)
            self._tick_thread = None
        if self._auto_bringup_thread is not None:
            self._auto_bringup_thread.join(timeout=2.0)
            self._auto_bringup_thread = None

        self._finalize_queue.put(None)
        if self._finalize_thread is not None:
            self._finalize_thread.join(timeout=15.0)
            self._finalize_thread = None

        self._started = False
        for col in list(self.collectors):
            col.stop()

        self.perception_launcher.stop_drivers()
        self.upload_manager.stop()
        self.store.close()

    def _raw_can_channel_specs(self) -> List[Dict[str, Any]]:
        by_ch: Dict[str, Dict[str, Any]] = {}
        if self.cfg.can_chassis.enabled and self.cfg.can_chassis.channel:
            ch = str(self.cfg.can_chassis.channel).strip()
            by_ch[ch] = {
                "channel": ch,
                "roles": ["chassis"],
                "bitrate": int(self.cfg.can_chassis.bitrate),
                "protocol": str(self.cfg.can_chassis.protocol),
            }
        if self.cfg.can_ins.enabled and self.cfg.can_ins.channel:
            ch = str(self.cfg.can_ins.channel).strip()
            if ch in by_ch:
                by_ch[ch]["roles"].append("ins")
                by_ch[ch]["protocol"] = f"{by_ch[ch]['protocol']}+{self.cfg.can_ins.protocol}"
            else:
                by_ch[ch] = {
                    "channel": ch,
                    "roles": ["ins"],
                    "bitrate": int(self.cfg.can_ins.bitrate),
                    "protocol": str(self.cfg.can_ins.protocol),
                }
        return list(by_ch.values())

    def _state_buffers_map(self) -> Dict[str, SensorRingBuffer]:
        return {
            name: self.buffers[name]
            for name in ("chassis", "arm", "action_cmd", "imu", "rtk", "localization")
            if name in self.buffers
        }

    def _task_provider(self):
        if self.sim_collector is not None:
            return self.sim_collector.get_task_snapshot
        if self.ros2_collector is not None:
            return self.ros2_collector.get_task_snapshot
        return None

    def is_recording(self) -> bool:
        with self._rec_lock:
            return self._active_recorder is not None

    def _set_collectors_recording_mode(self, active: bool) -> None:
        if self.raw_can_collector is not None:
            self.raw_can_collector.set_recording_active(active)
        if not self.cfg.simulation_mode:
            if self.chassis_collector is not None:
                self.chassis_collector.set_recording_active(active)
            if self.ins_collector is not None:
                self.ins_collector.set_recording_active(active)
            for vcol in self.v4l2_collectors.values():
                vcol.set_recording_active(active)
            if self.mock_camera_collector is not None:
                self.mock_camera_collector.set_recording_active(active)
            if self.ros2_collector is not None:
                self.ros2_collector.set_recording_active(
                    active,
                    include_lidars=(self.cfg.alignment.record_mode != "vla_only"),
                )

    def start_recording(self, note: str = "", tags: Any = None) -> Dict[str, Any]:
        with self._rec_lock:
            if self._reconfiguring_cameras:
                return {
                    "ok": False,
                    "error": "正在切换相机通道配置，请稍候 1 秒后再开始采集。",
                }
            if self._active_recorder is not None:
                return {
                    "ok": True,
                    "already_recording": True,
                    "episode_id": self._active_recorder.episode_id,
                    "tags": self._active_recorder.tags,
                    "operator_note": self._active_recorder.operator_note,
                }

        # If auto_bringup_sensors is enabled and hardware channels/drivers are still down, check & start them
        if self.cfg.auto_bringup_sensors and not self.cfg.simulation_mode and os.name != "nt":
            if self._needs_sensor_bringup():
                self.ensure_sensors_ready()

        # Switch hardware collectors from low-overhead standby to full-rate capture before opening episode
        self._set_collectors_recording_mode(True)

        with self._rec_lock:
            if self._reconfiguring_cameras:
                return {
                    "ok": False,
                    "error": "正在切换相机通道配置，请稍候 1 秒后再开始采集。",
                }
            if self._active_recorder is not None:
                return {
                    "ok": True,
                    "already_recording": True,
                    "episode_id": self._active_recorder.episode_id,
                    "tags": self._active_recorder.tags,
                    "operator_note": self._active_recorder.operator_note,
                }
            self.aligner.reset_episode_state()
            clean_tags = normalize_tags(tags)
            rec = ActiveEpisodeRecorder(
                self.cfg,
                self.episodes_dir,
                operator_note=note,
                tags=clean_tags,
                state_buffers=self._state_buffers_map(),
                raw_can_collector=self.raw_can_collector,
                base_dir=self.base_dir,
                task_provider=self._task_provider(),
            )
            self._active_recorder = rec
            return {
                "ok": True,
                "already_recording": False,
                "episode_id": rec.episode_id,
                "start_time": rec.created_at,
                "tags": rec.tags,
                "operator_note": rec.operator_note,
            }

    def stop_recording(self, wait: bool = True) -> Dict[str, Any]:
        with self._rec_lock:
            rec = self._active_recorder
            if rec is None:
                return {"ok": True, "was_recording": False, "episode": None}
            rec.drain_raw_streams(detach_buffers=True)
            stats = self.aligner.get_stats_snapshot()
            self._active_recorder = None

        # Immediately detach heavy ROS2 subscriptions & throttle idle CAN to save Jetson CPU/RAM
        self._set_collectors_recording_mode(False)

        done_evt = threading.Event() if wait else None
        out_box: List[Any] = []
        self._finalize_queue.put((rec, stats, done_evt, out_box))
        if done_evt is not None:
            done_evt.wait(timeout=30.0)

        ep_result = out_box[0] if out_box else None
        return {
            "ok": True,
            "was_recording": True,
            "episode": ep_result,
        }

    def mark_event(self, note: str = "operator_bookmark") -> Dict[str, Any]:
        with self._rec_lock:
            if self._active_recorder is None:
                return {"ok": False, "message": "当前未在采集中，请先点击【开始采集】"}
            self._active_recorder.mark_event(note=note)
            return {
                "ok": True,
                "episode_id": self._active_recorder.episode_id,
                "frame_idx": max(0, self._active_recorder.num_frames - 1),
                "message": f"已打标重点片段 (±{self.cfg.alignment.takeover_window_seconds:.0f}s): {note}",
            }

    def _alignment_loop(self) -> None:
        period = 1.0 / self.cfg.alignment.rate_hz
        poll_interval = min(0.01, period * 0.25)
        next_fallback = time.monotonic() + period

        while not self._stop_evt.is_set():
            now_mono = time.monotonic()
            if self._active_recorder is None:
                next_fallback = now_mono + period
                self._stop_evt.wait(min(0.05, period))
                continue

            master_ready = False
            master_name = self.aligner.master_sensor
            if master_name:
                m_buf = self.buffers.get(master_name)
                m_sample = m_buf.latest_sample() if m_buf is not None else None
                if m_sample is not None:
                    last_m = self.aligner.last_master_ts
                    last_s = self.aligner.last_slot_t
                    wall_probe = time.time()
                    # 主传感器（如硬触发 10Hz front_cam）一旦到帧立即触发对齐，
                    # 避免 100ms 盲睡与相机 ~45ms 硬件读出时刻撞相位导致误判超时回退到系统时钟。
                    if (
                        (last_m is None or m_sample.timestamp > last_m + 1e-6)
                        and (last_s is None or m_sample.timestamp > last_s + 1e-6)
                        and (last_s is None or (m_sample.timestamp - last_s) >= 0.85 * period)
                        and abs(wall_probe - m_sample.timestamp) <= max(1.0, 3.0 * period)
                    ):
                        master_ready = True

            if not master_ready and now_mono < next_fallback:
                wait_s = min(poll_interval, next_fallback - now_mono)
                self._stop_evt.wait(max(0.001, wait_s))
                continue

            wall_now = time.time()
            frame_anchor: Optional[str] = None

            with self._rec_lock:
                rec = self._active_recorder
                if rec is None:
                    next_fallback = time.monotonic() + period
                    continue

                frame = self.aligner.step(wall_now)
                if frame is not None:
                    frame_anchor = frame.anchor_source
                    rec.record_aligned_frame(frame)

                # Seamless zero-drop episode auto-splitting when reaching max_episode_seconds
                if (
                    self.cfg.alignment.max_episode_seconds > 0
                    and rec.duration_s >= self.cfg.alignment.max_episode_seconds
                ):
                    old_rec = rec
                    old_rec.drain_raw_streams(detach_buffers=True)
                    old_stats = self.aligner.get_stats_snapshot()
                    self.aligner.reset_for_split()
                    self._active_recorder = ActiveEpisodeRecorder(
                        self.cfg,
                        self.episodes_dir,
                        operator_note=old_rec.operator_note,
                        tags=old_rec.tags,
                        state_buffers=self._state_buffers_map(),
                        initial_raw_cursors=dict(old_rec._raw_cursors),
                        raw_can_collector=self.raw_can_collector,
                        initial_raw_can_cursors=dict(old_rec._raw_can_cursors),
                        base_dir=self.base_dir,
                        task_provider=self._task_provider(),
                    )
                    self._finalize_queue.put((old_rec, old_stats, None, []))

            after_mono = time.monotonic()
            if frame_anchor is not None and master_name and frame_anchor == master_name:
                # 正常由主传感器驱动出帧后，给下一帧留 1.8 个周期看门狗裕度（覆盖读出+关键帧编码抖动）
                next_fallback = after_mono + 1.8 * period
            elif frame_anchor is not None:
                # 主传感器断流进入系统时钟兜底时，严格保持 period 稳态节拍
                next_fallback = max(after_mono, next_fallback + period)
            elif not master_ready:
                next_fallback = max(after_mono + poll_interval, next_fallback + period)

    def _finalizer_loop(self) -> None:
        while True:
            item = self._finalize_queue.get()
            if item is None:
                self._finalize_queue.task_done()
                break
            rec, stats, done_evt, out_box = item
            try:
                result = rec.finalize(stats)
                if result is not None:
                    events = result.pop("events", [])
                    self.store.register_episode(result, events=events)
                    self._last_finalized_episode = result
                    if result.get("valid_status") == "VALID":
                        self.upload_manager.notify_new_episode()
                out_box.append(result)
            except Exception as exc:
                out_box.append({"error": str(exc), "episode_id": rec.episode_id})
            finally:
                if done_evt is not None:
                    done_evt.set()
                self._finalize_queue.task_done()

    def _extract_preview_rgb(self, cam_name: str, target_w: int = 320, target_h: int = 180) -> Optional[Any]:
        cbuf = self.camera_buffers.get(cam_name)
        if cbuf is None:
            return None
        if self.ros2_collector is not None:
            self.ros2_collector.request_preview(cam_name, ttl_s=6.0)
        vcol = self.v4l2_collectors.get(cam_name)
        if vcol is not None:
            vcol.request_preview(ttl_s=6.0)

        sample = cbuf.latest_sample()
        if sample is None:
            return None

        # Fast path: resize directly from raw ROS2 Image/CompressedImage to 320x180 without 640x360 intermediate
        if not sample._is_decoded:
            raw = sample.raw_payload
            if raw is not None:
                if hasattr(raw, "encoding") and hasattr(raw, "height") and hasattr(raw, "step") and hasattr(raw, "data"):
                    try:
                        return decode_ros_image_msg(raw, target_w, target_h)
                    except Exception:
                        pass
                elif hasattr(raw, "format") and hasattr(raw, "data"):
                    try:
                        return decode_ros_compressed_image_msg(raw, target_w, target_h)
                    except Exception:
                        pass

        decoded = sample.decode()
        if decoded is None:
            return None
        return resize_rgb_nearest(decoded, target_w, target_h)

    def get_camera_preview_png(self, cam_name: str) -> Optional[bytes]:
        if cam_name not in self.camera_buffers:
            return None
        now = time.monotonic()
        cache_key = (cam_name, "png")
        cached = self._preview_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < 0.45:
            if self.ros2_collector is not None:
                self.ros2_collector.request_preview(cam_name, ttl_s=6.0)
            vcol = self.v4l2_collectors.get(cam_name)
            if vcol is not None:
                vcol.request_preview(ttl_s=6.0)
            return cached[1]

        rgb = self._extract_preview_rgb(cam_name, 320, 180)
        if rgb is None:
            return None
        png = encode_rgb_to_png(rgb, compress_level=1)
        self._preview_cache[cache_key] = (now, png)
        return png

    def get_camera_preview_jpeg(self, cam_name: str) -> Optional[Tuple[bytes, str]]:
        """Return compact JPEG preview bytes (falling back to PNG when OpenCV is absent)."""
        if cam_name not in self.camera_buffers:
            return None
        now = time.monotonic()
        cache_key = (cam_name, "jpg")
        cached = self._preview_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < 0.45:
            if self.ros2_collector is not None:
                self.ros2_collector.request_preview(cam_name, ttl_s=6.0)
            vcol = self.v4l2_collectors.get(cam_name)
            if vcol is not None:
                vcol.request_preview(ttl_s=6.0)
            ctype = "image/jpeg" if cached[1].startswith(b"\xff\xd8") else "image/png"
            return cached[1], ctype

        rgb = self._extract_preview_rgb(cam_name, 320, 180)
        if rgb is None:
            return None
        jpg = encode_rgb_to_jpeg(rgb, quality=75)
        if jpg is not None:
            self._preview_cache[cache_key] = (now, jpg)
            return jpg, "image/jpeg"
        png = encode_rgb_to_png(rgb, compress_level=1)
        self._preview_cache[cache_key] = (now, png)
        return png, "image/png"

    def start_perception(self, workspace_dir: Optional[str] = None) -> Dict[str, Any]:
        if workspace_dir and workspace_dir.strip():
            apply_user_settings(
                self.cfg, {"perception_workspace_dir": workspace_dir.strip()}, persist=True
            )
        return self.perception_launcher.start_drivers(workspace_dir=workspace_dir)

    def stop_perception(self) -> Dict[str, Any]:
        return self.perception_launcher.stop_drivers()

    def bring_up_can(self) -> Dict[str, Any]:
        return bring_up_can_interfaces(self.cfg, non_interactive=True, force_reset=False)

    def can_status(self) -> Dict[str, Any]:
        return inspect_can_status(self.cfg)

    def _effective_ui_record_mode(self) -> str:
        if self.cfg.alignment.record_mode == "vla_only":
            return "vla_only"
        if self.cfg.alignment.lidar_dtype == "float32":
            return "mapping"
        return "full"

    def set_record_mode(self, mode: str) -> Dict[str, Any]:
        """Switch capture scope between 'full' (all sensors), 'vla_only' (cameras + CAN), and 'mapping' (float32)."""
        norm = str(mode or "").strip().lower()
        if norm not in ("full", "vla_only", "mapping"):
            raise ValueError(
                f"Unsupported record_mode: {mode!r} (expected 'full', 'vla_only', or 'mapping')"
            )
        if self.is_recording():
            return {
                "ok": False,
                "recording": True,
                "record_mode": self._effective_ui_record_mode(),
                "vla_only": self.cfg.alignment.record_mode == "vla_only",
                "mapping_mode": self.cfg.alignment.record_mode == "full"
                and self.cfg.alignment.lidar_dtype == "float32",
                "lidar_dtype": self.cfg.alignment.lidar_dtype,
                "message": "当前正在采集中，请先点击【结束并保存】后再切换采集模式。",
            }
        if norm == "vla_only":
            self.cfg.alignment.record_mode = "vla_only"
            self.cfg.alignment.lidar_dtype = "float16"
            msg = "已开启【仅采 VLA】模式：仅录相机与底盘/夹臂/惯导 CAN，跳过激光雷达点云（体积与负载大幅降低）。"
        elif norm == "mapping":
            self.cfg.alignment.record_mode = "full"
            self.cfg.alignment.lidar_dtype = "float32"
            msg = "已开启【建图采集】模式：全传感器采集且点云按高精度 float32 落盘。"
        else:
            self.cfg.alignment.record_mode = "full"
            self.cfg.alignment.lidar_dtype = "float16"
            msg = "已切回【全传感器】标准采集模式：录相机 + CAN + 激光雷达 (float16)。"

        return {
            "ok": True,
            "record_mode": self._effective_ui_record_mode(),
            "vla_only": self.cfg.alignment.record_mode == "vla_only",
            "mapping_mode": self.cfg.alignment.record_mode == "full"
            and self.cfg.alignment.lidar_dtype == "float32",
            "lidar_dtype": self.cfg.alignment.lidar_dtype,
            "message": msg,
        }

    def set_lidar_dtype(self, lidar_dtype: str) -> Dict[str, Any]:
        """Switch LiDAR storage precision between 'float16' (default) and 'float32' (SLAM mapping)."""
        norm = str(lidar_dtype or "").strip().lower()
        if norm not in ("float16", "float32"):
            raise ValueError(f"Unsupported lidar_dtype: {lidar_dtype!r} (expected 'float16' or 'float32')")
        if self.is_recording():
            return {
                "ok": False,
                "recording": True,
                "record_mode": self._effective_ui_record_mode(),
                "vla_only": self.cfg.alignment.record_mode == "vla_only",
                "lidar_dtype": self.cfg.alignment.lidar_dtype,
                "mapping_mode": self.cfg.alignment.record_mode == "full"
                and self.cfg.alignment.lidar_dtype == "float32",
                "message": "当前正在采集中，请先点击【结束并保存】后再切换建图采集模式。",
            }
        if norm == "float32":
            self.cfg.alignment.record_mode = "full"
        self.cfg.alignment.lidar_dtype = norm
        is_map = self.cfg.alignment.record_mode == "full" and norm == "float32"
        msg = (
            "已开启【建图采集】模式：点云按高精度 float32 落盘（适合 SLAM 建图）；日常采集再次点击可切回标准省空间模式。"
            if is_map
            else "已切回标准训练采集模式：点云按 float16 省空间落盘。"
        )
        return {
            "ok": True,
            "record_mode": self._effective_ui_record_mode(),
            "vla_only": self.cfg.alignment.record_mode == "vla_only",
            "lidar_dtype": norm,
            "mapping_mode": is_map,
            "message": msg,
        }

    def _missing_ros2_sensors(self) -> List[str]:
        now = time.time()
        missing: List[str] = []
        ros_names = [c.name for c in self.cfg.enabled_cameras() if c.source == "ros2"] + [
            l.name for l in self.cfg.active_lidars() if l.source == "ros2"
        ]
        for sname in ros_names:
            buf = self.buffers.get(sname)
            if buf is not None and buf.health_snapshot(now).get("online"):
                continue
            if self.ros2_collector is not None and self.ros2_collector.is_topic_advertised(sname):
                continue
            missing.append(sname)
        return missing

    def _needs_sensor_bringup(self) -> bool:
        if self.cfg.simulation_mode or os.name == "nt":
            return False
        can_st = inspect_can_status(self.cfg)
        if can_st.get("interfaces") and not can_st.get("all_up"):
            return True
        if self._missing_ros2_sensors():
            p_stat = self.perception_launcher.status()
            if not p_stat.get("any_managed_running"):
                return True
        return False

    def ensure_sensors_ready(self, workspace_dir: Optional[str] = None) -> Dict[str, Any]:
        """Check CAN interfaces and ROS2 camera/LiDAR drivers; start anything not yet running."""
        if self.cfg.simulation_mode:
            return {
                "ok": True,
                "simulation_mode": True,
                "message": "测试仿真传感器已全部在线",
            }
        if os.name == "nt":
            return {
                "ok": False,
                "supported": False,
                "message": "当前为 Windows 环境，物理传感器自启仅在车载 Linux 域控生效",
            }

        if not self._bringup_lock.acquire(blocking=False):
            return {
                "ok": True,
                "already_running": True,
                "message": "正在后台检查并启动车载传感器，请稍候...",
            }

        try:
            self._bringup_state["running"] = True
            msgs: List[str] = []

            # 1. Check & bring up SocketCAN interfaces (non-disruptive if already UP)
            can_st = inspect_can_status(self.cfg)
            if not can_st.get("interfaces") or can_st.get("all_up"):
                can_res: Dict[str, Any] = {"ok": True, "already_up": True, "message": "CAN 网卡已就绪"}
            else:
                can_res = bring_up_can_interfaces(self.cfg, non_interactive=True, force_reset=False)
                if can_res.get("message"):
                    msgs.append(str(can_res["message"]))

            # 2. Check & bring up ROS2 camera/LiDAR drivers if any topic is missing
            missing_ros = self._missing_ros2_sensors()
            if not missing_ros:
                perc_res: Dict[str, Any] = {"ok": True, "already_online": True, "message": "相机与雷达已在线"}
            else:
                perc_res = self.start_perception(workspace_dir=workspace_dir)
                if perc_res.get("message"):
                    msgs.append(str(perc_res["message"]))

            overall_ok = bool(can_res.get("ok")) and bool(perc_res.get("ok"))
            summary_msg = "；".join(msgs) if msgs else "全部车载传感器均已在运行"
            self._bringup_state.update(
                {
                    "running": False,
                    "last_finished_mono": time.monotonic(),
                    "ok": overall_ok,
                    "message": summary_msg,
                }
            )
            return {
                "ok": overall_ok,
                "can": can_res,
                "perception": perc_res,
                "message": summary_msg,
            }
        finally:
            self._bringup_state["running"] = False
            self._bringup_lock.release()

    def _auto_bringup_loop(self) -> None:
        # Initial 0.8s grace period so existing vehicle CAN / ROS2 topics are discovered before launching
        if self._stop_evt.wait(0.8):
            return
        res = self.ensure_sensors_ready()
        backoff_s = 15.0 if res.get("ok") else 45.0

        while not self._stop_evt.wait(backoff_s):
            if not self.is_recording() and self._needs_sensor_bringup():
                res = self.ensure_sensors_ready()
                backoff_s = 20.0 if res.get("ok") else 60.0

    def get_camera_configs(self) -> List[Dict[str, Any]]:
        """Return live status and editable configuration for every configured camera slot."""
        now = time.time()
        master_name = self.aligner.master_sensor
        out: List[Dict[str, Any]] = []
        v4l2_map = dict(self.v4l2_collectors)
        cam_bufs = dict(self.camera_buffers)

        for cam in self.cfg.cameras:
            buf = cam_bufs.get(cam.name)
            snap = buf.health_snapshot(now) if buf is not None else None
            online = bool(snap and snap.get("online"))
            standby = False
            hz = float(snap.get("hz", 0.0)) if snap else 0.0
            summary = dict(snap.get("summary") or {}) if snap else {}
            res = str(summary.get("res") or f"{cam.width}x{cam.height}")
            signal_ok = online
            device_name = ""
            last_error = ""

            if not cam.enabled:
                online = False
                signal_ok = False
            elif cam.source == "v4l2":
                vcol = v4l2_map.get(cam.name)
                if vcol is not None:
                    vst = vcol.status()
                    device_name = str(vst.get("device_name") or "")
                    last_error = str(vst.get("last_error") or "")
                    signal_ok = bool(vst.get("signal_ok"))
                    if vst.get("actual_resolution"):
                        res = str(vst["actual_resolution"])
                    if online and float(vst.get("hz", 0.0)) > hz:
                        hz = float(vst["hz"])
            elif cam.source == "ros2":
                if (
                    not online
                    and self.ros2_collector is not None
                    and self.ros2_collector.on_demand
                    and not self.ros2_collector.is_sensor_subscribed(cam.name)
                    and self.ros2_collector.is_topic_advertised(cam.name)
                ):
                    online = True
                    standby = True
                    signal_ok = True
            elif cam.source == "mock_black":
                signal_ok = online

            out.append(
                {
                    "name": cam.name,
                    "enabled": bool(cam.enabled),
                    "source": cam.source,
                    "mode": cam.source if cam.enabled else "disabled",
                    "device": cam.device,
                    "topic": cam.topic,
                    "width": int(cam.width),
                    "height": int(cam.height),
                    "fps": int(cam.fps),
                    "online": online,
                    "standby": standby,
                    "signal_ok": signal_ok,
                    "hz": round(hz, 2),
                    "res": res,
                    "device_name": device_name,
                    "last_error": last_error,
                    "is_master": bool(cam.enabled and master_name == cam.name),
                }
            )
        return out

    def update_camera_configs(
        self, cameras_update: Any, persist: bool = True
    ) -> Dict[str, Any]:
        """Hot-swap per-camera source (`v4l2`/`ros2`/`mock_black`/`disabled`) & device without restart."""
        with self._camera_lock:
            patches = _normalize_camera_overrides(cameras_update)
            if not patches:
                return {
                    "ok": True,
                    "master_sensor": self.aligner.master_sensor,
                    "cameras": self.get_camera_configs(),
                    "message": "相机配置未发生变化。",
                }

            # Validate candidate configuration against a dry-run projection before touching live collectors
            cam_by_name = {c.name: c for c in self.cfg.cameras}
            for cname in patches:
                if cname not in cam_by_name:
                    raise ValueError(f"Unknown camera name: {cname!r}")

            projected_v4l2_devs: Dict[str, str] = {}
            for cam in self.cfg.cameras:
                p = patches.get(cam.name, {})
                eff_enabled = bool(p["enabled"]) if "enabled" in p else bool(cam.enabled)
                eff_source = str(p.get("source", cam.source) or cam.source).strip().lower()
                if eff_source == "disabled":
                    eff_enabled = False
                    eff_source = cam.source
                elif eff_source not in VALID_CAMERA_SOURCES:
                    raise ValueError(
                        f"Unsupported camera source {p.get('source')!r} for {cam.name}"
                    )
                elif "source" in p and "enabled" not in p:
                    eff_enabled = True
                eff_dev = str(p.get("device", cam.device) or "").strip()
                if eff_enabled and eff_source == "v4l2":
                    if not eff_dev:
                        raise ValueError(f"V4L2 camera {cam.name} requires a valid device path")
                    norm_dev = f"/dev/video{eff_dev}" if eff_dev.isdigit() else eff_dev
                    if norm_dev in projected_v4l2_devs:
                        other = projected_v4l2_devs[norm_dev]
                        raise ValueError(
                            f"多个已启用 V4L2 相机不能绑定同一个设备节点 {norm_dev} ({other} 与 {cam.name})"
                        )
                    projected_v4l2_devs[norm_dev] = cam.name

            with self._rec_lock:
                if self._active_recorder is not None:
                    return {
                        "ok": False,
                        "recording": True,
                        "master_sensor": self.aligner.master_sensor,
                        "cameras": self.get_camera_configs(),
                        "message": "当前正在采集中，请先点击【结束并保存】后再调整相机通道。",
                    }
                self._reconfiguring_cameras = True

            try:
                old_state = {
                    c.name: (bool(c.enabled), c.source, c.device, c.topic)
                    for c in self.cfg.cameras
                }

                # 1. Stop affected V4L2 collectors and existing mock_black collector first so devices are released
                to_stop_v4l2: List[Tuple[str, V4l2CameraCollector]] = []
                for cname, vcol in list(self.v4l2_collectors.items()):
                    p = patches.get(cname, {})
                    new_enabled = bool(p["enabled"]) if "enabled" in p else bool(cam_by_name[cname].enabled)
                    new_source = str(p.get("source", cam_by_name[cname].source) or cam_by_name[cname].source).strip().lower()
                    if new_source == "disabled":
                        new_enabled = False
                        new_source = cam_by_name[cname].source
                    elif "source" in p and "enabled" not in p:
                        new_enabled = True
                    new_dev = str(p.get("device", cam_by_name[cname].device) or "").strip()
                    if (not new_enabled) or (new_source != "v4l2") or (new_dev != vcol.spec.device):
                        to_stop_v4l2.append((cname, vcol))

                for cname, vcol in to_stop_v4l2:
                    self.v4l2_collectors.pop(cname, None)
                    if vcol in self.collectors:
                        self.collectors.remove(vcol)
                    vcol.stop()

                if self.mock_camera_collector is not None:
                    old_mock = self.mock_camera_collector
                    self.mock_camera_collector = None
                    if old_mock in self.collectors:
                        self.collectors.remove(old_mock)
                    old_mock.stop()

                # 2. Apply & optionally persist camera config overrides
                apply_user_settings(self.cfg, {"cameras": patches}, persist=persist)

                # 3. Rebuild camera buffers & aligner registrations cleanly
                enabled_map = {c.name: c for c in self.cfg.enabled_cameras()}
                for cname in list(self.camera_buffers.keys()):
                    if cname not in enabled_map:
                        self.camera_buffers.pop(cname, None)
                        self.buffers.pop(cname, None)
                        self.aligner.unregister_sensor(cname)

                for cam in self.cfg.enabled_cameras():
                    prev = old_state.get(cam.name)
                    curr = (bool(cam.enabled), cam.source, cam.device, cam.topic)
                    if cam.name not in self.camera_buffers or prev != curr:
                        cbuf = SensorRingBuffer(cam.name, "camera", maxlen=12)
                        self.camera_buffers[cam.name] = cbuf
                        self.buffers[cam.name] = cbuf
                    self.aligner.register_sensor(
                        cam.name, self.camera_buffers[cam.name], cam.tolerance_ms, allow_hold=True
                    )

                new_master = self.cfg.effective_master_sensor()
                self.aligner.set_master_sensor(new_master)
                self._preview_cache.clear()

                # 4. Restart / reconfigure active camera collectors
                started_any_cam = False
                if self.cfg.simulation_mode:
                    if self.sim_collector is not None:
                        self.sim_collector.cameras = self.cfg.enabled_cameras()
                        self.sim_collector.camera_buffers = self.camera_buffers
                else:
                    keep_native_res = self._keep_native_camera_resolution()
                    for cam in self.cfg.enabled_cameras():
                        if cam.source == "v4l2" and cam.name not in self.v4l2_collectors:
                            vcol = V4l2CameraCollector(
                                cam,
                                self.camera_buffers[cam.name],
                                record_max_hz=max(12.0, self.cfg.alignment.rate_hz * 1.5),
                                preserve_native_resolution=keep_native_res,
                            )
                            vcol.set_recording_active(False)
                            self.v4l2_collectors[cam.name] = vcol
                            self.collectors.append(vcol)
                            if self._started:
                                vcol.start()
                                started_any_cam = True

                    mock_cams = [c for c in self.cfg.enabled_cameras() if c.source == "mock_black"]
                    if mock_cams:
                        self.mock_camera_collector = MockBlackCameraCollector(
                            cameras=mock_cams,
                            camera_buffers=self.camera_buffers,
                            record_hz=self.cfg.alignment.rate_hz,
                            idle_hz=2.0,
                            output_width=self.cfg.alignment.video_width,
                            output_height=self.cfg.alignment.video_height,
                        )
                        self.collectors.append(self.mock_camera_collector)
                        if self._started:
                            self.mock_camera_collector.start()
                            started_any_cam = True

                    ros_cams = [c for c in self.cfg.enabled_cameras() if c.source == "ros2"]
                    ros_lids = [l for l in self.cfg.enabled_lidars() if l.source == "ros2"]
                    probe_topics = {c.name: c.topic for c in self.cfg.cameras if c.topic}
                    if self.ros2_collector is not None:
                        self.ros2_collector.reconfigure_cameras(
                            ros_cams, self.camera_buffers, extra_probe_topics=probe_topics
                        )
                    elif ros_cams or ros_lids:
                        discovered_ws = [
                            Path(w["path"]) for w in self.perception_launcher._get_discovered()
                        ]
                        self.ros2_collector = Ros2StdBridgeCollector(
                            ros2_rmw=self.cfg.ros2_rmw,
                            cameras=ros_cams,
                            lidars=ros_lids,
                            camera_buffers=self.camera_buffers,
                            lidar_buffers=self.lidar_buffers,
                            preserve_native_resolution=keep_native_res,
                            extra_workspaces=discovered_ws,
                            extra_probe_topics=probe_topics,
                        )
                        self.collectors.append(self.ros2_collector)
                        if self._started:
                            self.ros2_collector.start()

                if started_any_cam:
                    time.sleep(0.25)

                enabled_now = self.cfg.enabled_cameras()
                real_cnt = sum(1 for c in enabled_now if c.source != "mock_black")
                mock_cnt = sum(1 for c in enabled_now if c.source == "mock_black")
                dis_cnt = len(self.cfg.cameras) - len(enabled_now)
                parts = []
                if real_cnt:
                    parts.append(f"{real_cnt} 路实拍")
                if mock_cnt:
                    parts.append(f"{mock_cnt} 路全黑占位")
                if dis_cnt:
                    parts.append(f"{dis_cnt} 路停用")
                summary_txt = " + ".join(parts) if parts else "无相机"
                master_txt = f"主时钟: {new_master}" if new_master else "主时钟: 系统时钟"
                return {
                    "ok": True,
                    "master_sensor": new_master,
                    "cameras": self.get_camera_configs(),
                    "message": f"相机配置已热生效（{summary_txt}，{master_txt}）。",
                }
            finally:
                with self._rec_lock:
                    self._reconfiguring_cameras = False

    def _scan_v4l2_devices(self, max_devices: int = 8) -> List[Dict[str, Any]]:
        return probe_v4l2_devices(
            active_collectors=dict(self.v4l2_collectors),
            max_devices=max_devices,
        )

    def probe_cameras(
        self,
        auto_apply: bool = False,
        fallback_mode: str = "mock_black",
        max_devices: int = 8,
    ) -> Dict[str, Any]:
        """Probe connected V4L2 ports (in parallel) & ROS2 image topics; optionally auto-apply mapping."""
        fb = str(fallback_mode or "mock_black").strip().lower()
        if fb not in ("mock_black", "disabled"):
            raise ValueError(
                f"Unsupported fallback_mode {fallback_mode!r} (expected 'mock_black' or 'disabled')"
            )
        if auto_apply and self.is_recording():
            return {
                "ok": False,
                "recording": True,
                "cameras": self.get_camera_configs(),
                "message": "当前正在采集中，请先点击【结束并保存】后再自动匹配相机。",
            }

        v4l2_devices = self._scan_v4l2_devices(max_devices=max_devices)
        live_v4l2_map = {
            str(d["path"]): d for d in v4l2_devices if d.get("has_signal") and d.get("path")
        }
        ros2_counts = (
            self.ros2_collector.get_advertised_topic_counts()
            if self.ros2_collector is not None
            else {}
        )

        assigned_devs: set[str] = set()
        suggested_map: Dict[str, Dict[str, Any]] = {}

        # Pass 1: exact ROS2 topic match or exact configured V4L2 port match
        for cam in self.cfg.cameras:
            if cam.topic and ros2_counts.get(cam.topic, 0) > 0:
                suggested_map[cam.name] = {
                    "name": cam.name,
                    "enabled": True,
                    "source": "ros2",
                    "device": cam.device,
                    "topic": cam.topic,
                    "reason": f"检测到活跃 ROS2 话题 ({cam.topic})",
                }
            elif cam.device in live_v4l2_map and cam.device not in assigned_devs:
                dev_info = live_v4l2_map[cam.device]
                assigned_devs.add(cam.device)
                suggested_map[cam.name] = {
                    "name": cam.name,
                    "enabled": True,
                    "source": "v4l2",
                    "device": cam.device,
                    "topic": cam.topic,
                    "reason": f"检测到实拍画面 {cam.device} ({dev_info.get('res') or 'live'})",
                }

        # Pass 2: assign any remaining unassigned live V4L2 port or fall back cleanly
        unassigned_live = [p for p in sorted(live_v4l2_map.keys()) if p not in assigned_devs]
        for cam in self.cfg.cameras:
            if cam.name in suggested_map:
                continue
            if unassigned_live:
                dev_path = unassigned_live.pop(0)
                dev_info = live_v4l2_map[dev_path]
                assigned_devs.add(dev_path)
                suggested_map[cam.name] = {
                    "name": cam.name,
                    "enabled": True,
                    "source": "v4l2",
                    "device": dev_path,
                    "topic": cam.topic,
                    "reason": f"自动绑定实拍端口 {dev_path} ({dev_info.get('res') or 'live'})",
                }
            elif fb == "mock_black":
                suggested_map[cam.name] = {
                    "name": cam.name,
                    "enabled": True,
                    "source": "mock_black",
                    "device": cam.device,
                    "topic": cam.topic,
                    "reason": "未接物理相机，保持全黑占位",
                }
            else:
                suggested_map[cam.name] = {
                    "name": cam.name,
                    "enabled": False,
                    "source": cam.source,
                    "device": cam.device,
                    "topic": cam.topic,
                    "reason": "未接物理相机，已停用",
                }

        suggested_list = [suggested_map[c.name] for c in self.cfg.cameras]
        applied = False
        apply_msg = ""
        if auto_apply:
            patch_payload = {
                item["name"]: {
                    "enabled": item["enabled"],
                    "source": item["source"],
                    "device": item["device"],
                }
                for item in suggested_list
            }
            apply_res = self.update_camera_configs(patch_payload, persist=True)
            if not apply_res.get("ok"):
                return apply_res
            applied = True
            apply_msg = str(apply_res.get("message") or "")

        live_list = [d for d in v4l2_devices if d.get("has_signal")]
        live_desc = (
            ", ".join(f"{d['path']}({d.get('res') or 'live'})" for d in live_list)
            if live_list
            else "无"
        )
        msg = f"已探测 {len(v4l2_devices)} 个 V4L2 端口，实拍在线: {live_desc}"
        if apply_msg:
            msg = f"{msg}；{apply_msg}"

        probe_payload = {
            "ok": True,
            "timestamp": round(time.time(), 3),
            "fallback_mode": fb,
            "v4l2_devices": v4l2_devices,
            "live_v4l2_count": len(live_list),
            "ros2_topics": ros2_counts,
            "suggested": suggested_list,
            "applied": applied,
            "master_sensor": self.aligner.master_sensor,
            "cameras": self.get_camera_configs(),
            "message": msg,
        }
        self._last_camera_probe = probe_payload
        return probe_payload

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        apply_user_settings(self.cfg, updates, persist=True)
        self.upload_manager.notify_new_episode()
        return self.get_settings()

    def delete_episode(self, episode_id: str, force: bool = False) -> bool:
        """Delete an episode; when `force=True`, cancel any queued or in-flight upload first."""
        if force:
            self.upload_manager.cancel_episode(episode_id)
            return self.store.delete_episode(episode_id, delete_local_files=True, force=True)
        ok = self.store.delete_episode(episode_id, delete_local_files=True, force=False)
        if ok:
            self.upload_manager.cancel_episode(episode_id)
        return ok

    def update_episode_labels(self, episode_id: str, **kwargs: Any) -> Optional[Dict[str, Any]]:
        """Update episode labels/notes, aborting an in-flight upload so fresh metadata re-uploads."""
        ep = self.store.get_episode(episode_id)
        was_uploading = ep is not None and ep.get("upload_status") == "UPLOADING"
        if was_uploading:
            self.upload_manager.cancel_episode(episode_id)
        updated = self.store.update_episode_labels(episode_id, force=True, **kwargs)
        if was_uploading and updated is not None:
            self.upload_manager.finish_relabel(episode_id)
        return updated

    def get_settings(self) -> Dict[str, Any]:
        return {
            "vehicle_id": self.cfg.vehicle_id,
            "profile_name": self.cfg.profile_name,
            "simulation_mode": self.cfg.simulation_mode,
            "perception_workspace_dir": self.cfg.perception_workspace_dir,
            "target_url": self.cfg.upload.target_url,
            "auto_upload": self.cfg.upload.auto_upload,
            "chunk_size_mb": self.cfg.upload.chunk_size_mb,
            "bandwidth_limit_mbps": self.cfg.upload.bandwidth_limit_mbps,
            "presets": self.cfg.upload.presets,
            "storage_root_dir": str(self.cfg.storage.resolved_root(self.base_dir)),
            "max_episode_seconds": self.cfg.alignment.max_episode_seconds,
            "max_disk_usage_pct": self.cfg.storage.max_disk_usage_pct,
            "rate_hz": self.cfg.alignment.rate_hz,
            "record_mode": self._effective_ui_record_mode(),
            "vla_only": self.cfg.alignment.record_mode == "vla_only",
            "lidar_dtype": self.cfg.alignment.lidar_dtype,
            "mapping_mode": self.cfg.alignment.record_mode == "full"
            and self.cfg.alignment.lidar_dtype == "float32",
        }

    def _build_diagnostics(self, sensors_health: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Read-only environment & sensor diagnostic hints for the operator UI."""
        by_name = {s["name"]: s for s in sensors_health}
        hints: List[Dict[str, str]] = []

        if not self.cfg.simulation_mode:
            can_offline = []
            if self.cfg.can_chassis.enabled and not by_name.get("chassis", {}).get("online"):
                can_offline.append(f"底盘({self.cfg.can_chassis.channel})")
            if self.cfg.can_ins.enabled and not by_name.get("imu", {}).get("online"):
                can_offline.append(f"惯导({self.cfg.can_ins.channel})")
            if can_offline:
                can_st = inspect_can_status(self.cfg)
                hints.append(
                    {
                        "level": "warn",
                        "action": "bring_up_can" if can_st.get("supported") and not can_st.get("all_up") else "",
                        "text": (
                            f"未收到 {', '.join(can_offline)} CAN 报文："
                            f"可执行 bash deploy/can_up.sh --profile {self.cfg.profile_name} 检查/拉起网卡并确认通道匹配。"
                        ),
                    }
                )

            ros_offline = [
                c.name
                for c in self.cfg.enabled_cameras()
                if c.source == "ros2" and not by_name.get(c.name, {}).get("online")
            ] + [
                l.name
                for l in self.cfg.active_lidars()
                if l.source == "ros2" and not by_name.get(l.name, {}).get("online")
            ]
            if ros_offline:
                ros_stat = self.ros2_collector.status() if self.ros2_collector else {}
                rmw = ros_stat.get("rmw", self.cfg.ros2_rmw)
                ros_err = str(ros_stat.get("last_error") or "").strip()
                p_stat = self.perception_launcher.status()
                if ros_err:
                    hints.append(
                        {
                            "level": "warn",
                            "text": f"ROS2 订阅桥未就绪 ({ros_err})：请通过 start_tool.sh 启动以加载 /opt/ros 环境。",
                        }
                    )
                elif p_stat.get("any_managed_running"):
                    hints.append(
                        {
                            "level": "info",
                            "text": (
                                f"ROS2 感知节点已启动运行，暂未收到 ({', '.join(ros_offline)}) 数据："
                                "请确认雷达/相机物理供电与网口已连接（驱动正在后台监听待命）。"
                            ),
                        }
                    )
                else:
                    hints.append(
                        {
                            "level": "warn",
                            "action": "start_perception" if p_stat.get("supported") else "",
                            "text": (
                                f"未检测到 ROS2 感知话题数据 ({', '.join(ros_offline)})："
                                f"可直接点击右侧按钮一键拉起本车感知节点（DDS: {rmw}），或手动运行本车感知脚本。"
                            ),
                        }
                    )

            v4l2_offline = []
            for c in self.cfg.enabled_cameras():
                if c.source == "v4l2" and not by_name.get(c.name, {}).get("online"):
                    vcol = self.v4l2_collectors.get(c.name)
                    err = str(vcol.last_error or "").strip() if vcol is not None else ""
                    v4l2_offline.append(f"{c.name}({err or c.device})")
            if v4l2_offline:
                hints.append(
                    {
                        "level": "warn",
                        "text": f"V4L2 相机未就绪 ({', '.join(v4l2_offline)})：可在下方【相机通道灵活配置】一键探测端口或切换占位/停用。",
                    }
                )

            mock_cams = [c.name for c in self.cfg.enabled_cameras() if c.source == "mock_black"]
            if mock_cams:
                hints.append(
                    {
                        "level": "info",
                        "text": (
                            f"相机 ({', '.join(mock_cams)}) 当前为全黑模拟占位 (mock_black)："
                            "接入物理相机后可在下方【相机通道灵活配置】一键探测并热切换为 V4L2 直采或 ROS2，无需重启。"
                        ),
                    }
                )

            if self.cfg.alignment.record_mode == "vla_only" and self.cfg.enabled_lidars():
                hints.append(
                    {
                        "level": "info",
                        "text": "当前处于【仅采 VLA】模式：仅录相机与 CAN 状态，激光雷达不订阅不落盘。",
                    }
                )

        rtk_st = by_name.get("rtk")
        loc_st = by_name.get("localization")
        if (
            rtk_st
            and rtk_st.get("online")
            and loc_st
            and not loc_st.get("online")
            and float((rtk_st.get("summary") or {}).get("lat", 0.0)) == 0.0
        ):
            hints.append(
                {
                    "level": "info",
                    "text": "RTK 惯导在线，但当前室内/无卫星信号 (lat=0, sats=0)，localization 已自动安全置空保护，推至室外搜星后自动恢复。",
                }
            )

        return hints

    def _build_readiness_summary(self, sensors_health: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute plain-spoken vehicle sensor readiness summary for the simplified operator UI."""
        by_name = {s["name"]: s for s in sensors_health}
        groups: List[Dict[str, Any]] = []

        if self.cfg.can_chassis.enabled:
            c_ok = bool(by_name.get("chassis", {}).get("online")) and bool(
                by_name.get("arm", {}).get("online")
            )
            groups.append(
                {
                    "key": "chassis",
                    "label": "底盘与夹臂",
                    "ready": c_ok,
                    "detail": "正常" if c_ok else "未连上",
                }
            )

        if self.cfg.can_ins.enabled:
            ins_ok = bool(by_name.get("imu", {}).get("online")) and bool(
                by_name.get("rtk", {}).get("online")
            )
            loc_ok = bool(by_name.get("localization", {}).get("online"))
            indoor_mode = ins_ok and not loc_ok
            groups.append(
                {
                    "key": "ins",
                    "label": "惯导姿态",
                    "ready": ins_ok,
                    "detail": "正常(室内)" if indoor_mode else ("正常" if ins_ok else "未连上"),
                }
            )

        cams = self.cfg.enabled_cameras()
        if self.cfg.cameras:
            if not cams:
                groups.append(
                    {
                        "key": "cameras",
                        "label": "车载相机",
                        "ready": True,
                        "detail": "已全部停用",
                    }
                )
            else:
                cam_ready = sum(1 for c in cams if by_name.get(c.name, {}).get("online"))
                real_cams = [c for c in cams if c.source != "mock_black"]
                mock_cams = [c for c in cams if c.source == "mock_black"]
                disabled_cnt = len(self.cfg.cameras) - len(cams)
                if not real_cams:
                    detail = f"{cam_ready}/{len(cams)} 全黑模拟"
                elif mock_cams:
                    real_ready = sum(
                        1 for c in real_cams if by_name.get(c.name, {}).get("online")
                    )
                    detail = f"{real_ready}/{len(real_cams)} 实拍 + {len(mock_cams)} 模拟"
                elif disabled_cnt > 0:
                    detail = f"{cam_ready}/{len(cams)} 实拍 ({disabled_cnt}停用)"
                else:
                    detail = f"{cam_ready}/{len(cams)} 就绪"
                groups.append(
                    {
                        "key": "cameras",
                        "label": "车载相机",
                        "ready": cam_ready == len(cams),
                        "detail": detail,
                    }
                )

        lids = self.cfg.enabled_lidars()
        if lids:
            if self.cfg.alignment.record_mode == "vla_only":
                groups.append(
                    {
                        "key": "lidars",
                        "label": "激光雷达",
                        "ready": True,
                        "detail": "已跳过 (仅采VLA)",
                    }
                )
            else:
                lid_ready = sum(1 for l in lids if by_name.get(l.name, {}).get("online"))
                groups.append(
                    {
                        "key": "lidars",
                        "label": "激光雷达",
                        "ready": lid_ready == len(lids),
                        "detail": f"{lid_ready}/{len(lids)} 就绪",
                    }
                )

        ready_groups = sum(1 for g in groups if g["ready"])
        total_groups = len(groups)
        all_ready = total_groups == 0 or ready_groups == total_groups
        any_ready = ready_groups > 0

        mono_now = time.monotonic()
        recently_launched = (
            self._bringup_state.get("last_finished_mono", 0.0) > 0.0
            and (mono_now - float(self._bringup_state["last_finished_mono"])) < 7.0
            and bool(self._bringup_state.get("ok"))
        )
        is_starting = bool(self._bringup_state.get("running")) or (not all_ready and recently_launched)

        if all_ready:
            state = "ready"
            headline = "设备已全部就绪，随时可以开始采集"
        elif is_starting:
            state = "starting"
            headline = "正在自动检查并启动车载传感器，请稍候..."
        elif any_ready:
            state = "partial"
            headline = "部分传感器尚未就绪，可点右侧自动重连"
        else:
            state = "offline"
            headline = "传感器尚未连接，请点右侧自动启动传感器"

        return {
            "state": state,
            "all_ready": all_ready,
            "ready_groups": ready_groups,
            "total_groups": total_groups,
            "headline": headline,
            "last_bringup_message": self._bringup_state.get("message", ""),
            "groups": groups,
        }

    def get_dashboard_status(self) -> Dict[str, Any]:
        now = time.time()
        sensors_health = [buf.health_snapshot(now) for buf in list(self.buffers.values())]

        # Surface true hardware arrival Hz on the dashboard even when idle throttling is active
        raw_hw_hz: Dict[str, float] = {}
        if self.chassis_collector is not None:
            raw_hw_hz.update(self.chassis_collector.raw_rates())
        if self.ins_collector is not None:
            raw_hw_hz.update(self.ins_collector.raw_rates())
        for cname, vcol in list(self.v4l2_collectors.items()):
            raw_hw_hz[cname] = vcol.raw_hz()

        for sh in sensors_health:
            sname = sh["name"]
            hw_hz = raw_hw_hz.get(sname, 0.0)
            if sh["online"] and hw_hz > sh["hz"]:
                sh["hz"] = round(hw_hz, 2)

        if self.ros2_collector is not None and self.ros2_collector.on_demand:
            topic_map = {c.name: c.topic for c in self.cfg.enabled_cameras() if c.source == "ros2"}
            topic_map.update({l.name: l.topic for l in self.cfg.enabled_lidars() if l.source == "ros2"})
            for sh in sensors_health:
                sname = sh["name"]
                if sname not in topic_map:
                    continue
                if not sh["online"] and not self.ros2_collector.is_sensor_subscribed(sname):
                    if self.ros2_collector.is_topic_advertised(sname):
                        sh["online"] = True
                        sh["standby"] = True
                        sh["summary"] = {"mode": "节能待命", "topic": topic_map[sname]}
        chassis_online = any(s["name"] == "chassis" and s["online"] for s in sensors_health)
        for sh in sensors_health:
            if sh["name"] == "action_cmd" and not sh["online"] and chassis_online:
                sh["online"] = True
                sh["standby"] = True
                sh["summary"] = {"mode": "纯手动/待命", "wire_enable": 0}

        diagnostics = self._build_diagnostics(sensors_health)
        readiness = self._build_readiness_summary(sensors_health)

        with self._rec_lock:
            rec = self._active_recorder
            rec_info = (
                {
                    "recording": True,
                    "episode_id": rec.episode_id,
                    "record_mode": rec.record_mode,
                    "vla_only": rec.record_mode == "vla_only",
                    "lidar_dtype": rec.lidar_dtype,
                    "num_frames": rec.num_frames,
                    "duration_s": round(rec.duration_s, 1),
                    "takeover_count": sum(
                        1 for e in rec.context_tracker.events if e.event_type == "human_takeover"
                    ),
                    "manual_mark_count": sum(
                        1 for e in rec.context_tracker.events if e.event_type == "manual_mark"
                    ),
                }
                if rec is not None
                else {"recording": False, "episode_id": None, "num_frames": 0, "duration_s": 0.0}
            )

        return {
            "timestamp": now,
            "vehicle_id": self.cfg.vehicle_id,
            "profile_name": self.cfg.profile_name,
            "rate_hz": self.cfg.alignment.rate_hz,
            "record_mode": self._effective_ui_record_mode(),
            "vla_only": self.cfg.alignment.record_mode == "vla_only",
            "lidar_dtype": self.cfg.alignment.lidar_dtype,
            "mapping_mode": self.cfg.alignment.record_mode == "full"
            and self.cfg.alignment.lidar_dtype == "float32",
            "simulation_mode": self.cfg.simulation_mode,
            "auto_bringup_sensors": self.cfg.auto_bringup_sensors,
            "readiness": readiness,
            "recording": rec_info,
            "sensors": sensors_health,
            "diagnostics": diagnostics,
            "collectors": {
                "can_chassis": self.chassis_collector.status() if self.chassis_collector else None,
                "can_ins": self.ins_collector.status() if self.ins_collector else None,
                "raw_can": self.raw_can_collector.status() if self.raw_can_collector else None,
                "ros2_bridge": self.ros2_collector.status() if self.ros2_collector else None,
                "v4l2_cameras": {k: v.status() for k, v in list(self.v4l2_collectors.items())},
                "mock_cameras": self.mock_camera_collector.status() if self.mock_camera_collector else None,
                "simulator": self.sim_collector.status() if self.sim_collector else None,
            },
            "upload": self.upload_manager.status(),
            "can": inspect_can_status(self.cfg),
            "perception": self.perception_launcher.status(),
            "catalog_stats": self.store.get_stats(self.cfg.storage.resolved_root(self.base_dir)),
            "master_sensor": self.aligner.master_sensor,
            "cameras": [c.name for c in self.cfg.enabled_cameras()],
            "camera_configs": self.get_camera_configs(),
        }
