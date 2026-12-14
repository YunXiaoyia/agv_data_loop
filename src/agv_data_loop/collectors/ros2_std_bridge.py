"""Zero-main-project-build ROS2 standard message collector (`Image`, `CompressedImage`, `PointCloud2`).

Uses only system `/opt/ros/foxy` standard messages, auto-adapts QoS reliability to match
live publishers (`RELIABLE` vs `BEST_EFFORT`), and defers image/pointcloud decoding lazily
until selected by the 5Hz `MultiSensorAligner`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import CameraSpec, LidarSpec
from ..core.png_utils import resize_rgb_nearest
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector


_PF_DTYPES = {
    1: np.dtype("int8"),
    2: np.dtype("uint8"),
    3: np.dtype("int16"),
    4: np.dtype("uint16"),
    5: np.dtype("int32"),
    6: np.dtype("uint32"),
    7: np.dtype("float32"),
    8: np.dtype("float64"),
}


def decode_ros_image_msg(msg: Any, target_w: int = 0, target_h: int = 0) -> np.ndarray:
    """Decode `sensor_msgs/msg/Image` (`rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`, `yuyv`) to RGB uint8.

    When `target_w <= 0` or `target_h <= 0`, preserves the original sensor resolution without resizing.
    """
    h = int(msg.height)
    w = int(msg.width)
    step = int(msg.step)
    enc = str(msg.encoding).lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("rgb8", "bgr8"):
        row_bytes = w * 3
        arr2d = buf.reshape(h, step)[:, :row_bytes].reshape(h, w, 3)
        rgb = arr2d if enc == "rgb8" else arr2d[:, :, ::-1]
    elif enc in ("rgba8", "bgra8"):
        row_bytes = w * 4
        arr2d = buf.reshape(h, step)[:, :row_bytes].reshape(h, w, 4)
        rgb = arr2d[:, :, :3] if enc == "rgba8" else arr2d[:, :, 2::-1]
    elif enc in ("mono8", "8uc1"):
        gray = buf.reshape(h, step)[:, :w]
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    elif enc in ("yuv422", "yuyv", "yuv422_yuy2"):
        try:
            import cv2  # type: ignore

            yuyv = buf.reshape(h, step)[:, : w * 2].reshape(h, w, 2)
            rgb = cv2.cvtColor(yuyv, cv2.COLOR_YUV2RGB_YUYV)
        except Exception:
            y_chan = buf.reshape(h, step)[:, : w * 2 : 2]
            rgb = np.repeat(y_chan[:, :, None], 3, axis=2)
    else:
        channels = max(1, step // max(1, w))
        raw = buf.reshape(h, step)[:, : w * min(3, channels)]
        if channels >= 3:
            rgb = raw.reshape(h, w, 3)
        else:
            rgb = np.repeat(raw.reshape(h, w, 1), 3, axis=2)

    if target_w > 0 and target_h > 0:
        return resize_rgb_nearest(rgb, target_w, target_h)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def decode_ros_compressed_image_msg(msg: Any, target_w: int = 0, target_h: int = 0) -> np.ndarray:
    """Decode `sensor_msgs/msg/CompressedImage` via OpenCV."""
    import cv2  # type: ignore

    arr = np.frombuffer(msg.data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((max(1, target_h), max(1, target_w), 3), dtype=np.uint8)
    rgb = bgr[:, :, ::-1]
    if target_w > 0 and target_h > 0:
        return resize_rgb_nearest(rgb, target_w, target_h)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def decode_pointcloud2_xyzi(msg: Any, max_points: int = 0) -> np.ndarray:
    """Fast vectorized extraction of all finite `(N, 4)` float32 `[x, y, z, intensity]` from `PointCloud2`.

    Retains every finite point without truncation (`max_points` is kept only for call compatibility).
    """
    _ = max_points
    n_pts = int(msg.width) * int(msg.height)
    point_step = int(msg.point_step)
    if n_pts <= 0 or point_step <= 0 or len(msg.data) < n_pts * point_step:
        return np.empty((0, 4), dtype=np.float32)

    endian = ">" if getattr(msg, "is_bigendian", False) else "<"
    field_map = {f.name: f for f in msg.fields}
    if not ("x" in field_map and "y" in field_map and "z" in field_map):
        return np.empty((0, 4), dtype=np.float32)

    names = ["x", "y", "z"]
    formats = []
    offsets = []
    for fname in names:
        fld = field_map[fname]
        dt = _PF_DTYPES.get(int(fld.datatype), np.dtype("float32")).newbyteorder(endian)
        formats.append(dt)
        offsets.append(int(fld.offset))

    has_intensity = "intensity" in field_map or "i" in field_map
    int_key = "intensity" if "intensity" in field_map else ("i" if "i" in field_map else None)
    if has_intensity and int_key is not None:
        ifld = field_map[int_key]
        idt = _PF_DTYPES.get(int(ifld.datatype), np.dtype("float32")).newbyteorder(endian)
        names.append("intensity")
        formats.append(idt)
        offsets.append(int(ifld.offset))

    struct_dt = np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step}
    )
    structured = np.frombuffer(msg.data, dtype=struct_dt, count=n_pts)

    out = np.empty((n_pts, 4), dtype=np.float32)
    out[:, 0] = structured["x"]
    out[:, 1] = structured["y"]
    out[:, 2] = structured["z"]
    if has_intensity:
        out[:, 3] = structured["intensity"]
    else:
        out[:, 3] = 0.0

    valid_mask = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1]) & np.isfinite(out[:, 2])
    out = out[valid_mask]

    return np.ascontiguousarray(out, dtype=np.float32)


def _header_stamp_or_now(msg: Any, max_clock_skew_s: float = 0.5) -> float:
    """Use sensor `header.stamp` when synchronized with system clock, else fall back to `time.time()`."""
    now = time.time()
    try:
        sec = int(msg.header.stamp.sec)
        nanosec = int(msg.header.stamp.nanosec)
        ts = sec + nanosec * 1e-9
        if ts > 1_000_000_000.0 and abs(ts - now) <= max_clock_skew_s:
            return ts
    except Exception:
        pass
    return now


def _ensure_ros2_python_paths(extra_workspaces: Sequence[Path] = ()) -> None:
    """Ensure `/opt/ros/<distro>` and optional vehicle workspace `decision_msgs` paths are on `sys.path`."""
    if os.name == "nt":
        return
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    distros: List[str] = []
    env_distro = os.environ.get("ROS_DISTRO", "").strip()
    if env_distro:
        distros.append(env_distro)
    for d in ("foxy", "humble", "iron", "jazzy"):
        if d not in distros:
            distros.append(d)
    for distro in distros:
        for sub in (
            Path(f"/opt/ros/{distro}/lib/{py_ver}/site-packages"),
            Path(f"/opt/ros/{distro}/local/lib/{py_ver}/dist-packages"),
        ):
            try:
                if sub.is_dir():
                    s = str(sub)
                    if s not in sys.path:
                        sys.path.append(s)
            except OSError:
                continue

    for ws in extra_workspaces:
        install_dir = Path(ws) / "install"
        pkg_names: List[str] = ["decision_msgs"]
        try:
            if install_dir.is_dir():
                for child in sorted(install_dir.iterdir()):
                    if child.is_dir() and child.name.endswith("_msgs") and child.name not in pkg_names:
                        pkg_names.append(child.name)
        except OSError:
            pass
        for pkg in pkg_names:
            for sub in (
                install_dir / pkg / "lib" / py_ver / "site-packages",
                install_dir / pkg / "local" / "lib" / py_ver / "dist-packages",
            ):
                try:
                    if sub.is_dir():
                        s = str(sub)
                        if s not in sys.path:
                            sys.path.append(s)
                except OSError:
                    continue


_TASK_TYPE_LABELS_ZH = {
    "SOURCE_GRASP": "从源垛{orient}夹取{count_str}棉包",
    "TARGET_UNLOAD": "向目标垛{orient}卸放{count_str}棉包",
    "STAGING_UNLOAD": "向暂存区{orient}卸放{count_str}棉包",
    "STAGING_GRASP": "从暂存区{orient}单列夹取{count_str}棉包",
    "COMBINE_GRASP": "从暂存区{orient}双列组合夹取{count_str}棉包",
    "TARGET_GRASP": "从成品垛{orient}拆垛夹取{count_str}棉包",
    "GRASP": "在固定点位{orient}夹取{count_str}棉包",
    "UNLOAD": "在固定点位{orient}卸放{count_str}棉包",
    "DRIVING": "通道行驶移动任务",
}


def format_decision_task_instruction(task: Dict[str, Any]) -> str:
    """Convert a structured `DecisionTask` dictionary into a concise VLA language instruction."""
    raw_type = str(task.get("task_type") or "").strip()
    if not raw_type:
        return ""
    key = raw_type.upper()
    orient_raw = str(task.get("task_orientation") or "").lower()
    if "horiz" in orient_raw or "横" in orient_raw:
        orient = "横向"
    elif "vert" in orient_raw or "纵" in orient_raw:
        orient = "纵向"
    else:
        orient = ""

    cm = task.get("task_count_mode")
    if isinstance(cm, (list, tuple)) and len(cm) >= 2 and int(cm[0]) > 0 and int(cm[1]) > 0:
        count_str = f" {int(cm[0])}×{int(cm[1])} "
    else:
        count_str = ""

    tmpl = _TASK_TYPE_LABELS_ZH.get(key)
    if tmpl is None:
        return f"执行夹抱车任务: {raw_type}"
    return tmpl.format(orient=orient, count_str=count_str)


def extract_decision_task_dict(msg: Any, recv_ts: float) -> Dict[str, Any]:
    """Extract serializable fields from `decision_msgs/msg/DecisionTask`."""
    cm_raw = list(getattr(msg, "task_count_mode", []) or [])
    cm = [int(cm_raw[0]), int(cm_raw[1])] if len(cm_raw) >= 2 else []
    item: Dict[str, Any] = {
        "timestamp": round(float(recv_ts), 4),
        "task_id": str(getattr(msg, "task_id", "") or ""),
        "task_type": str(getattr(msg, "task_type", "") or ""),
        "task_orientation": str(getattr(msg, "task_orientation", "") or ""),
        "task_count_mode": cm,
        "bales_position": str(getattr(msg, "bales_position", "") or ""),
        "arm_tilt": bool(getattr(msg, "arm_tilt", False)),
        "storage_id": int(getattr(msg, "storage_id", 0) or 0),
        "y_code": int(getattr(msg, "y_code", 0) or 0),
        "col_range": [
            int(getattr(msg, "col_first", 0) or 0),
            int(getattr(msg, "col_last", 0) or 0),
        ],
        "layer_range": [
            int(getattr(msg, "layer_first", 0) or 0),
            int(getattr(msg, "layer_last", 0) or 0),
        ],
        "target_pose": [
            round(float(getattr(msg, "agv_target_position_x", 0.0) or 0.0), 3),
            round(float(getattr(msg, "agv_target_position_y", 0.0) or 0.0), 3),
            round(float(getattr(msg, "agv_target_position_z", 0.0) or 0.0), 3),
            round(float(getattr(msg, "agv_target_position_heading", 0.0) or 0.0), 2),
        ],
    }
    item["language_instruction"] = format_decision_task_instruction(item)
    return item


class Ros2StdBridgeCollector(BaseCollector):
    """Subscribes to ROS2 standard camera/LiDAR topics using CycloneDDS & auto-matched QoS.

    When `on_demand=True` (default), heavy Image/PointCloud2 subscriptions are only attached
    while recording is active or while an operator explicitly views a camera preview, keeping
    idle DDS bandwidth, deserialization CPU, and RAM usage near zero.
    """

    def __init__(
        self,
        ros2_rmw: str,
        cameras: Sequence[CameraSpec],
        lidars: Sequence[LidarSpec],
        camera_buffers: Dict[str, SensorRingBuffer],
        lidar_buffers: Dict[str, SensorRingBuffer],
        on_demand: bool = True,
        preserve_native_resolution: bool = True,
        extra_workspaces: Optional[Sequence[Path]] = None,
        extra_probe_topics: Optional[Dict[str, str]] = None,
    ) -> None:
        self.ros2_rmw = ros2_rmw
        self.cameras = [c for c in cameras if c.enabled and c.source == "ros2"]
        self.lidars = [l for l in lidars if l.enabled and l.source == "ros2"]
        self.camera_buffers = dict(camera_buffers)
        self.lidar_buffers = dict(lidar_buffers)
        self.on_demand = bool(on_demand)
        self.preserve_native_resolution = bool(preserve_native_resolution)
        self.extra_workspaces = [Path(p) for p in (extra_workspaces or ())]

        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._sync_evt = threading.Event()
        self._state_lock = threading.Lock()
        self._recording_active: bool = not self.on_demand
        self._record_lidars: bool = True
        self._preview_until: Dict[str, float] = {}
        self._topic_publishers: Dict[str, int] = {}
        self._topic_publishers_by_path: Dict[str, int] = {}
        self._extra_probe_topics: Dict[str, str] = dict(extra_probe_topics or {})
        self._topic_by_sensor: Dict[str, str] = {c.name: c.topic for c in self.cameras}
        self._topic_by_sensor.update({l.name: l.topic for l in self.lidars})
        self._latest_task: Optional[Dict[str, Any]] = None
        self._task_history: List[Dict[str, Any]] = []
        self._active_perception_camera: str = ""

        self._thread: Optional[threading.Thread] = None
        self.available: bool = False
        self.active_qos: Dict[str, str] = {}
        self.last_error: str = ""

    def reconfigure_cameras(
        self,
        cameras: Sequence[CameraSpec],
        camera_buffers: Dict[str, SensorRingBuffer],
        extra_probe_topics: Optional[Dict[str, str]] = None,
        wait_sync_s: float = 0.5,
    ) -> None:
        """Hot-update subscribed ROS2 cameras in place without shutting down the rclpy context."""
        new_cams = [c for c in cameras if c.enabled and c.source == "ros2"]
        valid_names = {c.name for c in new_cams}
        with self._state_lock:
            self.cameras = new_cams
            self.camera_buffers = dict(camera_buffers)
            if extra_probe_topics is not None:
                self._extra_probe_topics = dict(extra_probe_topics)
            self._topic_by_sensor = {c.name: c.topic for c in self.cameras}
            self._topic_by_sensor.update({l.name: l.topic for l in self.lidars})
            for k in list(self._preview_until.keys()):
                if k not in valid_names:
                    self._preview_until.pop(k, None)
        self._sync_evt.clear()
        self._wake_evt.set()
        if self._thread is not None and self._thread.is_alive() and wait_sync_s > 0:
            self._sync_evt.wait(timeout=wait_sync_s)

    def get_advertised_topic_counts(self) -> Dict[str, int]:
        """Return latest publisher counts keyed by ROS2 topic path."""
        with self._state_lock:
            return dict(self._topic_publishers_by_path)

    def set_recording_active(
        self,
        active: bool,
        wait_sync_s: float = 0.5,
        wait_first_frame_s: float = 2.0,
        include_lidars: bool = True,
    ) -> Dict[str, bool]:
        """Attach all ROS2 camera/LiDAR subscriptions on record start; detach when idle.

        When `include_lidars=False` (VLA-only mode), skips attaching PointCloud2 subscriptions
        so Jetson CPU/DDS bandwidth is reserved exclusively for cameras and CAN.
        """
        target = True if not self.on_demand else bool(active)
        want_lidars = bool(include_lidars)
        with self._state_lock:
            cam_names = [c.name for c in self.cameras]
            cam_bufs = dict(self.camera_buffers)
            cam_seq_before: Dict[str, int] = {
                cname: cam_bufs[cname].latest_seq() for cname in cam_names if cname in cam_bufs
            }
            changed = (self._recording_active != target) or (self._record_lidars != want_lidars)
            self._recording_active = target
            self._record_lidars = want_lidars
            advertised_cams = [
                cname for cname in cam_names if self._topic_publishers.get(cname, 0) > 0
            ]
        if changed:
            self._sync_evt.clear()
            self._wake_evt.set()
            if target and self._thread is not None and self._thread.is_alive() and wait_sync_s > 0:
                self._sync_evt.wait(timeout=wait_sync_s)

        ready_map: Dict[str, bool] = {}
        if (
            target
            and self.on_demand
            and wait_first_frame_s > 0
            and self._thread is not None
            and self._thread.is_alive()
            and cam_names
        ):
            # Wait for advertised cameras (or all enabled cameras if graph hasn't probed yet)
            wait_targets = advertised_cams if advertised_cams else cam_names
            deadline = time.monotonic() + float(wait_first_frame_s)
            while time.monotonic() < deadline and not self._stop_evt.is_set():
                now_wall = time.time()
                all_ready = True
                for cname in wait_targets:
                    buf = cam_bufs.get(cname)
                    if buf is None:
                        continue
                    latest = buf.latest_sample()
                    has_new = (
                        latest is not None
                        and (
                            buf.latest_seq() > cam_seq_before.get(cname, 0)
                            or (now_wall - latest.arrival_timestamp) <= 1.0
                        )
                    )
                    ready_map[cname] = has_new
                    if not has_new:
                        all_ready = False
                if all_ready:
                    break
                time.sleep(0.03)
        return ready_map

    def request_preview(self, cam_name: str, ttl_s: float = 5.0) -> None:
        """Temporarily keep a single camera subscribed while live preview is requested."""
        if cam_name not in self.camera_buffers:
            return
        deadline = time.monotonic() + max(1.0, float(ttl_s))
        with self._state_lock:
            was_active = self._preview_until.get(cam_name, 0.0) > time.monotonic()
            self._preview_until[cam_name] = deadline
        if not was_active:
            self._wake_evt.set()

    def is_topic_advertised(self, sensor_name: str) -> bool:
        with self._state_lock:
            return self._topic_publishers.get(sensor_name, 0) > 0

    def is_sensor_subscribed(self, sensor_name: str) -> bool:
        with self._state_lock:
            return sensor_name in self.active_qos

    def record_decision_task(self, msg: Any, recv_ts: Optional[float] = None) -> Dict[str, Any]:
        """Store a received `/decision/task` message into rolling task history."""
        ts = float(recv_ts) if recv_ts is not None else _header_stamp_or_now(msg)
        item = extract_decision_task_dict(msg, ts)
        with self._state_lock:
            self._latest_task = item
            self._task_history.append(item)
            if len(self._task_history) > 64:
                self._task_history = self._task_history[-64:]
        return item

    def get_task_snapshot(self, since_ts: Optional[float] = None) -> Dict[str, Any]:
        """Return latest `/decision/task` context and language instruction for episode metadata."""
        with self._state_lock:
            latest = dict(self._latest_task) if self._latest_task is not None else None
            history = [
                dict(t)
                for t in self._task_history
                if since_ts is None or float(t.get("timestamp", 0.0)) >= float(since_ts) - 1.0
            ]
            active_cam = self._active_perception_camera
        if latest is None and not active_cam:
            return {}
        instruction = str(latest.get("language_instruction") or "") if latest else ""
        return {
            "latest_task": latest,
            "episode_tasks": history,
            "active_perception_camera": active_cam,
            "language_instruction": instruction,
        }

    def desired_active_sensors(self, now_mono: Optional[float] = None) -> Tuple[Set[str], Set[str]]:
        """Compute which ROS2 camera/LiDAR sensors should currently hold live subscriptions."""
        cur = time.monotonic() if now_mono is None else float(now_mono)
        with self._state_lock:
            if not self.on_demand or self._recording_active:
                return (
                    {c.name for c in self.cameras},
                    {l.name for l in self.lidars} if self._record_lidars else set(),
                )
            expired = [k for k, dl in self._preview_until.items() if dl <= cur]
            for k in expired:
                self._preview_until.pop(k, None)
            active_cams = {c.name for c in self.cameras if c.name in self._preview_until}
            return active_cams, set()

    def start(self) -> None:
        if not self.cameras and not self.lidars:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._wake_evt.set()
        self._thread = threading.Thread(target=self._spin_loop, name="ros2-std-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _spin_loop(self) -> None:
        if self.ros2_rmw:
            os.environ["RMW_IMPLEMENTATION"] = self.ros2_rmw

        _ensure_ros2_python_paths(self.extra_workspaces)
        try:
            import rclpy  # type: ignore
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore
            from sensor_msgs.msg import CompressedImage, Image, PointCloud2  # type: ignore
        except Exception as exc:
            self.available = False
            self.last_error = f"ROS2 rclpy not installed in current Python ({exc})"
            self._sync_evt.set()
            return

        DecisionTaskCls = None
        try:
            from decision_msgs.msg import DecisionTask as _DecisionTask  # type: ignore

            DecisionTaskCls = _DecisionTask
        except Exception:
            DecisionTaskCls = None

        StdStringCls = None
        try:
            from std_msgs.msg import String as _StdString  # type: ignore

            StdStringCls = _StdString
        except Exception:
            StdStringCls = None

        owns_init = False
        node = None
        try:
            if not rclpy.ok():
                rclpy.init()
                owns_init = True
            node = rclpy.create_node("agv_data_loop_bridge")
            self.available = True
            self.last_error = ""

            subs: Dict[str, Any] = {}
            sub_topics: Dict[str, str] = {}
            aux_subs: List[Any] = []
            aux_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            if DecisionTaskCls is not None:
                try:
                    aux_subs.append(
                        node.create_subscription(
                            DecisionTaskCls,
                            "/decision/task",
                            lambda m: self.record_decision_task(m),
                            aux_qos,
                        )
                    )
                except Exception:
                    # Optional custom message (e.g., transitive v2n_msgs C type-support unavailable
                    # when vehicle workspace LD_LIBRARY_PATH is not sourced) must never take down
                    # standard sensor_msgs camera/LiDAR subscriptions.
                    pass
            if StdStringCls is not None:
                def _on_need_perc(msg: Any) -> None:
                    with self._state_lock:
                        self._active_perception_camera = str(getattr(msg, "data", "") or "").strip()

                try:
                    aux_subs.append(
                        node.create_subscription(StdStringCls, "/need_perception", _on_need_perc, aux_qos)
                    )
                except Exception:
                    pass
            lid_by_name = {l.name: l for l in self.lidars}

            def resolve_qos(topic: str) -> Tuple[Any, str, int]:
                try:
                    infos = node.get_publishers_info_by_topic(topic)
                    pub_count = len(infos) if infos else 0
                    if infos:
                        rel = infos[0].qos_profile.reliability
                        if rel == ReliabilityPolicy.BEST_EFFORT:
                            return (
                                QoSProfile(
                                    history=HistoryPolicy.KEEP_LAST,
                                    depth=2,
                                    reliability=ReliabilityPolicy.BEST_EFFORT,
                                ),
                                "BEST_EFFORT",
                                pub_count,
                            )
                        return (
                            QoSProfile(
                                history=HistoryPolicy.KEEP_LAST,
                                depth=2,
                                reliability=ReliabilityPolicy.RELIABLE,
                            ),
                            "RELIABLE",
                            pub_count,
                        )
                except Exception:
                    pass
                return (
                    QoSProfile(
                        history=HistoryPolicy.KEEP_LAST,
                        depth=2,
                        reliability=ReliabilityPolicy.BEST_EFFORT,
                    ),
                    "BEST_EFFORT_DEFAULT",
                    0,
                )

            def make_cam_cb(c_spec: CameraSpec, target_buf: SensorRingBuffer) -> Callable[[Any], None]:
                target_w = 0 if self.preserve_native_resolution else c_spec.width
                target_h = 0 if self.preserve_native_resolution else c_spec.height

                def _cb(msg: Any) -> None:
                    ts = _header_stamp_or_now(msg)
                    if c_spec.msg_type == "CompressedImage":
                        dec = lambda m: decode_ros_compressed_image_msg(m, target_w, target_h)
                        res_str = f"{c_spec.width}x{c_spec.height}"
                    else:
                        dec = lambda m: decode_ros_image_msg(m, target_w, target_h)
                        mw = int(getattr(msg, "width", c_spec.width) or c_spec.width)
                        mh = int(getattr(msg, "height", c_spec.height) or c_spec.height)
                        res_str = f"{mw}x{mh}" if self.preserve_native_resolution else f"{c_spec.width}x{c_spec.height}"
                    target_buf.push(
                        timestamp=ts,
                        payload=msg,
                        decoder=dec,
                        summary={"topic": c_spec.topic, "res": res_str},
                    )

                return _cb

            def make_lid_cb(l_spec: LidarSpec, target_buf: SensorRingBuffer) -> Callable[[Any], None]:
                def _cb(msg: Any) -> None:
                    ts = _header_stamp_or_now(msg)
                    pts_est = int(msg.width) * int(msg.height)
                    target_buf.push(
                        timestamp=ts,
                        payload=msg,
                        decoder=decode_pointcloud2_xyzi,
                        summary={"topic": l_spec.topic, "raw_pts": pts_est},
                    )

                return _cb

            def probe_advertised_topics() -> None:
                with self._state_lock:
                    sensor_topics = dict(self._topic_by_sensor)
                    extra_topics = dict(self._extra_probe_topics)
                counts: Dict[str, int] = {}
                by_path: Dict[str, int] = {}
                all_paths = set(sensor_topics.values()) | set(extra_topics.values())
                for topic in all_paths:
                    if not topic:
                        continue
                    try:
                        infos = node.get_publishers_info_by_topic(topic)
                        by_path[topic] = len(infos) if infos else 0
                    except Exception:
                        by_path[topic] = 0
                for sname, topic in sensor_topics.items():
                    counts[sname] = by_path.get(topic, 0)
                with self._state_lock:
                    self._topic_publishers = counts
                    self._topic_publishers_by_path = by_path

            def sync_subscriptions(check_qos: bool = False) -> None:
                want_cams, want_lids = self.desired_active_sensors()
                want_all = want_cams | want_lids
                with self._state_lock:
                    cam_by_name = {c.name: c for c in self.cameras}
                    cam_bufs = dict(self.camera_buffers)

                # 1. Tear down any subscriptions no longer needed and free heavy raw buffers
                for sname in list(subs.keys()):
                    if sname not in want_all:
                        try:
                            node.destroy_subscription(subs.pop(sname))
                        except Exception:
                            subs.pop(sname, None)
                        sub_topics.pop(sname, None)
                        with self._state_lock:
                            self.active_qos.pop(sname, None)
                        if sname in cam_bufs:
                            cam_bufs[sname].clear()
                        elif sname in self.lidar_buffers:
                            self.lidar_buffers[sname].clear()

                # 2. Ensure desired camera subscriptions exist with matching QoS & topic
                for cname in want_cams:
                    cam = cam_by_name.get(cname)
                    buf = cam_bufs.get(cname)
                    if cam is None or buf is None:
                        continue
                    topic_changed = cname in subs and sub_topics.get(cname) != cam.topic
                    if cname in subs and not check_qos and not topic_changed:
                        continue
                    qos, qos_name, pub_count = resolve_qos(cam.topic)
                    with self._state_lock:
                        self._topic_publishers[cname] = pub_count
                        self._topic_publishers_by_path[cam.topic] = pub_count
                        cur_qos = self.active_qos.get(cname)
                    if cname in subs and cur_qos == qos_name and not topic_changed:
                        continue
                    if cname in subs:
                        node.destroy_subscription(subs.pop(cname))
                        sub_topics.pop(cname, None)
                    msg_cls = CompressedImage if cam.msg_type == "CompressedImage" else Image
                    subs[cname] = node.create_subscription(
                        msg_cls, cam.topic, make_cam_cb(cam, buf), qos
                    )
                    sub_topics[cname] = cam.topic
                    with self._state_lock:
                        self.active_qos[cname] = qos_name

                # 3. Ensure desired LiDAR subscriptions exist with matching QoS
                for lname in want_lids:
                    lid = lid_by_name[lname]
                    if lname in subs and not check_qos:
                        continue
                    qos, qos_name, pub_count = resolve_qos(lid.topic)
                    with self._state_lock:
                        self._topic_publishers[lname] = pub_count
                        self._topic_publishers_by_path[lid.topic] = pub_count
                        cur_qos = self.active_qos.get(lname)
                    if lname in subs and cur_qos == qos_name:
                        continue
                    if lname in subs:
                        node.destroy_subscription(subs.pop(lname))
                        sub_topics.pop(lname, None)
                    buf = self.lidar_buffers[lname]
                    subs[lname] = node.create_subscription(
                        PointCloud2, lid.topic, make_lid_cb(lid, buf), qos
                    )
                    sub_topics[lname] = lid.topic
                    with self._state_lock:
                        self.active_qos[lname] = qos_name

                self._sync_evt.set()

            last_probe_mono = 0.0
            last_preview_gc_mono = 0.0
            while not self._stop_evt.is_set() and rclpy.ok():
                now_mono = time.monotonic()
                woken = self._wake_evt.is_set()
                if woken:
                    self._wake_evt.clear()

                with self._state_lock:
                    is_rec = self._recording_active

                # Avoid heavy DDS graph queries while actively recording (only re-check every 5s or on state change)
                probe_interval = 5.0 if is_rec else 2.5
                need_probe = (now_mono - last_probe_mono) >= probe_interval
                need_preview_gc = (not is_rec) and bool(subs) and (now_mono - last_preview_gc_mono) >= 1.0

                if woken or need_probe or need_preview_gc:
                    sync_subscriptions(check_qos=need_probe)
                    if need_preview_gc:
                        last_preview_gc_mono = now_mono
                if need_probe:
                    if not is_rec:
                        probe_advertised_topics()
                    last_probe_mono = now_mono

                if subs:
                    rclpy.spin_once(node, timeout_sec=0.02)
                elif aux_subs:
                    rclpy.spin_once(node, timeout_sec=0.15)
                else:
                    # Zero active heavy subscriptions -> sleep cleanly until woken or next graph probe
                    self._wake_evt.wait(timeout=0.4)

        except Exception as exc:
            self.available = False
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._sync_evt.set()
        finally:
            if node is not None:
                try:
                    node.destroy_node()
                except Exception:
                    pass
            if owns_init:
                try:
                    rclpy.shutdown()
                except Exception:
                    pass

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "available": self.available,
                "rmw": os.environ.get("RMW_IMPLEMENTATION", self.ros2_rmw),
                "on_demand": self.on_demand,
                "recording_active": self._recording_active,
                "active_qos": dict(self.active_qos),
                "advertised_topics": dict(self._topic_publishers),
                "last_error": self.last_error,
            }
