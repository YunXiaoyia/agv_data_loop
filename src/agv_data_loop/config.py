"""Configuration loader, schema validation, and runtime settings persistence."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


VALID_CAMERA_SOURCES = ("ros2", "v4l2", "mock_black", "sim")


@dataclass
class CanChassisConfig:
    enabled: bool = True
    channel: str = "can1"
    bitrate: int = 500000
    protocol: str = "jiabao_new"  # "jiabao_new" | "jiabao_old" | "dbc"
    dbc_path: str = ""
    fork_wheel_offset_mm: float = 330.0
    clamp_base_mm: float = 670.0
    tolerance_ms: float = 100.0


@dataclass
class CanInsConfig:
    enabled: bool = True
    channel: str = "can2"
    bitrate: int = 250000
    protocol: str = "huace_ins"  # "huace_ins" | "huace_ins_le" | "dbc"
    dbc_path: str = ""
    leap_seconds: float = 18.0
    compute_localization: bool = True
    world_origin_utm: Tuple[float, float, float] = (440340.0, 4152450.0, 0.0)
    lever_arm_offset_m: Tuple[float, float] = (0.0, 0.0)
    tolerance_ms: float = 100.0


@dataclass
class CameraSpec:
    name: str = "front_cam"
    enabled: bool = True
    source: str = "ros2"  # "ros2" | "v4l2" | "mock_black" | "sim"
    topic: str = "/front_camera/color/image_raw"
    msg_type: str = "Image"  # "Image" | "CompressedImage"
    device: str = "/dev/video0"
    width: int = 640
    height: int = 360
    fps: int = 30
    undistort: bool = False
    intrinsics: List[float] = field(default_factory=list)
    dist_coeffs: List[float] = field(default_factory=list)
    tolerance_ms: float = 120.0


@dataclass
class LidarSpec:
    name: str = "main_lidar"
    enabled: bool = True
    source: str = "ros2"  # "ros2" | "sim"
    topic: str = "/rslidar_points"
    max_points: int = 0
    tolerance_ms: float = 120.0


@dataclass
class AlignmentConfig:
    rate_hz: float = 10.0
    master_sensor: str = "front_cam"
    fallback_to_clock: bool = True
    takeover_window_seconds: float = 3.0
    max_episode_seconds: float = 300.0
    flush_every_frames: int = 50
    video_backend: str = "raw_bmp"  # "raw_bmp" | "raw_png" | "auto" | "gstreamer_nvenc" | "opencv" | "ffmpeg" | "builtin_mp4"
    video_width: int = 0            # 0 = use CameraSpec.width; >0 resizes MP4 output (e.g. 960)
    video_height: int = 0           # 0 = use CameraSpec.height; >0 resizes MP4 output (e.g. 540)
    keyframe_interval_s: float = 0.0  # >0 extracts native-resolution raw keyframes every N seconds into keyframes/
    calibration_path: str = ""      # optional path to cotton.yaml / calibration file; auto-discovered if empty
    record_mode: str = "full"       # "full" (all enabled sensors) | "vla_only" (cameras + CAN only, skip LiDARs)
    lidar_dtype: str = "float16"    # "float16" (default training) | "float32" (SLAM mapping)
    enable_raw_streams: bool = True
    enable_raw_can: bool = True     # Lossless unfiltered SocketCAN frame sidecar (data.zarr/raw_can)


@dataclass
class StorageConfig:
    root_dir: str = "./data_store"
    db_path: str = ""
    max_disk_usage_pct: float = 85.0
    max_local_gb: float = 0.0
    protect_important_on_gc: bool = True

    def resolved_root(self, base_dir: Optional[Path] = None) -> Path:
        p = Path(self.root_dir)
        if not p.is_absolute() and base_dir is not None:
            p = (base_dir / p).resolve()
        return p

    def resolved_db_path(self, base_dir: Optional[Path] = None) -> Path:
        if self.db_path:
            p = Path(self.db_path)
            if not p.is_absolute() and base_dir is not None:
                p = (base_dir / p).resolve()
            return p
        return self.resolved_root(base_dir) / "catalog.db"


@dataclass
class UploadConfig:
    auto_upload: bool = True
    target_url: str = "file://./export_nas"
    chunk_size_mb: int = 10
    max_retries: int = 5
    timeout_sec: float = 30.0
    bandwidth_limit_mbps: float = 0.0
    rsa_private_key_path: str = ""
    delete_archive_after_upload: bool = True
    presets: List[Dict[str, str]] = field(
        default_factory=lambda: [
            {"label": "云服务器 HTTP 断点续传 (60.28.24.166)", "url": "http://60.28.24.166:9089"},
            {"label": "车载外接移动硬盘 / U盘 (/media/usb)", "url": "file:///media/usb/agv_episodes"},
            {"label": "本地导出目录 (./export_nas)", "url": "file://./export_nas"},
        ]
    )


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8088


@dataclass
class AppConfig:
    vehicle_id: str = "clamp_agv_01"
    profile_name: str = "clamp_newcar"
    ros2_rmw: str = "rmw_cyclonedds_cpp"
    perception_workspace_dir: str = ""
    auto_bringup_sensors: bool = False
    simulation_mode: bool = False
    can_chassis: CanChassisConfig = field(default_factory=CanChassisConfig)
    can_ins: CanInsConfig = field(default_factory=CanInsConfig)
    cameras: List[CameraSpec] = field(default_factory=list)
    lidars: List[LidarSpec] = field(default_factory=list)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    upload: UploadConfig = field(default_factory=UploadConfig)
    web: WebConfig = field(default_factory=WebConfig)
    config_path: str = ""
    runtime_settings_path: str = ""

    def enabled_cameras(self) -> List[CameraSpec]:
        return [c for c in self.cameras if c.enabled]

    def effective_master_sensor(self) -> str:
        """Select a valid live master sensor for alignment when cameras are toggled or mixed.

        Prefers the configured `alignment.master_sensor` when enabled and real (or non-camera);
        if configured master is disabled or `mock_black` while a real camera is enabled,
        locks onto the first enabled real camera (`v4l2`/`ros2`/`sim`), falling back to any
        enabled camera or `""` (system clock).
        """
        configured = str(self.alignment.master_sensor or "").strip()
        enabled_cams = self.enabled_cameras()
        cam_by_name = {c.name: c for c in enabled_cams}
        all_cam_names = {c.name for c in self.cameras}

        # Non-camera master sensor (e.g., chassis / lidar)
        if configured and configured not in all_cam_names:
            return configured

        real_cams = [c for c in enabled_cams if str(c.source).strip().lower() != "mock_black"]
        if configured in cam_by_name:
            if str(cam_by_name[configured].source).strip().lower() != "mock_black" or not real_cams:
                return configured
        if real_cams:
            return real_cams[0].name
        if enabled_cams:
            return enabled_cams[0].name
        return ""

    def enabled_lidars(self) -> List[LidarSpec]:
        return [l for l in self.lidars if l.enabled]

    def active_lidars(self) -> List[LidarSpec]:
        if self.alignment.record_mode == "vla_only":
            return []
        return self.enabled_lidars()

    def validate(self) -> None:
        self.vehicle_id = _sanitize_vehicle_id(self.vehicle_id)

        if self.alignment.rate_hz <= 0 or self.alignment.rate_hz > 100.0:
            raise ValueError(f"Invalid alignment.rate_hz: {self.alignment.rate_hz}")
        if self.alignment.flush_every_frames < 1:
            raise ValueError("alignment.flush_every_frames must be >= 1")
        norm_rmode = str(self.alignment.record_mode or "full").strip().lower()
        if norm_rmode not in ("full", "vla_only"):
            raise ValueError(f"Invalid alignment.record_mode: {self.alignment.record_mode!r}")
        self.alignment.record_mode = norm_rmode
        norm_ldtype = str(self.alignment.lidar_dtype or "float16").strip().lower()
        if norm_ldtype not in ("float16", "float32"):
            raise ValueError(f"Invalid alignment.lidar_dtype: {self.alignment.lidar_dtype!r}")
        self.alignment.lidar_dtype = norm_ldtype
        if int(self.alignment.video_width) < 0 or int(self.alignment.video_height) < 0:
            raise ValueError("alignment.video_width and video_height must be >= 0")
        if float(self.alignment.keyframe_interval_s) < 0.0:
            raise ValueError("alignment.keyframe_interval_s must be >= 0")
        if self.upload.chunk_size_mb < 1:
            raise ValueError("upload.chunk_size_mb must be >= 1")
        seen_names = set()
        for cam in self.cameras:
            if cam.name in seen_names:
                raise ValueError(f"Duplicate sensor name: {cam.name}")
            seen_names.add(cam.name)
            norm_src = str(cam.source or "ros2").strip().lower()
            if norm_src not in VALID_CAMERA_SOURCES:
                raise ValueError(
                    f"Invalid source {cam.source!r} for camera {cam.name} "
                    f"(expected one of {VALID_CAMERA_SOURCES})"
                )
            cam.source = norm_src
            if cam.width <= 0 or cam.height <= 0:
                raise ValueError(f"Invalid dimensions for camera {cam.name}")
        for lid in self.lidars:
            if lid.name in seen_names:
                raise ValueError(f"Duplicate sensor name: {lid.name}")
            seen_names.add(lid.name)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def find_project_root() -> Path:
    """Locate repository/project root containing configs/profiles if present."""
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "configs" / "profiles").exists():
            return parent
    return Path.cwd()


def list_available_profiles(project_root: Optional[Path] = None) -> List[str]:
    root = project_root or find_project_root()
    prof_dir = root / "configs" / "profiles"
    if not prof_dir.exists():
        return []
    return sorted(p.stem for p in prof_dir.glob("*.yaml"))


def resolve_profile_path(profile_or_path: str, project_root: Optional[Path] = None) -> Path:
    candidate = Path(profile_or_path)
    if candidate.exists():
        return candidate.resolve()
    root = project_root or find_project_root()
    by_name = root / "configs" / "profiles" / f"{profile_or_path}.yaml"
    if by_name.exists():
        return by_name.resolve()
    raise FileNotFoundError(f"Cannot find profile or config file: {profile_or_path}")


def resolve_dbc_path(dbc_path: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve a `.dbc` file path directly, relative to `base_dir`, or under `configs/dbc/`."""
    raw = Path(dbc_path.strip()).expanduser()
    if raw.is_file():
        return raw.resolve()
    roots: List[Path] = []
    if base_dir is not None:
        roots.append(base_dir.resolve())
    proj_root = find_project_root()
    if proj_root.resolve() not in roots:
        roots.append(proj_root.resolve())
    for root in roots:
        for cand in (root / raw, root / "configs" / "dbc" / raw.name):
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(f"Cannot find DBC file: {dbc_path}")


def _sanitize_vehicle_id(raw_id: str) -> str:
    s = str(raw_id).strip()
    if not s or "/" in s or "\\" in s or ".." in s:
        raise ValueError(f"Invalid vehicle_id: {raw_id!r}")
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", s).strip(".")
    if not clean or ".." in clean:
        raise ValueError(f"Invalid vehicle_id: {raw_id!r}")
    return clean


def _parse_tuple(val: Any, length: int, default: Tuple[float, ...]) -> Tuple[float, ...]:
    if isinstance(val, (list, tuple)) and len(val) == length:
        return tuple(float(x) for x in val)
    return default


def load_config(
    profile_or_path: Optional[str] = None,
    runtime_settings_path: Optional[str] = None,
    apply_runtime_overrides: bool = True,
) -> AppConfig:
    root = find_project_root()
    raw: Dict[str, Any] = {}
    resolved_cfg_path = ""

    if profile_or_path:
        cfg_file = resolve_profile_path(profile_or_path, root)
        resolved_cfg_path = str(cfg_file)
        with open(cfg_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    chassis_raw = raw.get("can_chassis", {}) or {}
    ins_raw = raw.get("can_ins", {}) or {}
    align_raw = raw.get("alignment", {}) or {}
    storage_raw = raw.get("storage", {}) or {}
    upload_raw = raw.get("upload", {}) or {}
    web_raw = raw.get("web", {}) or {}

    ins_World = _parse_tuple(
        ins_raw.get("world_origin_utm"), 3, (440340.0, 4152450.0, 0.0)
    )
    ins_offset = _parse_tuple(ins_raw.get("lever_arm_offset_m"), 2, (0.0, 0.0))
    ins_copy = dict(ins_raw)
    ins_copy["world_origin_utm"] = (ins_World[0], ins_World[1], ins_World[2])
    ins_copy["lever_arm_offset_m"] = (ins_offset[0], ins_offset[1])

    cameras = [CameraSpec(**c) for c in (raw.get("cameras") or [])]
    lidars = [LidarSpec(**l) for l in (raw.get("lidars") or [])]

    default_rt_path = runtime_settings_path or str(
        root / "configs" / f"runtime_{raw.get('profile_name', 'default')}.json"
    )

    cfg = AppConfig(
        vehicle_id=str(raw.get("vehicle_id", "clamp_agv_01")),
        profile_name=str(raw.get("profile_name", "clamp_newcar")),
        ros2_rmw=str(raw.get("ros2_rmw", "rmw_cyclonedds_cpp")),
        perception_workspace_dir=str(raw.get("perception_workspace_dir", "")),
        auto_bringup_sensors=bool(raw.get("auto_bringup_sensors", False)),
        simulation_mode=bool(raw.get("simulation_mode", False)),
        can_chassis=CanChassisConfig(**chassis_raw),
        can_ins=CanInsConfig(**ins_copy),
        cameras=cameras,
        lidars=lidars,
        alignment=AlignmentConfig(**align_raw),
        storage=StorageConfig(**storage_raw),
        upload=UploadConfig(**upload_raw),
        web=WebConfig(**web_raw),
        config_path=resolved_cfg_path,
        runtime_settings_path=default_rt_path,
    )

    if apply_runtime_overrides and default_rt_path and Path(default_rt_path).exists():
        try:
            with open(default_rt_path, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            apply_user_settings(cfg, overrides, persist=False)
        except Exception:
            pass

    cfg.validate()
    return cfg


def _normalize_camera_overrides(raw_cameras: Any) -> Dict[str, Dict[str, Any]]:
    """Normalize camera override payload from dict or list of `{name, ...}` dicts."""
    if raw_cameras is None:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_cameras, dict):
        for cname, patch in raw_cameras.items():
            if isinstance(patch, dict):
                out[str(cname).strip()] = dict(patch)
    elif isinstance(raw_cameras, list):
        for item in raw_cameras:
            if isinstance(item, dict) and item.get("name"):
                cname = str(item["name"]).strip()
                out[cname] = dict(item)
    else:
        raise ValueError("cameras override must be a dict or list of camera objects")
    return out


def apply_user_settings(
    cfg: AppConfig, updates: Dict[str, Any], persist: bool = True
) -> AppConfig:
    """Apply operator-editable settings from Web UI / API and optionally persist to JSON."""
    if "vehicle_id" in updates and updates["vehicle_id"]:
        cfg.vehicle_id = _sanitize_vehicle_id(str(updates["vehicle_id"]))
    if "target_url" in updates and updates["target_url"] is not None:
        cfg.upload.target_url = str(updates["target_url"]).strip()
    if "perception_workspace_dir" in updates and updates["perception_workspace_dir"] is not None:
        cfg.perception_workspace_dir = str(updates["perception_workspace_dir"]).strip()
    if "auto_upload" in updates:
        cfg.upload.auto_upload = bool(updates["auto_upload"])
    if "chunk_size_mb" in updates and int(updates["chunk_size_mb"]) >= 1:
        cfg.upload.chunk_size_mb = int(updates["chunk_size_mb"])
    if "bandwidth_limit_mbps" in updates:
        cfg.upload.bandwidth_limit_mbps = max(0.0, float(updates["bandwidth_limit_mbps"]))
    if not persist and "storage_root_dir" in updates and updates["storage_root_dir"]:
        candidate_root = str(updates["storage_root_dir"]).strip()
        # Allow profile YAML upgrades (e.g. ./data_store -> ../../data_store) to take effect
        # over legacy auto-saved default "./data_store" entries in runtime_*.json.
        if not (candidate_root == "./data_store" and cfg.storage.root_dir != "./data_store"):
            cfg.storage.root_dir = candidate_root
    if "max_episode_seconds" in updates and float(updates["max_episode_seconds"]) >= 5.0:
        cfg.alignment.max_episode_seconds = float(updates["max_episode_seconds"])
    if "max_disk_usage_pct" in updates:
        cfg.storage.max_disk_usage_pct = min(99.0, max(20.0, float(updates["max_disk_usage_pct"])))

    has_camera_update = "cameras" in updates and updates["cameras"] is not None
    if has_camera_update:
        cam_patches = _normalize_camera_overrides(updates["cameras"])
        cam_by_name = {c.name: c for c in cfg.cameras}
        for cname, patch in cam_patches.items():
            if cname not in cam_by_name:
                if persist:
                    raise ValueError(f"Unknown camera name: {cname!r}")
                continue
            cam = cam_by_name[cname]
            if "enabled" in patch:
                cam.enabled = bool(patch["enabled"])
            if "source" in patch and patch["source"] is not None:
                norm_src = str(patch["source"]).strip().lower()
                if norm_src == "disabled":
                    cam.enabled = False
                else:
                    if norm_src not in VALID_CAMERA_SOURCES:
                        raise ValueError(
                            f"Unsupported camera source {patch['source']!r} for {cname}"
                        )
                    cam.source = norm_src
                    if "enabled" not in patch:
                        cam.enabled = True
            if "device" in patch and patch["device"] is not None:
                cam.device = str(patch["device"]).strip()
            if "topic" in patch and patch["topic"] is not None:
                cam.topic = str(patch["topic"]).strip()
            if "width" in patch and int(patch["width"]) > 0:
                cam.width = int(patch["width"])
            if "height" in patch and int(patch["height"]) > 0:
                cam.height = int(patch["height"])
            if "fps" in patch and int(patch["fps"]) > 0:
                cam.fps = int(patch["fps"])

    cfg.validate()

    if persist and cfg.runtime_settings_path:
        rt_file = Path(cfg.runtime_settings_path)
        rt_file.parent.mkdir(parents=True, exist_ok=True)
        existing_has_cameras = False
        if rt_file.exists():
            try:
                old_obj = json.loads(rt_file.read_text(encoding="utf-8"))
                existing_has_cameras = isinstance(old_obj, dict) and "cameras" in old_obj
            except Exception:
                existing_has_cameras = False
        payload: Dict[str, Any] = {
            "vehicle_id": cfg.vehicle_id,
            "target_url": cfg.upload.target_url,
            "perception_workspace_dir": cfg.perception_workspace_dir,
            "auto_upload": cfg.upload.auto_upload,
            "chunk_size_mb": cfg.upload.chunk_size_mb,
            "bandwidth_limit_mbps": cfg.upload.bandwidth_limit_mbps,
            "storage_root_dir": cfg.storage.root_dir,
            "max_episode_seconds": cfg.alignment.max_episode_seconds,
            "max_disk_usage_pct": cfg.storage.max_disk_usage_pct,
        }
        if has_camera_update or existing_has_cameras:
            payload["cameras"] = [
                {
                    "name": c.name,
                    "enabled": bool(c.enabled),
                    "source": c.source,
                    "device": c.device,
                    "topic": c.topic,
                }
                for c in cfg.cameras
            ]
        tmp = rt_file.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        tmp.replace(rt_file)

    return copy.copy(cfg)
