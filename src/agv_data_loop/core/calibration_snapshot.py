"""Per-episode sensor & kinematic calibration snapshot builder (`calibration.json`).

Captures camera intrinsics (both native 1080p for `keyframes/` and scaled resolution for MP4 `videos/`),
LiDAR-to-camera 4x4 extrinsics, INS lever-arm / UTM origin, and forklift arm dynamic linkage parameters,
along with SHA256 fingerprints of any live calibration YAML files read from the vehicle.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..config import AppConfig, find_project_root
from .video_writer import is_image_sequence_backend


def _file_fingerprint(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    st = path.stat()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest()[:16],
        "mtime": round(float(st.st_mtime), 3),
        "size_bytes": int(st.st_size),
    }


def _discover_live_cotton_yaml(cfg: AppConfig, root: Path) -> Optional[Path]:
    candidates: List[Path] = []
    if cfg.alignment.calibration_path:
        p = Path(cfg.alignment.calibration_path).expanduser()
        if not p.is_absolute():
            p = (root / p).resolve()
        candidates.append(p)

    if cfg.perception_workspace_dir:
        ws = Path(cfg.perception_workspace_dir).expanduser()
        if not ws.is_absolute():
            ws = (root / ws).resolve()
        candidates.append(ws / "src" / "perception" / "cotton_bale_detect" / "config" / "cotton.yaml")
        candidates.append(ws / "src" / "perception" / "obstacle_detect" / "config" / "perception.yaml")

    # Sibling workspace fallback on development/vehicle hosts
    candidates.append(root.parent / "Zcm_High_Lift_Agv" / "src" / "perception" / "cotton_bale_detect" / "config" / "cotton.yaml")
    candidates.append(root.parent / "Zcm_Flip_Agv" / "src" / "perception" / "obstacle_detect" / "config" / "perception.yaml")
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def _scale_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> Dict[str, Any]:
    sx = float(dst_w) / float(max(1, src_w))
    sy = float(dst_h) / float(max(1, src_h))
    fx_s = round(fx * sx, 6)
    fy_s = round(fy * sy, 6)
    cx_s = round(cx * sx, 6)
    cy_s = round(cy * sy, 6)
    return {
        "width": int(dst_w),
        "height": int(dst_h),
        "scale_xy": [round(sx, 6), round(sy, 6)],
        "fx": fx_s,
        "fy": fy_s,
        "cx": cx_s,
        "cy": cy_s,
        "K": [
            [fx_s, 0.0, cx_s],
            [0.0, fy_s, cy_s],
            [0.0, 0.0, 1.0],
        ],
    }


def build_calibration_snapshot(cfg: AppConfig, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Assemble a self-contained `calibration.json` dictionary for the current episode."""
    root = (base_dir or find_project_root()).resolve()
    source_files: List[Dict[str, Any]] = []

    bundled_data: Dict[str, Any] = {}
    bundled_path = root / "configs" / "calibration" / f"{cfg.profile_name}_calibration.yaml"
    if bundled_path.is_file():
        try:
            bundled_data = yaml.safe_load(bundled_path.read_text(encoding="utf-8")) or {}
            source_files.append(_file_fingerprint(bundled_path))
        except Exception:
            bundled_data = {}

    live_cotton: Dict[str, Any] = {}
    live_cotton_path = _discover_live_cotton_yaml(cfg, root)
    if live_cotton_path is not None:
        try:
            live_cotton = yaml.safe_load(live_cotton_path.read_text(encoding="utf-8")) or {}
            source_files.append(_file_fingerprint(live_cotton_path))
        except Exception:
            live_cotton = {}

    extrinsics: Dict[str, Any] = dict(bundled_data.get("extrinsics_lidar_to_camera") or {})
    # Live cotton.yaml overrides bundled extrinsics when available on the vehicle
    live_ext_map = (
        ("front_cam", "child4_to_camera_extrinsic"),
        ("left_cam", "child4_to_camera1_extrinsic"),
        ("right_cam", "child4_to_camera3_extrinsic"),
    )
    for cam_key, yaml_key in live_ext_map:
        blk = live_cotton.get(yaml_key)
        if isinstance(blk, dict) and isinstance(blk.get("sensor_calib"), list):
            extrinsics[cam_key] = {
                "source_frame": "front_lidar",
                "target_frame": cam_key,
                "raw_sensor_name": blk.get("sensor_name", ""),
                "raw_target_name": blk.get("target_sensor_name", ""),
                "matrix_4x4": blk["sensor_calib"],
            }

    live_int_map = {
        "front_cam": "camera_intrinsic",
        "left_cam": "camera1_intrinsic",
        "right_cam": "camera3_intrinsic",
    }
    bundled_cam_int = bundled_data.get("camera_intrinsics") or {}

    use_raw_seq = is_image_sequence_backend(cfg.alignment.video_backend)
    cameras_calib: Dict[str, Any] = {}
    for cam in cfg.enabled_cameras():
        nat_w = int(cam.width)
        nat_h = int(cam.height)
        vid_w = nat_w if use_raw_seq else (int(cfg.alignment.video_width) or nat_w)
        vid_h = nat_h if use_raw_seq else (int(cfg.alignment.video_height) or nat_h)

        fx, fy, cx, cy = 0.0, 0.0, nat_w * 0.5, nat_h * 0.5
        dist = list(cam.dist_coeffs) if cam.dist_coeffs else [0.0, 0.0, 0.0, 0.0, 0.0]

        if len(cam.intrinsics) >= 4:
            fx, fy, cx, cy = (float(cam.intrinsics[0]), float(cam.intrinsics[1]), float(cam.intrinsics[2]), float(cam.intrinsics[3]))
        elif cam.name in bundled_cam_int:
            bc = bundled_cam_int[cam.name]
            fx = float(bc.get("fx", fx))
            fy = float(bc.get("fy", fy))
            cx = float(bc.get("cx", cx))
            cy = float(bc.get("cy", cy))
            if bc.get("dist_coeffs"):
                dist = [float(x) for x in bc["dist_coeffs"]]

        live_ik = live_int_map.get(cam.name)
        if live_ik and isinstance(live_cotton.get(live_ik), dict):
            lk = live_cotton[live_ik].get("cam_K")
            if isinstance(lk, list) and len(lk) >= 2 and len(lk[0]) >= 3 and len(lk[1]) >= 3:
                fx = float(lk[0][0])
                cx = float(lk[0][2])
                fy = float(lk[1][1])
                cy = float(lk[1][2])

        cam_entry: Dict[str, Any] = {
            "topic": cam.topic,
            "source": cam.source,
            "undistorted_by_driver": bool(bundled_data.get("images_undistorted_by_driver", cam.source == "ros2")),
            "raw_dist_coeffs": dist,
            "native_intrinsics": _scale_intrinsics(fx, fy, cx, cy, nat_w, nat_h, nat_w, nat_h),
            "video_intrinsics": _scale_intrinsics(fx, fy, cx, cy, nat_w, nat_h, vid_w, vid_h),
        }
        if cam.name in extrinsics:
            cam_entry["extrinsic_from_front_lidar"] = extrinsics[cam.name]
        cameras_calib[cam.name] = cam_entry

    arm_kin = dict(bundled_data.get("arm_kinematics") or {})
    if "arm_angle_change" in live_cotton:
        arm_kin["arm_angle_change_deg"] = float(live_cotton["arm_angle_change"])
    arm_kin["fork_wheel_offset_mm"] = float(cfg.can_chassis.fork_wheel_offset_mm)
    arm_kin["clamp_base_mm"] = float(cfg.can_chassis.clamp_base_mm)

    ppc_to_vehicle = live_cotton.get("ppc_to_vehicle") or bundled_data.get("ppc_to_vehicle") or {}
    cpc4_to_ppc = live_cotton.get("cpc4_to_ppc") or bundled_data.get("cpc4_to_ppc") or {}

    return {
        "schema_version": "agv_calibration_v1",
        "captured_at": round(time.time(), 3),
        "vehicle_id": cfg.vehicle_id,
        "profile_name": cfg.profile_name,
        "record_mode": cfg.alignment.record_mode,
        "chassis_protocol": cfg.can_chassis.protocol,
        "source_files": source_files,
        "cameras": cameras_calib,
        "lidar_rig": {
            "ppc_to_vehicle": ppc_to_vehicle,
            "cpc4_to_ppc": cpc4_to_ppc,
            "enabled_lidars": [{"name": l.name, "topic": l.topic} for l in cfg.active_lidars()],
        },
        "arm_kinematics": arm_kin,
        "ins_localization": {
            "world_origin_utm": list(cfg.can_ins.world_origin_utm),
            "lever_arm_offset_m": list(cfg.can_ins.lever_arm_offset_m),
            "leap_seconds": float(cfg.can_ins.leap_seconds),
        },
    }
