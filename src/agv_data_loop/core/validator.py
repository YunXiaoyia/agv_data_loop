"""Episode integrity validator verifying metadata, Zarr arrays, LiDAR CSR lengths, and MP4 videos."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .video_writer import inspect_image_sequence, inspect_mp4_container
from .zarr_writer import EpisodeZarrWriter, read_zarr_array


@dataclass
class ValidationReport:
    valid: bool
    episode_dir: str
    num_frames: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "episode_dir": self.episode_dir,
            "num_frames": self.num_frames,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


def validate_episode(episode_dir: Path | str) -> ValidationReport:
    """Validate a completed episode directory against its recorded `metadata.json`."""
    ep_path = Path(episode_dir)
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {}

    meta_file = ep_path / "metadata.json"
    if not meta_file.exists():
        return ValidationReport(valid=False, episode_dir=str(ep_path), errors=["Missing metadata.json"])

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationReport(
            valid=False, episode_dir=str(ep_path), errors=[f"Corrupt metadata.json: {exc}"]
        )

    expected_t = int(meta.get("num_frames", 0))
    if expected_t <= 0:
        errors.append(f"Episode has invalid num_frames={expected_t}")

    zarr_dir = ep_path / "data.zarr"
    if not zarr_dir.exists():
        errors.append("Missing data.zarr directory")
        return ValidationReport(
            valid=False, episode_dir=str(ep_path), num_frames=expected_t, errors=errors
        )

    # 1. Validate timestamps
    try:
        ts = read_zarr_array(zarr_dir / "timestamps")
        if ts.shape != (expected_t,):
            errors.append(f"timestamps shape {ts.shape} != ({expected_t},)")
        elif expected_t >= 2:
            diffs = np.diff(ts)
            if not np.all(np.isfinite(ts)):
                errors.append("timestamps contains NaN or Inf")
            if not np.all(diffs > 0):
                bad = int(np.sum(diffs <= 0))
                errors.append(f"timestamps not strictly monotonic ({bad} non-increasing steps)")
            details["duration_s"] = round(float(ts[-1] - ts[0]), 4)
    except Exception as exc:
        errors.append(f"Failed reading timestamps: {exc}")

    # 2. Validate enabled state arrays recorded in metadata.json
    recorded_states = meta.get("enabled_states", [])
    for sname in recorded_states:
        expected_dim = EpisodeZarrWriter.STATE_DIMS.get(sname)
        arr_dir = zarr_dir / sname
        if not arr_dir.exists():
            errors.append(f"Missing state array data.zarr/{sname}")
            continue
        try:
            arr = read_zarr_array(arr_dir)
            if expected_dim is not None and arr.shape != (expected_t, expected_dim):
                errors.append(f"{sname} shape {arr.shape} != ({expected_t}, {expected_dim})")
            nan_rows = int(np.sum(np.isnan(arr).any(axis=1))) if arr.ndim == 2 and len(arr) else 0
            if nan_rows == expected_t and expected_t > 0:
                warnings.append(f"{sname} has 100% NaN rows (sensor never online during episode)")
        except Exception as exc:
            errors.append(f"Failed reading state array {sname}: {exc}")

    # 3. Validate context arrays
    for cname in ("drive_mode", "e_stop", "fault", "takeover_flag", "manual_mark"):
        c_dir = zarr_dir / "context" / cname
        if not c_dir.exists():
            errors.append(f"Missing context array data.zarr/context/{cname}")
            continue
        try:
            carr = read_zarr_array(c_dir)
            if carr.shape != (expected_t,):
                errors.append(f"context/{cname} shape {carr.shape} != ({expected_t},)")
        except Exception as exc:
            errors.append(f"Failed reading context/{cname}: {exc}")

    # 4. Validate LiDAR CSR structures
    recorded_lidars = meta.get("enabled_lidars", [])
    lidar_details: Dict[str, Any] = {}
    for lname in recorded_lidars:
        ldir = zarr_dir / "lidars" / lname
        if not ldir.exists():
            errors.append(f"Missing lidar group data.zarr/lidars/{lname}")
            continue
        try:
            llen = read_zarr_array(ldir / "lidar_len")
            ldata = read_zarr_array(ldir / "lidar_data")
            if llen.shape != (expected_t,):
                errors.append(f"lidars/{lname}/lidar_len shape {llen.shape} != ({expected_t},)")
            if np.any(llen < 0):
                errors.append(f"lidars/{lname}/lidar_len contains negative lengths")
            total_pts = int(np.sum(llen))
            if ldata.shape != (total_pts, 4):
                errors.append(
                    f"lidars/{lname}/lidar_data shape {ldata.shape} != (sum(lidar_len)={total_pts}, 4)"
                )
            expected_ldtype = meta.get("lidar_dtype")
            if expected_ldtype in ("float16", "float32") and ldata.dtype != np.dtype(expected_ldtype):
                errors.append(
                    f"lidars/{lname}/lidar_data dtype {ldata.dtype} != metadata {expected_ldtype}"
                )
            if total_pts > 0 and not np.all(np.isfinite(ldata)):
                errors.append(f"lidars/{lname}/lidar_data contains NaN or Inf")
            lidar_details[lname] = {"total_points": total_pts, "dtype": str(ldata.dtype)}
        except Exception as exc:
            errors.append(f"Failed reading lidar {lname}: {exc}")
    details["lidars"] = lidar_details

    # 5. Validate camera outputs (uncompressed image sequence or legacy MP4 video, frame count == T)
    recorded_cameras = meta.get("enabled_cameras", [])
    enc_reports = meta.get("video_encoding", {}) or {}
    video_details: Dict[str, Any] = {}
    for cam_name in recorded_cameras:
        cam_enc = enc_reports.get(cam_name) or {}
        if cam_enc.get("error"):
            errors.append(f"Video encoder error on {cam_name}: {cam_enc['error']}")

        mp4_path = ep_path / "videos" / f"{cam_name}.mp4"
        img_rel = str(cam_enc.get("dir") or f"images/{cam_name}")
        img_dir = ep_path / img_rel
        is_img_seq = cam_enc.get("storage_mode") == "image_sequence" or (
            img_dir.is_dir() and not mp4_path.exists()
        )

        if is_img_seq:
            img_fmt = str(cam_enc.get("image_format") or "") or None
            info = inspect_image_sequence(img_dir, image_format=img_fmt)
            video_details[cam_name] = info
            if not info["valid"]:
                errors.append(
                    f"Invalid image sequence {img_rel} for {cam_name}: {info.get('error')}"
                )
                continue
            if info["num_frames"] != expected_t:
                errors.append(
                    f"Image sequence {img_rel} frame count {info['num_frames']} != expected {expected_t}"
                )
        else:
            if not mp4_path.exists():
                errors.append(f"Missing camera video videos/{cam_name}.mp4")
                continue
            info = inspect_mp4_container(mp4_path)
            video_details[cam_name] = info
            if not info["valid"]:
                errors.append(f"Invalid MP4 container videos/{cam_name}.mp4: {info.get('error')}")
                continue
            if not info["faststart"]:
                errors.append(f"MP4 videos/{cam_name}.mp4 is not faststart (moov after mdat)")
            if info["num_frames"] != expected_t:
                errors.append(
                    f"MP4 videos/{cam_name}.mp4 frame count {info['num_frames']} != expected {expected_t}"
                )
    details["videos"] = video_details

    # 6. Validate alignment stats sum == T
    align_stats = meta.get("alignment_stats", {})
    for sname, st in align_stats.items():
        total_stat = int(st.get("new", 0)) + int(st.get("hold", 0)) + int(st.get("skip", 0))
        if total_stat != expected_t:
            errors.append(f"alignment_stats[{sname}] sum {total_stat} != {expected_t}")

    # 6b. Validate per-episode calibration snapshot when recorded
    calib_rel = meta.get("calibration_file")
    if calib_rel:
        calib_path = ep_path / str(calib_rel)
        if not calib_path.is_file():
            errors.append(f"Missing calibration snapshot {calib_rel}")
        else:
            try:
                calib_obj = json.loads(calib_path.read_text(encoding="utf-8"))
                if not isinstance(calib_obj, dict) or "cameras" not in calib_obj:
                    errors.append(f"Invalid calibration snapshot structure in {calib_rel}")
                else:
                    details["calibration_cameras"] = sorted(calib_obj["cameras"].keys())
            except Exception as exc:
                errors.append(f"Corrupt {calib_rel}: {exc}")

    # 6c. Validate extracted native-resolution keyframes when present
    kf_meta = meta.get("keyframes") or {}
    if isinstance(kf_meta, dict):
        if kf_meta.get("error"):
            errors.append(f"Keyframe sampler error: {kf_meta['error']}")
        expected_kf = int(kf_meta.get("images_written", 0) or 0)
        if expected_kf > 0:
            kf_index = ep_path / "keyframes" / "index.json"
            if not kf_index.is_file():
                errors.append("Missing keyframes/index.json")
            else:
                try:
                    idx_obj = json.loads(kf_index.read_text(encoding="utf-8"))
                    cams_map = idx_obj.get("cameras") or {}
                    actual_kf = 0
                    for _, entries in cams_map.items():
                        for ent in entries:
                            rel_f = ent.get("file", "")
                            if not rel_f or not (ep_path / rel_f).is_file():
                                errors.append(f"Missing keyframe file {rel_f}")
                            else:
                                actual_kf += 1
                    if actual_kf != expected_kf:
                        errors.append(f"keyframes count {actual_kf} != metadata {expected_kf}")
                    details["keyframes_written"] = actual_kf
                except Exception as exc:
                    errors.append(f"Corrupt keyframes/index.json: {exc}")

    # 7. Validate optional high-rate native streams (data.zarr/raw_streams) when present
    raw_dir = zarr_dir / "raw_streams"
    if raw_dir.exists():
        raw_details: Dict[str, int] = {}
        expected_raw_counts = meta.get("raw_stream_counts") or {}
        for sname in recorded_states:
            expected_dim = EpisodeZarrWriter.STATE_DIMS.get(sname)
            s_dir = raw_dir / sname
            if not s_dir.exists():
                errors.append(f"Missing raw stream group data.zarr/raw_streams/{sname}")
                continue
            try:
                rts = read_zarr_array(s_dir / "timestamps")
                rdata = read_zarr_array(s_dir / "data")
                n_raw = int(rts.shape[0]) if rts.ndim == 1 else -1
                if rts.ndim != 1:
                    errors.append(f"raw_streams/{sname}/timestamps invalid shape {rts.shape}")
                elif n_raw > 0 and not np.all(np.isfinite(rts)):
                    errors.append(f"raw_streams/{sname}/timestamps contains NaN or Inf")
                elif n_raw >= 2 and not np.all(np.diff(rts) >= 0):
                    errors.append(f"raw_streams/{sname}/timestamps not monotonic non-decreasing")
                if expected_dim is not None and rdata.shape != (max(0, n_raw), expected_dim):
                    errors.append(
                        f"raw_streams/{sname}/data shape {rdata.shape} != ({n_raw}, {expected_dim})"
                    )
                if sname == "chassis":
                    rctx = read_zarr_array(s_dir / "context")
                    if rctx.shape != (max(0, n_raw), 3):
                        errors.append(
                            f"raw_streams/chassis/context shape {rctx.shape} != ({n_raw}, 3)"
                        )
                if sname in expected_raw_counts and n_raw != int(expected_raw_counts[sname]):
                    errors.append(
                        f"raw_streams/{sname} count {n_raw} != metadata {expected_raw_counts[sname]}"
                    )
                raw_details[sname] = max(0, n_raw)
            except Exception as exc:
                errors.append(f"Failed reading raw_streams/{sname}: {exc}")
        details["raw_streams"] = raw_details

    # 8. Validate optional lossless unfiltered raw CAN sidecar (data.zarr/raw_can) when present
    raw_can_dir = zarr_dir / "raw_can"
    if raw_can_dir.exists():
        raw_can_details: Dict[str, int] = {}
        rc_meta_channels = (meta.get("raw_can") or {}).get("channels") or {}
        ch_names = sorted(
            {p.name for p in raw_can_dir.iterdir() if p.is_dir() and not p.name.startswith(".")}
            | set(rc_meta_channels.keys())
        )
        for ch in ch_names:
            cdir = raw_can_dir / ch
            if not cdir.is_dir():
                errors.append(f"Missing raw_can channel group data.zarr/raw_can/{ch}")
                continue
            try:
                cts = read_zarr_array(cdir / "timestamps")
                cids = read_zarr_array(cdir / "can_id")
                cdlc = read_zarr_array(cdir / "dlc")
                cdata = read_zarr_array(cdir / "data")
                n_can = int(cts.shape[0]) if cts.ndim == 1 else -1
                if cts.ndim != 1:
                    errors.append(f"raw_can/{ch}/timestamps invalid shape {cts.shape}")
                elif n_can > 0 and not np.all(np.isfinite(cts)):
                    errors.append(f"raw_can/{ch}/timestamps contains NaN or Inf")
                elif n_can >= 2 and not np.all(np.diff(cts) >= 0):
                    errors.append(f"raw_can/{ch}/timestamps not monotonic non-decreasing")
                if cids.shape != (max(0, n_can),):
                    errors.append(f"raw_can/{ch}/can_id shape {cids.shape} != ({n_can},)")
                if cdlc.shape != (max(0, n_can),):
                    errors.append(f"raw_can/{ch}/dlc shape {cdlc.shape} != ({n_can},)")
                elif n_can > 0 and np.any(cdlc > 8):
                    errors.append(f"raw_can/{ch}/dlc contains values > 8")
                if cdata.shape != (max(0, n_can), 8):
                    errors.append(f"raw_can/{ch}/data shape {cdata.shape} != ({n_can}, 8)")
                if ch in rc_meta_channels and n_can != int(rc_meta_channels[ch].get("frames", n_can)):
                    errors.append(
                        f"raw_can/{ch} count {n_can} != metadata {rc_meta_channels[ch].get('frames')}"
                    )
                raw_can_details[ch] = max(0, n_can)
            except Exception as exc:
                errors.append(f"Failed reading raw_can/{ch}: {exc}")
        details["raw_can"] = raw_can_details

    return ValidationReport(
        valid=len(errors) == 0,
        episode_dir=str(ep_path),
        num_frames=expected_t,
        errors=errors,
        warnings=warnings,
        details=details,
    )
