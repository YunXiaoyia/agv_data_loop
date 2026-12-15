"""Episode lifecycle recorder coordinating Zarr micro-batching, lockstep MP4 encoding, and validation."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..catalog.sqlite_store import normalize_tags
from ..collectors.raw_can_recorder import RawCanSidecarCollector
from ..config import AppConfig
from ..uploader.base import compute_dir_size
from .aligner import AlignedFrame
from .calibration_snapshot import build_calibration_snapshot
from .context_tracker import DrivingContextTracker
from .ring_buffer import SensorRingBuffer
from .validator import ValidationReport, validate_episode
from .video_writer import (
    AsyncCameraVideoWriter,
    AsyncKeyframeSampler,
    AsyncRawImageSequenceWriter,
    image_sequence_format_for_backend,
    is_image_sequence_backend,
)
from .zarr_writer import EpisodeZarrWriter


SCHEMA_UNITS = {
    "timestamps": "unix_epoch_seconds (float64)",
    "chassis": "[steering_deg, speed_mps(signed:R<0,D>=0), throttle_pct, brake_mpa, gear(0=P,1=R,2=N,3=D)]",
    "arm": "[fork_height_m, pitch_raw, clamp_width_m, lateral_shift_m, left_travel_m, right_travel_m]",
    "action_cmd": "[target_steering_deg, target_speed_mps(signed), target_brake_mpa, target_gear, fork_mode, target_fork_height_m, tilt_mode, target_tilt_raw, clamp_mode, target_clamp_width_m, lateral_mode, target_lateral_m, wire_enable]",
    "imu": "[wx_rad_s, wy_rad_s, wz_rad_s, ax_mps2, ay_mps2, az_mps2, roll_deg, pitch_deg, heading_deg, ins_status]",
    "rtk": "[lat_deg, lon_deg, alt_m, vel_e_mps, vel_n_mps, vel_u_mps, std_e_m, std_n_m, sats_used, gnss_status]",
    "localization": "[map_x_m, map_y_m, map_z_m, yaw_deg, speed_mps]",
    "lidars": "CSR variable-length [x_m, y_m, z_m, intensity] float16/float32",
    "raw_streams": "native-rate CAN/INS streams (timestamps float64 + data float32 + chassis context int8)",
    "raw_can": "lossless unfiltered SocketCAN frames per channel (timestamps float64, can_id uint32, dlc uint8, data uint8[8])",
}


class ActiveEpisodeRecorder:
    """Manages a single recording episode in a staging directory until atomically finalized."""

    _seq_counter = 0

    def __init__(
        self,
        cfg: AppConfig,
        episodes_root: Path,
        operator_note: str = "",
        tags: Optional[Sequence[str]] = None,
        state_buffers: Optional[Dict[str, SensorRingBuffer]] = None,
        initial_raw_cursors: Optional[Dict[str, int]] = None,
        raw_can_collector: Optional[RawCanSidecarCollector] = None,
        initial_raw_can_cursors: Optional[Dict[str, int]] = None,
        base_dir: Optional[Path] = None,
        task_provider: Optional[Callable[[Optional[float]], Dict[str, Any]]] = None,
    ) -> None:
        ActiveEpisodeRecorder._seq_counter += 1
        now = time.time()
        dt_str = datetime.datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
        self.episode_id = f"{cfg.vehicle_id}_{dt_str}_{ActiveEpisodeRecorder._seq_counter:03d}"
        self.cfg = cfg
        self.base_dir = base_dir
        self.task_provider = task_provider
        self.record_mode = str(cfg.alignment.record_mode or "full").strip().lower()
        self.lidar_dtype = str(cfg.alignment.lidar_dtype or "float16").strip().lower()
        self.operator_note = str(operator_note or "").strip()[:120]
        self.tags = normalize_tags(tags)
        self.created_at = now
        self.first_slot_time: Optional[float] = None
        self.last_slot_time: Optional[float] = None

        self.episodes_root = Path(episodes_root)
        self.episodes_root.mkdir(parents=True, exist_ok=True)
        self.staging_dir = self.episodes_root / f".recording_{self.episode_id}"
        self.final_dir = self.episodes_root / self.episode_id
        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot sensor & kinematic calibration at episode start
        self.calibration_snapshot = build_calibration_snapshot(cfg, base_dir=self.base_dir)
        (self.staging_dir / "calibration.json").write_text(
            json.dumps(self.calibration_snapshot, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self.enabled_states: List[str] = []
        if cfg.can_chassis.enabled:
            self.enabled_states.extend(["chassis", "arm", "action_cmd"])
        if cfg.can_ins.enabled:
            self.enabled_states.extend(["imu", "rtk"])
            if cfg.can_ins.compute_localization:
                self.enabled_states.append("localization")

        self.enabled_cameras = cfg.enabled_cameras()
        self.enabled_lidars = cfg.active_lidars()

        self.context_tracker = DrivingContextTracker(
            rate_hz=cfg.alignment.rate_hz,
            takeover_window_seconds=cfg.alignment.takeover_window_seconds,
        )

        self._raw_lock = threading.Lock()
        self._state_buffers: Dict[str, SensorRingBuffer] = dict(state_buffers or {})
        self._raw_cursors: Dict[str, int] = {}
        for sname in self.enabled_states:
            if initial_raw_cursors is not None and sname in initial_raw_cursors:
                self._raw_cursors[sname] = int(initial_raw_cursors[sname])
            elif sname in self._state_buffers:
                self._raw_cursors[sname] = self._state_buffers[sname].latest_seq()

        self._raw_can_collector: Optional[RawCanSidecarCollector] = (
            raw_can_collector if cfg.alignment.enable_raw_can else None
        )
        self._raw_can_cursors: Dict[str, int] = {}
        raw_can_specs: List[Dict[str, Any]] = []
        if self._raw_can_collector is not None:
            raw_can_specs = self._raw_can_collector.channel_specs_list()
            latest_can = self._raw_can_collector.latest_cursors()
            for spec in raw_can_specs:
                ch = str(spec["channel"])
                if initial_raw_can_cursors is not None and ch in initial_raw_can_cursors:
                    self._raw_can_cursors[ch] = int(initial_raw_can_cursors[ch])
                else:
                    self._raw_can_cursors[ch] = int(latest_can.get(ch, 0))

        self.zarr_writer = EpisodeZarrWriter(
            zarr_path=self.staging_dir / "data.zarr",
            enabled_states=self.enabled_states,
            lidar_names=[l.name for l in self.enabled_lidars],
            flush_every_frames=cfg.alignment.flush_every_frames,
            attrs={
                "schema_version": "agv_data_loop_v1",
                "episode_id": self.episode_id,
                "vehicle_id": cfg.vehicle_id,
                "rate_hz": cfg.alignment.rate_hz,
                "record_mode": self.record_mode,
                "lidar_dtype": self.lidar_dtype,
            },
            enable_raw_streams=cfg.alignment.enable_raw_streams,
            lidar_dtype=self.lidar_dtype,
            raw_can_channels=raw_can_specs,
        )

        self.video_writers: Dict[str, Any] = {}
        use_raw_images = is_image_sequence_backend(cfg.alignment.video_backend)
        raw_img_fmt = image_sequence_format_for_backend(cfg.alignment.video_backend)
        for cam in self.enabled_cameras:
            if use_raw_images:
                self.video_writers[cam.name] = AsyncRawImageSequenceWriter(
                    output_dir=self.staging_dir / "images" / cam.name,
                    width=cam.width,
                    height=cam.height,
                    image_format=raw_img_fmt,
                    rel_dir=f"images/{cam.name}",
                )
            else:
                vid_w = int(cfg.alignment.video_width) if int(cfg.alignment.video_width) > 0 else cam.width
                vid_h = int(cfg.alignment.video_height) if int(cfg.alignment.video_height) > 0 else cam.height
                self.video_writers[cam.name] = AsyncCameraVideoWriter(
                    output_path=self.staging_dir / "videos" / f"{cam.name}.mp4",
                    width=vid_w,
                    height=vid_h,
                    fps=cfg.alignment.rate_hz,
                    preferred_backend=cfg.alignment.video_backend,
                )

        kf_interval = 0.0 if use_raw_images else float(cfg.alignment.keyframe_interval_s)
        self.keyframe_sampler = AsyncKeyframeSampler(
            keyframes_root=self.staging_dir / "keyframes",
            interval_s=kf_interval,
        )
        self._sensor_offsets_ms: Dict[str, List[float]] = {}
        self._anchor_counts: Dict[str, int] = {}

    @property
    def num_frames(self) -> int:
        return self.zarr_writer.num_frames

    @property
    def duration_s(self) -> float:
        if self.first_slot_time is None or self.last_slot_time is None:
            return 0.0
        return max(0.0, self.last_slot_time - self.first_slot_time)

    def mark_event(self, note: str = "operator_bookmark") -> None:
        self.context_tracker.trigger_manual_mark(note=note)

    def drain_raw_streams(self, detach_buffers: bool = False) -> None:
        """Flush buffered native-rate CAN/INS samples since episode start/last drain into raw_streams."""
        if not self.cfg.alignment.enable_raw_streams:
            with self._raw_lock:
                if detach_buffers:
                    self._state_buffers = {}
                if self._raw_can_collector is not None:
                    drained, next_cursors = self._raw_can_collector.drain_since(self._raw_can_cursors)
                    self._raw_can_cursors = next_cursors
                    for ch, frames in drained.items():
                        if frames:
                            self.zarr_writer.append_raw_can_frames(ch, frames)
                    if detach_buffers:
                        self._raw_can_collector = None
            return
        with self._raw_lock:
            for sname, buf in self._state_buffers.items():
                if sname not in self.enabled_states:
                    continue
                after_seq = self._raw_cursors.get(sname, 0)
                samples, latest_seq = buf.drain_since(after_seq)
                self._raw_cursors[sname] = latest_seq
                if samples:
                    self.zarr_writer.append_raw_samples(
                        sname, [(s.timestamp, s.decode()) for s in samples]
                    )
            if detach_buffers:
                self._state_buffers = {}
            if self._raw_can_collector is not None:
                drained, next_cursors = self._raw_can_collector.drain_since(self._raw_can_cursors)
                self._raw_can_cursors = next_cursors
                for ch, frames in drained.items():
                    if frames:
                        self.zarr_writer.append_raw_can_frames(ch, frames)
                if detach_buffers:
                    self._raw_can_collector = None

    def record_aligned_frame(self, frame: AlignedFrame) -> None:
        if self.first_slot_time is None:
            self.first_slot_time = frame.slot_time
        self.last_slot_time = frame.slot_time
        anchor = str(frame.anchor_source or "unknown")
        self._anchor_counts[anchor] = self._anchor_counts.get(anchor, 0) + 1
        for sname, sval in frame.sensors.items():
            if sval.status != "skip":
                self._sensor_offsets_ms.setdefault(sname, []).append(float(sval.offset_ms))

        state_vecs: Dict[str, Optional[np.ndarray]] = {}
        drive_mode = -1
        e_stop = 0
        fault = 0

        if "chassis" in self.enabled_states:
            c_item = frame.sensors.get("chassis")
            if c_item is not None and c_item.data is not None:
                payload = c_item.data
                if isinstance(payload, dict):
                    state_vecs["chassis"] = payload.get("vector")
                    ctx = payload.get("context") or {}
                    drive_mode = int(ctx.get("drive_mode", -1))
                    e_stop = int(ctx.get("e_stop", 0))
                    fault = int(ctx.get("fault", 0))
                else:
                    state_vecs["chassis"] = payload
            else:
                state_vecs["chassis"] = None

        for sname in ("arm", "imu", "rtk", "localization"):
            if sname in self.enabled_states:
                s_item = frame.sensors.get(sname)
                state_vecs[sname] = s_item.data if s_item is not None else None

        if "action_cmd" in self.enabled_states:
            cmd_item = frame.sensors.get("action_cmd")
            if cmd_item is not None and cmd_item.data is not None:
                state_vecs["action_cmd"] = cmd_item.data
            else:
                # Pure manual driving or idle controller -> finite zero vector with wire_enable=0.0
                state_vecs["action_cmd"] = np.zeros(
                    (EpisodeZarrWriter.STATE_DIMS["action_cmd"],), dtype=np.float32
                )

        self.context_tracker.step(
            timestamp=frame.slot_time,
            drive_mode=drive_mode,
            e_stop=e_stop,
            fault=fault,
        )

        lidar_clouds: Dict[str, Optional[np.ndarray]] = {}
        for lid in self.enabled_lidars:
            l_item = frame.sensors.get(lid.name)
            lidar_clouds[lid.name] = l_item.data if l_item is not None else None

        frame_idx = self.zarr_writer.num_frames
        self.drain_raw_streams()
        self.zarr_writer.append_frame(
            timestamp=frame.slot_time,
            state_vectors=state_vecs,
            lidar_clouds=lidar_clouds,
        )

        # Submit every camera frame (None -> black placeholder frame to maintain exact T lockstep)
        native_new_frames: Dict[str, np.ndarray] = {}
        for cam in self.enabled_cameras:
            v_item = frame.sensors.get(cam.name)
            rgb = v_item.data if v_item is not None else None
            self.video_writers[cam.name].submit_frame(rgb)
            if (
                v_item is not None
                and v_item.status == "new"
                and rgb is not None
                and str(cam.source).strip().lower() != "mock_black"
            ):
                native_new_frames[cam.name] = rgb

        if native_new_frames:
            self.keyframe_sampler.maybe_submit_slot(frame_idx, frame.slot_time, native_new_frames)

    def finalize(self, alignment_stats: Dict[str, Dict[str, int]]) -> Optional[Dict[str, Any]]:
        """Flush writers, relocate MP4 moov atoms, write metadata.json, rename, and validate."""
        self.drain_raw_streams(detach_buffers=True)
        total_frames = self.zarr_writer.num_frames
        if total_frames == 0:
            for vw in self.video_writers.values():
                vw.close()
            self.keyframe_sampler.close()
            self.zarr_writer.close()
            shutil.rmtree(self.staging_dir, ignore_errors=True)
            return None

        video_reports: Dict[str, Any] = {}
        for cam_name, vw in self.video_writers.items():
            video_reports[cam_name] = vw.close()
        keyframe_report = self.keyframe_sampler.close()

        ctx_arrays = self.context_tracker.export_arrays()
        self.zarr_writer.close(context_arrays=ctx_arrays)

        ctx_summary = self.context_tracker.summary()
        raw_counts = dict(self.zarr_writer.raw_stream_counts)
        raw_can_meta = self.zarr_writer.raw_can_summary()
        raw_can_counts = dict(self.zarr_writer.raw_can_counts)
        start_t = float(self.first_slot_time or self.created_at)
        end_t = float(self.last_slot_time or time.time())
        duration = round(max(0.0, end_t - start_t), 4)

        task_context: Dict[str, Any] = {}
        if self.task_provider is not None:
            try:
                task_context = self.task_provider(start_t) or {}
            except Exception:
                task_context = {}
        language_instruction = str(task_context.get("language_instruction") or self.operator_note or "")

        units_meta = dict(SCHEMA_UNITS)
        units_meta["lidars"] = f"CSR variable-length [x_m, y_m, z_m, intensity] {self.lidar_dtype}"

        recorded_sensor_names = (
            set(self.enabled_states)
            | {c.name for c in self.enabled_cameras}
            | {l.name for l in self.enabled_lidars}
        )
        filtered_align_stats = {
            k: v for k, v in alignment_stats.items() if k in recorded_sensor_names
        }
        alignment_offset_ms: Dict[str, Dict[str, Any]] = {}
        for sname in sorted(recorded_sensor_names):
            vals = self._sensor_offsets_ms.get(sname)
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            abs_arr = np.abs(arr)
            alignment_offset_ms[sname] = {
                "n": int(len(arr)),
                "mean_ms": round(float(arr.mean()), 3),
                "p50_ms": round(float(np.median(arr)), 3),
                "abs_p95_ms": round(float(np.percentile(abs_arr, 95)), 3),
                "abs_max_ms": round(float(abs_arr.max()), 3),
            }

        metadata = {
            "schema_version": "agv_data_loop_v1",
            "episode_id": self.episode_id,
            "vehicle_id": self.cfg.vehicle_id,
            "profile_name": self.cfg.profile_name,
            "record_mode": self.record_mode,
            "vla_only": self.record_mode == "vla_only",
            "start_time": start_t,
            "end_time": end_t,
            "duration_s": duration,
            "num_frames": total_frames,
            "rate_hz": self.cfg.alignment.rate_hz,
            "lidar_dtype": self.lidar_dtype,
            "operator_note": self.operator_note,
            "language_instruction": language_instruction,
            "tags": self.tags,
            "calibration_file": "calibration.json",
            "enabled_states": self.enabled_states,
            "enabled_cameras": [c.name for c in self.enabled_cameras],
            "camera_sources": {c.name: c.source for c in self.enabled_cameras},
            "camera_devices": {
                c.name: c.device for c in self.enabled_cameras if c.source == "v4l2"
            },
            "enabled_lidars": [l.name for l in self.enabled_lidars],
            "units": units_meta,
            "context": ctx_summary,
            "task_context": task_context,
            "alignment_stats": filtered_align_stats,
            "alignment_anchors": dict(self._anchor_counts),
            "alignment_offset_ms": alignment_offset_ms,
            "raw_stream_counts": raw_counts,
            "raw_can": raw_can_meta,
            "raw_can_counts": raw_can_counts,
            "video_encoding": video_reports,
            "keyframes": keyframe_report,
        }

        meta_path = self.staging_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        if self.final_dir.exists():
            shutil.rmtree(self.final_dir, ignore_errors=True)
        os.replace(self.staging_dir, self.final_dir)

        val_report: ValidationReport = validate_episode(self.final_dir)
        size_bytes = compute_dir_size(self.final_dir)

        return {
            "episode_id": self.episode_id,
            "vehicle_id": self.cfg.vehicle_id,
            "profile_name": self.cfg.profile_name,
            "start_time": start_t,
            "end_time": end_t,
            "duration_s": duration,
            "num_frames": total_frames,
            "rate_hz": self.cfg.alignment.rate_hz,
            "local_dir": str(self.final_dir),
            "size_bytes": size_bytes,
            "has_takeover": ctx_summary["has_takeover"],
            "takeover_count": ctx_summary["takeover_count"],
            "e_stop_count": ctx_summary["e_stop_count"],
            "manual_mark_count": ctx_summary["manual_mark_count"],
            "tags": self.tags,
            "operator_note": self.operator_note,
            "raw_stream_counts": raw_counts,
            "raw_can_counts": raw_can_counts,
            "valid_status": "VALID" if val_report.valid else "INVALID",
            "valid_errors": val_report.errors,
            "upload_status": "PENDING" if val_report.valid else "SKIPPED",
            "summary": {
                "warnings": val_report.warnings,
                "videos": video_reports,
                "segments": ctx_summary["segments"],
                "raw_streams": raw_counts,
                "raw_can": raw_can_counts,
            },
            "events": ctx_summary["events"],
            "validation": val_report.to_dict(),
            "created_at": self.created_at,
        }
