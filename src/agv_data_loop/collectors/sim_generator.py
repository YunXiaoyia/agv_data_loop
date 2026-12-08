"""Full-chain forklift hardware simulator feeding genuine binary CAN frames, RGB images, and 3D LiDAR.

Allows testing and demonstrating the complete `agv_data_loop` closed-loop pipeline on any
developer laptop or CI runner without physical CAN/ROS2 hardware.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..config import CameraSpec, LidarSpec
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector
from .can_chassis import (
    ChassisCanCollector,
    encode_jiabao_control_frames,
    encode_jiabao_frames,
)
from .can_ins_rtk import InsRtkCanCollector, encode_huace_frames
from .raw_can_recorder import RawCanSidecarCollector
from .ros2_std_bridge import format_decision_task_instruction


def render_synthetic_forklift_view(
    width: int,
    height: int,
    cam_index: int,
    sim_time: float,
    drive_mode: int,
    fork_height_m: float,
) -> np.ndarray:
    """Generate a fast vectorized synthetic warehouse camera image (H, W, 3) uint8."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    horizon = height // 2

    # Ceiling / sky gradient & warehouse floor
    img[:horizon, :] = (28, 36, 52) if drive_mode == 1 else (58, 32, 32)
    img[horizon:, :] = (46, 50, 56)

    # Animated corridor lane stripes
    stripe_x = int((sim_time * 45.0 + cam_index * 40) % max(16, width // 3))
    img[horizon:, max(0, width // 4 - 3) : min(width, width // 4 + 3)] = (210, 185, 60)
    img[horizon:, max(0, 3 * width // 4 - 3) : min(width, 3 * width // 4 + 3)] = (210, 185, 60)

    # Moving target pallet box
    box_cx = int(width * 0.5 + math.sin(sim_time * 0.9 + cam_index) * (width * 0.18))
    box_w = max(18, width // 7)
    box_h = max(16, height // 5)
    y0 = max(horizon - box_h // 2, 4)
    y1 = min(height - 8, y0 + box_h)
    x0 = max(4, box_cx - box_w // 2)
    x1 = min(width - 4, box_cx + box_w // 2)
    img[y0:y1, x0:x1] = (52, 168, 125) if drive_mode == 1 else (235, 140, 52)

    # Fork height bar on left edge
    bar_h = int(min(1.0, max(0.05, fork_height_m / 2.5)) * (height - 16))
    img[height - 8 - bar_h : height - 8, 6:14] = (80, 190, 250)

    # Moving scan marker at top
    img[4:10, stripe_x : min(width, stripe_x + 18)] = (240, 245, 250)
    return img


def generate_synthetic_pointcloud(num_points: int, sim_time: float) -> np.ndarray:
    """Generate a synthetic `(N, 4)` `[x, y, z, intensity]` warehouse LiDAR point cloud."""
    n = max(64, min(2048, int(num_points) if num_points > 0 else 512))
    angles = np.linspace(-math.pi, math.pi, n, dtype=np.float32)
    r = 6.0 + 1.5 * np.sin(3.0 * angles + float(sim_time))
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    z = 0.4 * np.cos(2.0 * angles)
    intensity = 100.0 + 80.0 * np.abs(np.sin(angles))
    return np.stack([x, y, z, intensity], axis=1).astype(np.float32)


class SimVehicleCollector(BaseCollector):
    """Generates live CAN frames, camera streams, and LiDAR clouds in background threads."""

    def __init__(
        self,
        chassis_collector: Optional[ChassisCanCollector],
        ins_collector: Optional[InsRtkCanCollector],
        cameras: Sequence[CameraSpec],
        lidars: Sequence[LidarSpec],
        camera_buffers: Dict[str, SensorRingBuffer],
        lidar_buffers: Dict[str, SensorRingBuffer],
        raw_can_collector: Optional[RawCanSidecarCollector] = None,
    ) -> None:
        self.chassis_collector = chassis_collector
        self.ins_collector = ins_collector
        self.cameras = [c for c in cameras if c.enabled]
        self.lidars = [l for l in lidars if l.enabled]
        self.camera_buffers = camera_buffers
        self.lidar_buffers = lidar_buffers
        self.raw_can_collector = raw_can_collector

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = time.time()
        self._force_takeover_until: float = 0.0

    def trigger_simulated_takeover(self, duration_s: float = 2.0) -> None:
        """Allow tests or demo operators to simulate an immediate auto->manual takeover."""
        self._force_takeover_until = time.time() + float(duration_s)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._sim_loop, name="agv-sim-gen", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None

    def _sim_loop(self) -> None:
        last_cam_t = 0.0
        last_lid_t = 0.0
        lat0, lon0 = 37.515200, 121.324800

        while not self._stop_evt.is_set():
            now = time.time()
            elapsed = now - self._t0

            # Periodic takeover simulation or explicit test trigger
            if now < self._force_takeover_until:
                drive_mode = 0
            else:
                # Every 24s, simulate 3s of manual takeover so demo shows real takeover detection
                phase = elapsed % 24.0
                drive_mode = 0 if (18.0 <= phase <= 21.0) else 1

            phase24 = elapsed % 24.0
            # Vehicle gear enum: 0=P, 1=R (Reverse), 2=N, 3=D (Forward)
            gear = 1 if (12.0 <= phase24 < 15.0) else 3
            speed_mag = 0.65 if gear == 1 else (1.25 + 0.35 * math.sin(elapsed * 0.6))
            signed_speed = -speed_mag if gear == 1 else speed_mag
            steer = 12.0 * math.sin(elapsed * 0.5)
            fork_h = 0.55 + 0.35 * (0.5 + 0.5 * math.sin(elapsed * 0.4))
            clamp_l = 0.16 + 0.04 * math.sin(elapsed * 0.8)
            clamp_r = clamp_l + 0.02 * math.sin(elapsed * 0.5)

            # 1. Inject real binary CAN frames at ~25Hz
            if self.chassis_collector is not None:
                c_frames = encode_jiabao_frames(
                    protocol=self.chassis_collector.cfg.protocol,
                    drive_mode=drive_mode,
                    gear=gear,
                    e_stop=0,
                    steering_deg=steer,
                    speed_mps=speed_mag,
                    brake_mpa=0.0 if drive_mode == 1 else 1.2,
                    soc_pct=86,
                    fork_height_m=fork_h,
                    pitch_deg=2,
                    left_travel_m=clamp_l,
                    right_travel_m=clamp_r,
                    fork_wheel_offset_mm=self.chassis_collector.cfg.fork_wheel_offset_mm,
                    clamp_base_mm=self.chassis_collector.cfg.clamp_base_mm,
                )
                for cid, payload in c_frames:
                    self.chassis_collector.process_can_frame(cid, payload, now)
                    if self.raw_can_collector is not None:
                        self.raw_can_collector.ingest_frame(
                            self.chassis_collector.cfg.channel, cid, payload, now
                        )

                # Upper-controller wire-control commands are only present on CAN when drive_mode == 1
                if drive_mode == 1:
                    cmd_frames = encode_jiabao_control_frames(
                        protocol=self.chassis_collector.cfg.protocol,
                        wire_enable=1,
                        target_gear=gear,
                        target_speed_mps=signed_speed,
                        target_steering_deg=steer + 1.5,
                        target_brake_mpa=0.0,
                        fork_mode=1,
                        target_fork_height_m=min(2.0, fork_h + 0.05),
                        tilt_mode=0,
                        target_tilt_raw=2,
                        clamp_mode=1,
                        target_clamp_width_m=(
                            clamp_l + clamp_r + self.chassis_collector.cfg.clamp_base_mm * 0.001
                        ),
                        lateral_mode=2,
                        target_lateral_m=clamp_r,
                        fork_wheel_offset_mm=self.chassis_collector.cfg.fork_wheel_offset_mm,
                        clamp_base_mm=self.chassis_collector.cfg.clamp_base_mm,
                    )
                    for cid, payload in cmd_frames:
                        self.chassis_collector.process_can_frame(cid, payload, now)
                        if self.raw_can_collector is not None:
                            self.raw_can_collector.ingest_frame(
                                self.chassis_collector.cfg.channel, cid, payload, now
                            )

            if self.ins_collector is not None:
                heading = (90.0 + 15.0 * math.sin(elapsed * 0.3)) % 360.0
                dlat = (elapsed * 0.5 * 1e-5) * math.cos(math.radians(heading))
                dlon = (elapsed * 0.5 * 1e-5) * math.sin(math.radians(heading))
                ins_le = str(self.ins_collector.cfg.protocol).strip().lower() == "huace_ins_le"
                ins_frames = encode_huace_frames(
                    lat_deg=lat0 + dlat,
                    lon_deg=lon0 + dlon,
                    alt_m=12.4,
                    heading_deg=heading,
                    pitch_deg=0.4,
                    roll_deg=-0.2,
                    vel_e=signed_speed * math.sin(math.radians(heading)),
                    vel_n=signed_speed * math.cos(math.radians(heading)),
                    vel_total=abs(signed_speed),
                    raw_gz_deg_s=steer * 0.3,
                    system_state=4,
                    sats_used=29,
                    unix_ts=now,
                    little_endian=ins_le,
                )
                for cid, payload in ins_frames:
                    self.ins_collector.process_can_frame(cid, payload, now)
                    if self.raw_can_collector is not None:
                        self.raw_can_collector.ingest_frame(
                            self.ins_collector.cfg.channel, cid, payload, now
                        )

            # 2. Push simulated camera frames at ~15Hz (using lazy renderer closure!)
            if now - last_cam_t >= (1.0 / 15.0):
                last_cam_t = now
                for idx, cam in enumerate(self.cameras):
                    buf = self.camera_buffers.get(cam.name)
                    if buf is not None:
                        params = (cam.width, cam.height, idx, elapsed, drive_mode, fork_h)
                        buf.push(
                            timestamp=now,
                            payload=params,
                            decoder=lambda p: render_synthetic_forklift_view(*p),
                            summary={"source": "sim", "res": f"{cam.width}x{cam.height}"},
                        )

            # 3. Push simulated LiDAR clouds at ~10Hz
            if now - last_lid_t >= 0.10:
                last_lid_t = now
                for lid in self.lidars:
                    buf = self.lidar_buffers.get(lid.name)
                    if buf is not None:
                        pts_count = min(512, lid.max_points) if lid.max_points > 0 else 512
                        buf.push(
                            timestamp=now,
                            payload=(pts_count, elapsed),
                            decoder=lambda p: generate_synthetic_pointcloud(p[0], p[1]),
                            summary={"source": "sim", "pts": pts_count},
                        )

            self._stop_evt.wait(0.04)

    def get_task_snapshot(self, since_ts: Optional[float] = None) -> Dict[str, Any]:
        _ = since_ts
        sim_task = {
            "timestamp": round(time.time(), 4),
            "task_id": "sim_cotton_001",
            "task_type": "SOURCE_GRASP",
            "task_orientation": "vertical",
            "task_count_mode": [3, 1],
            "bales_position": "near",
            "arm_tilt": False,
            "storage_id": 1,
            "y_code": 2,
            "col_range": [1, 1],
            "layer_range": [1, 3],
            "target_pose": [12.5, -3.2, 0.0, 90.0],
        }
        sim_task["language_instruction"] = format_decision_task_instruction(sim_task)
        return {
            "latest_task": sim_task,
            "episode_tasks": [sim_task],
            "active_perception_camera": "front",
            "language_instruction": sim_task["language_instruction"],
        }

    def status(self) -> Dict[str, Any]:
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "uptime_s": round(time.time() - self._t0, 1),
        }
