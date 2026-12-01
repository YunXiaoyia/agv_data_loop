"""Standalone SocketCAN parser for forklift chassis & clamp/fork arm feedback.

Zero dependency on `wirecontrol_msgs` or main ROS2 workspace compilation.
Supports both `jiabao_new` (0x201..0x204, 0x215) and `jiabao_old` (0x201..0x204, 0x206, 0x209),
plus optional generic `.dbc` signal mapping.
"""

from __future__ import annotations

import struct
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import CanChassisConfig, resolve_dbc_path
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector, RateMeter
from .can_utils import DbcRuleSet, SocketCanReader


def encode_jiabao_frames(
    protocol: str = "jiabao_new",
    drive_mode: int = 1,
    gear: int = 1,
    e_stop: int = 0,
    steering_deg: float = 0.0,
    speed_mps: float = 1.2,
    brake_mpa: float = 0.0,
    soc_pct: int = 88,
    fork_height_m: float = 0.45,
    pitch_deg: int = 2,
    left_travel_m: float = 0.18,
    right_travel_m: float = 0.18,
    lateral_shift_m: float = 0.0,
    fault_code: int = 0,
    mileage_km: float = 128.5,
    fork_wheel_offset_mm: float = 330.0,
    clamp_base_mm: float = 670.0,
) -> List[Tuple[int, bytes]]:
    """Synthesize binary 8-byte Jiabao chassis/arm CAN frames for simulation and unit tests."""
    b0 = (drive_mode & 0x03) | ((gear & 0x03) << 2) | ((e_stop & 0x03) << 4)
    steer_raw = int(round(steering_deg / 0.01))
    speed_raw = max(0, int(round(speed_mps / 0.001)))
    f201 = struct.pack("<BhBHH", b0, steer_raw, 0, speed_raw, 0)

    mileage_raw = int(round(mileage_km / 0.1))
    f202 = struct.pack("<bbbbi", fault_code, 0, 0, 0, mileage_raw)

    brake_raw = max(0, int(round(brake_mpa / 0.05)))
    f203 = struct.pack("<HBBBBBB", brake_raw, 0, 0, 0, 0, max(0, min(100, int(soc_pct))), 0)

    height_raw_mm = int(round(fork_height_m * 1000.0 + fork_wheel_offset_mm))
    f204 = struct.pack("<BihB", 0, height_raw_mm, int(round(pitch_deg)), 0)

    frames: List[Tuple[int, bytes]] = [
        (0x201, f201),
        (0x202, f202),
        (0x203, f203),
        (0x204, f204),
    ]

    left_mm = max(0, int(round(left_travel_m * 1000.0)))
    right_mm = max(0, int(round(right_travel_m * 1000.0)))
    if protocol == "jiabao_old":
        clamp_delta_mm = int(round((left_mm + right_mm)))
        lat_mm = int(round(lateral_shift_m * 1000.0))
        f206 = struct.pack("<hhhh", clamp_delta_mm, lat_mm, lat_mm // 2, lat_mm // 2)
        f209 = struct.pack("<HHHH", left_mm, right_mm, 0, 0)
        frames.extend([(0x206, f206), (0x209, f209)])
    else:
        f215 = struct.pack("<HHHH", left_mm, right_mm, 0, 0)
        frames.append((0x215, f215))

    return frames


class ChassisCanCollector(BaseCollector):
    """Decodes chassis kinematics, fork/clamp arm state, and takeover/safety flags from CAN."""

    def __init__(
        self,
        cfg: CanChassisConfig,
        chassis_buffer: SensorRingBuffer,
        arm_buffer: SensorRingBuffer,
        enable_socket: bool = True,
    ) -> None:
        self.cfg = cfg
        self.chassis_buffer = chassis_buffer
        self.arm_buffer = arm_buffer
        self.enable_socket = enable_socket

        self._lock = threading.Lock()
        self._dbc: Optional[DbcRuleSet] = (
            DbcRuleSet.from_file(resolve_dbc_path(cfg.dbc_path))
            if cfg.protocol == "dbc" and cfg.dbc_path
            else None
        )

        # Stateful decoded telemetry registers
        self._steering_deg: float = 0.0
        self._speed_mps: float = 0.0
        self._throttle_pct: float = 0.0
        self._brake_mpa: float = 0.0
        self._gear: int = 0
        self._drive_mode: int = -1
        self._e_stop: int = 0
        self._fault: int = 0
        self._soc_pct: float = 0.0
        self._mileage_km: float = 0.0

        self._fork_height_m: float = 0.0
        self._pitch_deg: float = 0.0
        self._clamp_width_m: float = cfg.clamp_base_mm * 0.001
        self._lateral_shift_m: float = 0.0
        self._left_travel_m: float = 0.0
        self._right_travel_m: float = 0.0

        self._recording_active: bool = True
        self._idle_push_interval_s: float = 0.1
        self._last_chassis_push_ts: float = 0.0
        self._last_arm_push_ts: float = 0.0
        self._chassis_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._arm_rate = RateMeter(window_s=1.0, stale_after_s=2.0)

        self._reader: Optional[SocketCanReader] = None
        if self.cfg.enabled and self.enable_socket:
            self._reader = SocketCanReader(
                self.cfg.channel,
                self.process_can_frame,
                can_ids=self.expected_can_ids(),
            )

    def expected_can_ids(self) -> List[int]:
        if self._dbc is not None:
            return sorted(self._dbc.messages.keys())
        if self.cfg.protocol == "jiabao_old":
            return [0x201, 0x202, 0x203, 0x204, 0x206, 0x209]
        return [0x201, 0x202, 0x203, 0x204, 0x215]

    def set_recording_active(self, active: bool) -> None:
        with self._lock:
            self._recording_active = bool(active)
            if self._recording_active:
                self._last_chassis_push_ts = 0.0
                self._last_arm_push_ts = 0.0

    def start(self) -> None:
        if self._reader is not None:
            self._reader.start()

    def stop(self) -> None:
        if self._reader is not None:
            self._reader.stop()

    def process_can_frame(self, can_id: int, data: bytes, recv_ts: float) -> None:
        """Decode a single raw CAN frame and push standardized vectors to ring buffers."""
        payload = bytes(data[:8]).ljust(8, b"\x00")
        push_chassis = False
        push_arm = False

        with self._lock:
            if self._dbc is not None:
                vals = self._dbc.decode_frame(can_id, payload)
                if vals:
                    if "steering_deg" in vals:
                        self._steering_deg = float(vals["steering_deg"])
                        push_chassis = True
                    if "speed_mps" in vals:
                        self._speed_mps = float(vals["speed_mps"])
                        push_chassis = True
                    if "fork_height_m" in vals:
                        self._fork_height_m = float(vals["fork_height_m"])
                        push_arm = True
            else:
                if can_id == 0x201:
                    b0 = payload[0]
                    self._drive_mode = int(b0 & 0x03)
                    self._gear = int((b0 >> 2) & 0x03)
                    self._e_stop = 1 if ((b0 >> 4) & 0x03) != 0 else 0
                    self._steering_deg = struct.unpack_from("<h", payload, 1)[0] * 0.01
                    self._speed_mps = struct.unpack_from("<H", payload, 4)[0] * 0.001
                    push_chassis = True

                elif can_id == 0x202:
                    f0, f1, f2, f3 = struct.unpack_from("<bbbb", payload, 0)
                    self._fault = 1 if (f0 or f1 or f2 or f3) else 0
                    self._mileage_km = struct.unpack_from("<i", payload, 4)[0] * 0.1
                    push_chassis = True

                elif can_id == 0x203:
                    self._brake_mpa = struct.unpack_from("<H", payload, 0)[0] * 0.05
                    self._soc_pct = float(payload[6])
                    push_chassis = True

                elif can_id == 0x204:
                    height_raw_mm = struct.unpack_from("<i", payload, 1)[0]
                    self._fork_height_m = (height_raw_mm - self.cfg.fork_wheel_offset_mm) * 0.001
                    self._pitch_deg = float(struct.unpack_from("<h", payload, 5)[0])
                    push_arm = True

                elif can_id == 0x206 and self.cfg.protocol == "jiabao_old":
                    clamp_raw_mm = struct.unpack_from("<h", payload, 0)[0]
                    lat_raw_mm = struct.unpack_from("<h", payload, 2)[0]
                    self._clamp_width_m = (clamp_raw_mm + self.cfg.clamp_base_mm) * 0.001
                    self._lateral_shift_m = lat_raw_mm * 0.001
                    push_arm = True

                elif can_id == 0x209 and self.cfg.protocol == "jiabao_old":
                    l_mm, r_mm = struct.unpack_from("<HH", payload, 0)
                    self._left_travel_m = l_mm * 0.001
                    self._right_travel_m = r_mm * 0.001
                    push_arm = True

                elif can_id == 0x215:
                    l_mm, r_mm = struct.unpack_from("<HH", payload, 0)
                    self._left_travel_m = l_mm * 0.001
                    self._right_travel_m = r_mm * 0.001
                    self._clamp_width_m = (l_mm + r_mm + self.cfg.clamp_base_mm) * 0.001
                    push_arm = True

            if push_chassis:
                self._chassis_rate.tick()
            if push_arm:
                self._arm_rate.tick()

            if push_chassis and not self._recording_active:
                if (recv_ts - self._last_chassis_push_ts) < self._idle_push_interval_s:
                    push_chassis = False
                else:
                    self._last_chassis_push_ts = recv_ts

            if push_arm and not self._recording_active:
                if (recv_ts - self._last_arm_push_ts) < self._idle_push_interval_s:
                    push_arm = False
                else:
                    self._last_arm_push_ts = recv_ts

            if push_chassis:
                c_vec = np.array(
                    [
                        self._steering_deg,
                        self._speed_mps,
                        self._throttle_pct,
                        self._brake_mpa,
                        float(self._gear),
                    ],
                    dtype=np.float32,
                )
                ctx = {
                    "drive_mode": self._drive_mode,
                    "e_stop": self._e_stop,
                    "fault": self._fault,
                    "soc_pct": round(self._soc_pct, 1),
                    "mileage_km": round(self._mileage_km, 2),
                }
                c_summary = {
                    "speed_mps": round(self._speed_mps, 3),
                    "steering_deg": round(self._steering_deg, 2),
                    "gear": self._gear,
                    "drive_mode": self._drive_mode,
                    "e_stop": self._e_stop,
                    "soc_pct": round(self._soc_pct, 1),
                }

            if push_arm:
                a_vec = np.array(
                    [
                        self._fork_height_m,
                        self._pitch_deg,
                        self._clamp_width_m,
                        self._lateral_shift_m,
                        self._left_travel_m,
                        self._right_travel_m,
                    ],
                    dtype=np.float32,
                )
                a_summary = {
                    "fork_height_m": round(self._fork_height_m, 3),
                    "pitch_deg": round(self._pitch_deg, 1),
                    "clamp_width_m": round(self._clamp_width_m, 3),
                }

        if push_chassis:
            self.chassis_buffer.push(
                timestamp=recv_ts,
                payload={"vector": c_vec, "context": ctx},
                summary=c_summary,
            )
        if push_arm:
            self.arm_buffer.push(
                timestamp=recv_ts,
                payload=a_vec,
                summary=a_summary,
            )

    def raw_rates(self) -> Dict[str, float]:
        return {
            "chassis": self._chassis_rate.hz(),
            "arm": self._arm_rate.hz(),
        }

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.cfg.enabled,
            "channel": self.cfg.channel,
            "protocol": self.cfg.protocol,
            "bound": self._reader.bound if self._reader else False,
            "frames_read": self._reader.frames_read if self._reader else 0,
            "kernel_filter_active": self._reader.kernel_filter_active if self._reader else False,
            "recording_active": self._recording_active,
            "last_error": self._reader.last_error if self._reader else "",
        }
