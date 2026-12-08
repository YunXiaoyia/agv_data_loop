"""Standalone SocketCAN parser for forklift chassis & clamp/fork arm feedback + wire-control commands.

Zero dependency on `wirecontrol_msgs` or main ROS2 workspace compilation.
Supports both `jiabao_new` (feedback 0x201..0x204, 0x215; command 0x210, 0x220, 0x230, 0x240)
and `jiabao_old` (feedback 0x201..0x204, 0x206, 0x209; command 0x210, 0x220, 0x221),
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


# Standardized 13-D wire-control command vector (`action_cmd`):
# [0] target_steering_deg, [1] target_speed_mps (signed: R<0, D>=0), [2] target_brake_mpa,
# [3] target_gear (0=P,1=R,2=N,3=D), [4] fork_mode, [5] target_fork_height_m,
# [6] tilt_mode, [7] target_tilt_raw, [8] clamp_mode, [9] target_clamp_width_m,
# [10] lateral_mode, [11] target_lateral_m, [12] wire_enable (1=auto cmd active, 0=manual/idle)
ACTION_CMD_DIM = 13


def encode_jiabao_frames(
    protocol: str = "jiabao_new",
    drive_mode: int = 1,
    gear: int = 3,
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
    """Synthesize binary 8-byte Jiabao chassis/arm feedback CAN frames (`0=P, 1=R, 2=N, 3=D`)."""
    b0 = (drive_mode & 0x03) | ((gear & 0x03) << 2) | ((e_stop & 0x03) << 4)
    steer_raw = int(round(steering_deg / 0.01))
    # Physical 0x201 speed_raw on wire is unsigned magnitude (mm/s); reverse sign is carried by gear==1.
    speed_raw = max(0, int(round(abs(speed_mps) / 0.001)))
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


def encode_jiabao_control_frames(
    protocol: str = "jiabao_new",
    wire_enable: int = 1,
    target_gear: int = 3,
    target_speed_mps: float = 1.2,
    target_steering_deg: float = 0.0,
    target_brake_mpa: float = 0.0,
    fork_mode: int = 0,
    target_fork_height_m: float = 0.0,
    tilt_mode: int = 0,
    target_tilt_raw: int = 0,
    clamp_mode: int = 0,
    target_clamp_width_m: float = 1.05,
    lateral_mode: int = 0,
    target_lateral_m: float = 0.0,
    fork_wheel_offset_mm: float = 330.0,
    clamp_base_mm: float = 670.0,
) -> List[Tuple[int, bytes]]:
    """Synthesize binary 8-byte upper-controller CAN command frames matching `wirecontrol_pub`."""
    b0 = ((1 if wire_enable else 0) << 5) | ((target_gear & 0x03) << 6)
    vel_raw = max(0, min(65535, int(round(abs(target_speed_mps) * 1000.0))))
    steer_raw = max(-32768, min(32767, int(round(target_steering_deg * 100.0))))
    b6 = 0
    if protocol == "jiabao_old" and target_brake_mpa > 0.0:
        vel_raw = 0
        stroke = max(0, min(60, int(round(target_brake_mpa * 10.0))))
        b6 = ((stroke & 0x7F) << 1) | 0x01
    f210 = struct.pack("<BHBhBB", b0, vel_raw, 0, steer_raw, b6, 0)

    height_mm = max(-32768, min(32767, int(round(target_fork_height_m * 1000.0 + fork_wheel_offset_mm))))
    tilt_u16 = max(0, min(65535, int(round(target_tilt_raw))))
    f220 = struct.pack("<BhBHH", fork_mode & 0xFF, height_mm, tilt_mode & 0xFF, tilt_u16, 0)

    clamp_delta = max(0, min(32767, int(round(target_clamp_width_m * 1000.0 - clamp_base_mm))))
    lat_mm = max(-32768, min(32767, int(round(target_lateral_m * 1000.0))))

    if protocol == "jiabao_old":
        f221 = struct.pack("<BhhBH", clamp_mode & 0xFF, clamp_delta, lat_mm, 0, 0)
        return [(0x210, f210), (0x220, f220), (0x221, f221)]

    f230 = struct.pack("<BhBHH", lateral_mode & 0xFF, lat_mm, 0, 0, 0)
    f240 = struct.pack("<BBBBhH", 0, 0, 0, clamp_mode & 0xFF, clamp_delta, 0)
    return [(0x210, f210), (0x220, f220), (0x230, f230), (0x240, f240)]


class ChassisCanCollector(BaseCollector):
    """Decodes chassis kinematics, fork/clamp arm state, wire-control commands, and safety flags from CAN."""

    def __init__(
        self,
        cfg: CanChassisConfig,
        chassis_buffer: SensorRingBuffer,
        arm_buffer: SensorRingBuffer,
        enable_socket: bool = True,
        action_cmd_buffer: Optional[SensorRingBuffer] = None,
    ) -> None:
        self.cfg = cfg
        self.chassis_buffer = chassis_buffer
        self.arm_buffer = arm_buffer
        self.action_cmd_buffer = action_cmd_buffer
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

        # Upper-controller wire-control command registers (0x210..0x240 / 0x221)
        self._cmd_wire_enable: int = 0
        self._cmd_gear: int = 0
        self._cmd_speed_mps: float = 0.0
        self._cmd_steering_deg: float = 0.0
        self._cmd_brake_mpa: float = 0.0
        self._cmd_fork_mode: int = 0
        self._cmd_fork_height_m: float = 0.0
        self._cmd_tilt_mode: int = 0
        self._cmd_tilt_raw: float = 0.0
        self._cmd_clamp_mode: int = 0
        self._cmd_clamp_width_m: float = 0.0
        self._cmd_lateral_mode: int = 0
        self._cmd_lateral_m: float = 0.0
        self._last_cmd_tail_ts: float = 0.0

        self._recording_active: bool = True
        self._idle_push_interval_s: float = 0.1
        self._last_chassis_push_ts: float = 0.0
        self._last_arm_push_ts: float = 0.0
        self._last_cmd_push_ts: float = 0.0
        self._chassis_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._arm_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._cmd_rate = RateMeter(window_s=1.0, stale_after_s=2.0)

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
            return [0x201, 0x202, 0x203, 0x204, 0x206, 0x209, 0x210, 0x220, 0x221]
        return [0x201, 0x202, 0x203, 0x204, 0x215, 0x210, 0x220, 0x230, 0x240]

    def set_recording_active(self, active: bool) -> None:
        with self._lock:
            self._recording_active = bool(active)
            if self._recording_active:
                self._last_chassis_push_ts = 0.0
                self._last_arm_push_ts = 0.0
                self._last_cmd_push_ts = 0.0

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
        push_cmd = False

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
                    raw_speed_mps = struct.unpack_from("<H", payload, 4)[0] * 0.001
                    # Gear enum on vehicle: 0=P, 1=R (Reverse), 2=N, 3=D (Forward)
                    self._speed_mps = -raw_speed_mps if self._gear == 1 else raw_speed_mps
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
                    # Physical VCU emits signed int16 height in bytes 1..2 with bytes 3..4 zero-padded
                    # (e.g. -6 mm arrives as `FA FF 00 00`, which `<i` would misread as +65530 mm).
                    # Fall back to int32 only when the high word carries a genuine non-0x0000/0xFFFF value.
                    raw_hi = struct.unpack_from("<H", payload, 3)[0]
                    if raw_hi in (0x0000, 0xFFFF):
                        height_raw_mm = struct.unpack_from("<h", payload, 1)[0]
                    else:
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
                    # Geometric clamp centerline offset (matching planning_manager center=(L+R)/2)
                    self._lateral_shift_m = 0.5 * (self._right_travel_m - self._left_travel_m)
                    push_arm = True

                elif can_id == 0x210:
                    b0 = payload[0]
                    self._cmd_wire_enable = 1 if ((b0 >> 5) & 0x01) != 0 else 0
                    self._cmd_gear = int((b0 >> 6) & 0x03)
                    vel_mag = struct.unpack_from("<H", payload, 1)[0] * 0.001
                    self._cmd_speed_mps = -vel_mag if self._cmd_gear == 1 else vel_mag
                    self._cmd_steering_deg = struct.unpack_from("<h", payload, 4)[0] * 0.01
                    b6 = payload[6]
                    if self.cfg.protocol == "jiabao_old" and (b6 & 0x01) != 0:
                        self._cmd_brake_mpa = ((b6 >> 1) & 0x7F) * 0.1
                    else:
                        self._cmd_brake_mpa = 0.0
                    # If chassis-only controller is running without 0x240/0x221 tail frames, still push
                    if (recv_ts - self._last_cmd_tail_ts) > 0.10:
                        push_cmd = True

                elif can_id == 0x220:
                    f_mode = int(payload[0])
                    raw_h = struct.unpack_from("<h", payload, 1)[0]
                    self._cmd_fork_mode = f_mode
                    self._cmd_fork_height_m = (
                        0.0
                        if (f_mode == 0 and raw_h == 0)
                        else (raw_h - self.cfg.fork_wheel_offset_mm) * 0.001
                    )
                    self._cmd_tilt_mode = int(payload[3])
                    self._cmd_tilt_raw = float(struct.unpack_from("<H", payload, 4)[0])

                elif can_id == 0x221 and self.cfg.protocol == "jiabao_old":
                    c_mode = int(payload[0])
                    raw_clamp = struct.unpack_from("<h", payload, 1)[0]
                    raw_lat = struct.unpack_from("<h", payload, 3)[0]
                    self._cmd_clamp_mode = c_mode
                    self._cmd_clamp_width_m = (
                        0.0
                        if (c_mode == 0 and raw_clamp == 0)
                        else (raw_clamp + self.cfg.clamp_base_mm) * 0.001
                    )
                    self._cmd_lateral_mode = 2 if c_mode == 2 else 0
                    self._cmd_lateral_m = raw_lat * 0.001
                    self._last_cmd_tail_ts = recv_ts
                    push_cmd = True

                elif can_id == 0x230 and self.cfg.protocol != "jiabao_old":
                    self._cmd_lateral_mode = int(payload[0])
                    self._cmd_lateral_m = struct.unpack_from("<h", payload, 1)[0] * 0.001

                elif can_id == 0x240 and self.cfg.protocol != "jiabao_old":
                    c_mode = int(payload[3])
                    raw_clamp = struct.unpack_from("<h", payload, 4)[0]
                    self._cmd_clamp_mode = c_mode
                    self._cmd_clamp_width_m = (
                        0.0
                        if (c_mode == 0 and raw_clamp == 0)
                        else (raw_clamp + self.cfg.clamp_base_mm) * 0.001
                    )
                    self._last_cmd_tail_ts = recv_ts
                    push_cmd = True

            if push_chassis:
                self._chassis_rate.tick()
            if push_arm:
                self._arm_rate.tick()
            if push_cmd:
                self._cmd_rate.tick()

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

            if push_cmd and not self._recording_active:
                if (recv_ts - self._last_cmd_push_ts) < self._idle_push_interval_s:
                    push_cmd = False
                else:
                    self._last_cmd_push_ts = recv_ts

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
                    "lateral_shift_m": round(self._lateral_shift_m, 3),
                }

            if push_cmd and self.action_cmd_buffer is not None:
                cmd_vec = np.array(
                    [
                        self._cmd_steering_deg,
                        self._cmd_speed_mps,
                        self._cmd_brake_mpa,
                        float(self._cmd_gear),
                        float(self._cmd_fork_mode),
                        self._cmd_fork_height_m,
                        float(self._cmd_tilt_mode),
                        self._cmd_tilt_raw,
                        float(self._cmd_clamp_mode),
                        self._cmd_clamp_width_m,
                        float(self._cmd_lateral_mode),
                        self._cmd_lateral_m,
                        float(self._cmd_wire_enable),
                    ],
                    dtype=np.float32,
                )
                cmd_summary = {
                    "target_speed_mps": round(self._cmd_speed_mps, 3),
                    "target_steering_deg": round(self._cmd_steering_deg, 2),
                    "target_gear": self._cmd_gear,
                    "wire_enable": self._cmd_wire_enable,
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
        if push_cmd and self.action_cmd_buffer is not None:
            self.action_cmd_buffer.push(
                timestamp=recv_ts,
                payload=cmd_vec,
                summary=cmd_summary,
            )

    def raw_rates(self) -> Dict[str, float]:
        return {
            "chassis": self._chassis_rate.hz(),
            "arm": self._arm_rate.hz(),
            "action_cmd": self._cmd_rate.hz(),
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
