"""Standalone SocketCAN parser for Huace INS / IMU / RTK (0x320..0x32E) + WGS84-to-UTM localization.

Exact port of `can_parser_node.cpp` + `can_message_parser.cpp` + `rtk.cpp` with zero dependency
on `location_msgs` or any compiled C++ ROS2 packages.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import CanInsConfig, resolve_dbc_path
from ..core.ring_buffer import SensorRingBuffer
from .base import BaseCollector, RateMeter
from .can_utils import (
    DbcRuleSet,
    SocketCanReader,
    extract_bits_be_sint,
    extract_bits_be_uint,
    extract_bits_le_sint,
    extract_bits_le_uint,
    pack_bits_be,
    pack_bits_le,
)


GPS_EPOCH_UNIX = 315964800.0
SECONDS_PER_WEEK = 604800.0
DEG_TO_RAD = math.pi / 180.0
GRAVITY_MPS2 = 9.81


def wgs84_to_utm(lat_deg: float, lon_deg: float) -> Tuple[float, float, int]:
    """Pure-Python high-precision WGS84 (deg) -> UTM (easting_m, northing_m, zone_number)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    zone = int((lon_deg + 180.0) // 6.0) + 1
    lon0_rad = ((zone - 1) * 6 - 180 + 3) * DEG_TO_RAD
    lat_rad = lat_deg * DEG_TO_RAD
    lon_rad = lon_deg * DEG_TO_RAD

    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    tan_lat = math.tan(lat_rad)

    n = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    t = tan_lat * tan_lat
    c = ep2 * cos_lat * cos_lat
    aa = cos_lat * (lon_rad - lon0_rad)

    e4 = e2 * e2
    e6 = e4 * e2
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * lat_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * lat_rad)
        - (35.0 * e6 / 3072.0) * math.sin(6.0 * lat_rad)
    )

    aa2 = aa * aa
    aa3 = aa2 * aa
    aa4 = aa2 * aa2
    aa5 = aa4 * aa
    aa6 = aa4 * aa2

    easting = 500000.0 + k0 * n * (
        aa
        + (1.0 - t + c) * aa3 / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * ep2) * aa5 / 120.0
    )
    northing = k0 * (
        m
        + n
        * tan_lat
        * (
            aa2 / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * aa4 / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * ep2) * aa6 / 720.0
        )
    )
    if lat_deg < 0.0:
        northing += 10000000.0
    return easting, northing, zone


def normalize_angle_rad(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def encode_huace_frames(
    lat_deg: float = 37.51521234,
    lon_deg: float = 121.32481234,
    alt_m: float = 12.45,
    heading_deg: float = 90.0,
    pitch_deg: float = 0.5,
    roll_deg: float = -0.2,
    vel_e: float = 1.1,
    vel_n: float = 0.2,
    vel_u: float = 0.0,
    vel_total: float = 1.12,
    raw_gx_deg_s: float = 0.0,
    raw_gy_deg_s: float = 0.0,
    raw_gz_deg_s: float = 2.5,
    raw_ax_g: float = 0.0,
    raw_ay_g: float = 0.05,
    raw_az_g: float = -1.0,
    system_state: int = 4,
    sats_used: int = 28,
    pos_std_m: float = 0.015,
    unix_ts: Optional[float] = None,
    leap_seconds: float = 18.0,
    little_endian: bool = False,
) -> List[Tuple[int, bytes]]:
    """Synthesize genuine 8-byte Huace INS/RTK CAN frames (0x320..0x32E) for simulation and tests."""
    pack_fn = pack_bits_le if little_endian else pack_bits_be
    frames: List[Tuple[int, bytes]] = []

    if unix_ts is not None and unix_ts > GPS_EPOCH_UNIX:
        gps_sec = unix_ts - GPS_EPOCH_UNIX + leap_seconds
        week = int(gps_sec // SECONDS_PER_WEEK)
        sow_ms = int(round((gps_sec - week * SECONDS_PER_WEEK) * 1000.0))
        frames.append((800, pack_fn([(0, 16, week), (16, 32, sow_ms)])))

    frames.append(
        (
            801,
            pack_fn(
                [
                    (0, 20, int(round(raw_gx_deg_s / 0.01))),
                    (20, 20, int(round(raw_gy_deg_s / 0.01))),
                    (40, 20, int(round(raw_gz_deg_s / 0.01))),
                ]
            ),
        )
    )
    frames.append(
        (
            802,
            pack_fn(
                [
                    (0, 20, int(round(raw_ax_g / 0.0001))),
                    (20, 20, int(round(raw_ay_g / 0.0001))),
                    (40, 20, int(round(raw_az_g / 0.0001))),
                ]
            ),
        )
    )
    frames.append(
        (
            803,
            pack_fn(
                [
                    (0, 8, system_state),
                    (8, 8, sats_used),
                    (16, 8, 4),
                    (24, 8, sats_used),
                    (32, 16, 10),
                    (48, 8, sats_used),
                    (56, 8, sats_used - 2),
                ]
            ),
        )
    )
    frames.append((805, pack_fn([(0, 32, int(round(alt_m / 0.001)))])))
    std_raw = max(0, int(round(pos_std_m / 0.0001)))
    frames.append((806, pack_fn([(0, 20, std_raw), (20, 20, std_raw), (40, 20, std_raw * 2)])))
    frames.append(
        (
            807,
            pack_fn(
                [
                    (0, 16, int(round(vel_e / 0.01))),
                    (16, 16, int(round(vel_n / 0.01))),
                    (32, 16, int(round(vel_u / 0.01))),
                    (48, 16, int(round(vel_total / 0.01))),
                ]
            ),
        )
    )
    hdg_wrapped = heading_deg % 360.0
    frames.append(
        (
            810,
            pack_fn(
                [
                    (0, 16, int(round(hdg_wrapped / 0.01))),
                    (16, 16, int(round(pitch_deg / 0.01))),
                    (32, 16, int(round(roll_deg / 0.01))),
                ]
            ),
        )
    )
    frames.append((813, pack_fn([(0, 64, int(round(lon_deg / 1e-8)))])))
    frames.append((814, pack_fn([(0, 64, int(round(lat_deg / 1e-8)))])))
    return frames


class InsRtkCanCollector(BaseCollector):
    """Decodes Huace INS/IMU/RTK CAN frames and computes UTM map-frame localization."""

    def __init__(
        self,
        cfg: CanInsConfig,
        imu_buffer: SensorRingBuffer,
        rtk_buffer: SensorRingBuffer,
        localization_buffer: Optional[SensorRingBuffer] = None,
        enable_socket: bool = True,
    ) -> None:
        self.cfg = cfg
        self.imu_buffer = imu_buffer
        self.rtk_buffer = rtk_buffer
        self.localization_buffer = localization_buffer
        self.enable_socket = enable_socket

        self._lock = threading.Lock()
        self._dbc: Optional[DbcRuleSet] = (
            DbcRuleSet.from_file(resolve_dbc_path(cfg.dbc_path))
            if cfg.protocol == "dbc" and cfg.dbc_path
            else None
        )
        self._little_endian: bool = str(cfg.protocol).strip().lower() == "huace_ins_le"
        self._extract_uint = extract_bits_le_uint if self._little_endian else extract_bits_be_uint
        self._extract_sint = extract_bits_le_sint if self._little_endian else extract_bits_be_sint

        # Decoded state registers
        self._gnss_unix_ts: Optional[float] = None
        self._wx_rad_s: float = 0.0
        self._wy_rad_s: float = 0.0
        self._wz_rad_s: float = 0.0
        self._ax_mps2: float = 0.0
        self._ay_mps2: float = 0.0
        self._az_mps2: float = GRAVITY_MPS2
        self._has_raw_gyro: bool = False
        self._has_raw_accel: bool = False

        self._roll_deg: float = 0.0
        self._pitch_deg: float = 0.0
        self._heading_deg: float = 0.0

        self._system_state: int = 0
        self._sats_used: int = 0
        self._pos_lat: float = 0.0
        self._pos_lon: float = 0.0
        self._pos_alt: float = 0.0
        self._pos_e_sigma: float = 99.0
        self._pos_n_sigma: float = 99.0
        self._vel_e: float = 0.0
        self._vel_n: float = 0.0
        self._vel_u: float = 0.0
        self._vel_total: float = 0.0

        self._recording_active: bool = True
        self._idle_push_interval_s: float = 0.1
        self._last_imu_push_ts: float = 0.0
        self._last_rtk_push_ts: float = 0.0
        self._imu_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._rtk_rate = RateMeter(window_s=1.0, stale_after_s=2.0)
        self._loc_rate = RateMeter(window_s=1.0, stale_after_s=2.0)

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
        return [800, 801, 802, 803, 805, 806, 807, 809, 810, 812, 813, 814]

    def set_recording_active(self, active: bool) -> None:
        with self._lock:
            self._recording_active = bool(active)
            if self._recording_active:
                self._last_imu_push_ts = 0.0
                self._last_rtk_push_ts = 0.0

    def start(self) -> None:
        if self._reader is not None:
            self._reader.start()

    def stop(self) -> None:
        if self._reader is not None:
            self._reader.stop()

    def process_can_frame(self, can_id: int, data: bytes, recv_ts: float) -> None:
        payload = bytes(data[:8]).ljust(8, b"\x00")
        emit_imu = False
        emit_rtk = False

        with self._lock:
            if can_id == 800:  # 0x320 GPSTime
                week = self._extract_uint(payload, 0, 16)
                sow_s = self._extract_uint(payload, 16, 32) * 0.001
                if week > 1000:
                    self._gnss_unix_ts = (
                        GPS_EPOCH_UNIX + week * SECONDS_PER_WEEK + sow_s - self.cfg.leap_seconds
                    )

            elif can_id == 801:  # 0x321 Raw Gyro (deg/s) -> body frame rad/s
                gx = self._extract_sint(payload, 0, 20) * 0.01
                gy = self._extract_sint(payload, 20, 20) * 0.01
                gz = self._extract_sint(payload, 40, 20) * 0.01
                self._wx_rad_s = -gy * DEG_TO_RAD
                self._wy_rad_s = gx * DEG_TO_RAD
                self._wz_rad_s = gz * DEG_TO_RAD
                self._has_raw_gyro = True

            elif can_id == 802:  # 0x322 Raw Accel (g) -> body frame m/s^2
                ax_g = self._extract_sint(payload, 0, 20) * 0.0001
                ay_g = self._extract_sint(payload, 20, 20) * 0.0001
                az_g = self._extract_sint(payload, 40, 20) * 0.0001
                self._ax_mps2 = ay_g * GRAVITY_MPS2
                self._ay_mps2 = -ax_g * GRAVITY_MPS2
                self._az_mps2 = -az_g * GRAVITY_MPS2
                self._has_raw_accel = True

            elif can_id == 803:  # 0x323 INS/GNSS Status
                self._system_state = self._extract_uint(payload, 0, 8)
                self._sats_used = self._extract_uint(payload, 8, 8)

            elif can_id == 805:  # 0x325 Altitude
                self._pos_alt = self._extract_sint(payload, 0, 32) * 0.001

            elif can_id == 806:  # 0x326 Pos Sigma
                self._pos_e_sigma = self._extract_uint(payload, 0, 20) * 0.0001
                self._pos_n_sigma = self._extract_uint(payload, 20, 20) * 0.0001

            elif can_id == 807:  # 0x327 ENU Velocity
                self._vel_e = self._extract_sint(payload, 0, 16) * 0.01
                self._vel_n = self._extract_sint(payload, 16, 16) * 0.01
                self._vel_u = self._extract_sint(payload, 32, 16) * 0.01
                self._vel_total = self._extract_sint(payload, 48, 16) * 0.01

            elif can_id == 809 and not self._has_raw_accel:
                ax_g = self._extract_sint(payload, 0, 20) * 0.0001
                ay_g = self._extract_sint(payload, 20, 20) * 0.0001
                az_g = self._extract_sint(payload, 40, 20) * 0.0001
                self._ax_mps2 = ay_g * GRAVITY_MPS2
                self._ay_mps2 = -ax_g * GRAVITY_MPS2
                self._az_mps2 = -az_g * GRAVITY_MPS2

            elif can_id == 810:  # 0x32A Heading / Pitch / Roll -> vehicle body frame (can_parser_node.cpp)
                self._heading_deg = self._extract_uint(payload, 0, 16) * 0.01
                huace_pitch_deg = self._extract_sint(payload, 16, 16) * 0.01
                huace_roll_deg = self._extract_sint(payload, 32, 16) * 0.01
                self._roll_deg = -huace_pitch_deg
                self._pitch_deg = huace_roll_deg
                emit_imu = True

            elif can_id == 812 and not self._has_raw_gyro:
                gx = self._extract_sint(payload, 0, 20) * 0.01
                gy = self._extract_sint(payload, 20, 20) * 0.01
                gz = self._extract_sint(payload, 40, 20) * 0.01
                self._wx_rad_s = -gy * DEG_TO_RAD
                self._wy_rad_s = gx * DEG_TO_RAD
                self._wz_rad_s = gz * DEG_TO_RAD

            elif can_id == 813:  # 0x32D Longitude
                self._pos_lon = self._extract_sint(payload, 0, 64) * 1e-8

            elif can_id == 814:  # 0x32E Latitude (completes GNSS position cycle)
                self._pos_lat = self._extract_sint(payload, 0, 64) * 1e-8
                emit_rtk = True

            if emit_imu:
                self._imu_rate.tick()
            if emit_rtk:
                self._rtk_rate.tick()
                if (
                    self.cfg.compute_localization
                    and self.localization_buffer is not None
                    and abs(self._pos_lat) > 0.1
                    and abs(self._pos_lon) > 0.1
                ):
                    self._loc_rate.tick()

            if emit_imu and not self._recording_active:
                if (recv_ts - self._last_imu_push_ts) < self._idle_push_interval_s:
                    emit_imu = False
                else:
                    self._last_imu_push_ts = recv_ts

            if emit_rtk and not self._recording_active:
                if (recv_ts - self._last_rtk_push_ts) < self._idle_push_interval_s:
                    emit_rtk = False
                else:
                    self._last_rtk_push_ts = recv_ts

            if emit_imu:
                imu_vec = np.array(
                    [
                        self._wx_rad_s,
                        self._wy_rad_s,
                        self._wz_rad_s,
                        self._ax_mps2,
                        self._ay_mps2,
                        self._az_mps2,
                        self._roll_deg,
                        self._pitch_deg,
                        self._heading_deg,
                        float(self._system_state),
                    ],
                    dtype=np.float32,
                )
                imu_summary = {
                    "heading_deg": round(self._heading_deg, 2),
                    "pitch_deg": round(self._pitch_deg, 2),
                    "roll_deg": round(self._roll_deg, 2),
                    "wz_rad_s": round(self._wz_rad_s, 3),
                }

            loc_vec: Optional[np.ndarray] = None
            loc_summary: Optional[Dict[str, Any]] = None
            if emit_rtk:
                rtk_vec = np.array(
                    [
                        self._pos_lat,
                        self._pos_lon,
                        self._pos_alt,
                        self._vel_e,
                        self._vel_n,
                        self._vel_u,
                        self._pos_e_sigma,
                        self._pos_n_sigma,
                        float(self._sats_used),
                        float(self._system_state),
                    ],
                    dtype=np.float32,
                )
                rtk_summary = {
                    "lat": round(self._pos_lat, 7),
                    "lon": round(self._pos_lon, 7),
                    "sats": self._sats_used,
                    "rtk_state": self._system_state,
                    "std_m": round(max(self._pos_e_sigma, self._pos_n_sigma), 3),
                }

                if (
                    self.cfg.compute_localization
                    and self.localization_buffer is not None
                    and abs(self._pos_lat) > 0.1
                    and abs(self._pos_lon) > 0.1
                ):
                    easting, northing, _ = wgs84_to_utm(self._pos_lat, self._pos_lon)
                    heading_rad = self._heading_deg * DEG_TO_RAD
                    pose_yaw_rad = normalize_angle_rad(-heading_rad + math.pi / 2.0)
                    off_x, off_y = self.cfg.lever_arm_offset_m
                    wx0, wy0, wz0 = self.cfg.world_origin_utm

                    map_x = easting + off_x * math.cos(pose_yaw_rad) - off_y * math.sin(pose_yaw_rad) - wx0
                    map_y = northing + off_x * math.sin(pose_yaw_rad) + off_y * math.cos(pose_yaw_rad) - wy0
                    map_z = self._pos_alt - wz0
                    yaw_deg = pose_yaw_rad / DEG_TO_RAD

                    loc_vec = np.array(
                        [map_x, map_y, map_z, yaw_deg, self._vel_total], dtype=np.float32
                    )
                    loc_summary = {
                        "map_x": round(map_x, 3),
                        "map_y": round(map_y, 3),
                        "yaw_deg": round(yaw_deg, 2),
                        "speed_mps": round(self._vel_total, 3),
                    }

        if emit_imu:
            self.imu_buffer.push(timestamp=recv_ts, payload=imu_vec, summary=imu_summary)
        if emit_rtk:
            self.rtk_buffer.push(timestamp=recv_ts, payload=rtk_vec, summary=rtk_summary)
            if loc_vec is not None and self.localization_buffer is not None:
                self.localization_buffer.push(
                    timestamp=recv_ts, payload=loc_vec, summary=loc_summary
                )

    def raw_rates(self) -> Dict[str, float]:
        return {
            "imu": self._imu_rate.hz(),
            "rtk": self._rtk_rate.hz(),
            "localization": self._loc_rate.hz(),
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
            "gnss_unix_ts": self._gnss_unix_ts,
            "last_error": self._reader.last_error if self._reader else "",
        }
