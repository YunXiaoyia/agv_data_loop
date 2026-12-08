from __future__ import annotations

import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.collectors.can_chassis import (
    ACTION_CMD_DIM,
    ChassisCanCollector,
    encode_jiabao_control_frames,
    encode_jiabao_frames,
)
from agv_data_loop.collectors.can_ins_rtk import InsRtkCanCollector, encode_huace_frames, wgs84_to_utm
from agv_data_loop.collectors.can_utils import (
    DbcRuleSet,
    extract_bits_be_sint,
    extract_bits_be_uint,
    pack_bits_be,
)
from agv_data_loop.config import CanChassisConfig, CanInsConfig
from agv_data_loop.core.ring_buffer import SensorRingBuffer


class TestCanParsers(unittest.TestCase):
    def test_be_bit_packing_and_unpacking_signed(self) -> None:
        raw = pack_bits_be([(0, 16, 40500), (16, 20, -12345), (36, 20, 54321)])
        self.assertEqual(extract_bits_be_uint(raw, 0, 16), 40500)
        self.assertEqual(extract_bits_be_sint(raw, 16, 20), -12345)
        self.assertEqual(extract_bits_be_sint(raw, 36, 20), 54321)

    def test_jiabao_new_chassis_and_arm(self) -> None:
        c_buf = SensorRingBuffer("chassis", "can_chassis")
        a_buf = SensorRingBuffer("arm", "can_arm")
        cfg = CanChassisConfig(protocol="jiabao_new", fork_wheel_offset_mm=330.0, clamp_base_mm=670.0)
        col = ChassisCanCollector(cfg, c_buf, a_buf, enable_socket=False)

        frames = encode_jiabao_frames(
            protocol="jiabao_new",
            drive_mode=1,
            gear=2,
            e_stop=1,
            steering_deg=-15.25,
            speed_mps=1.45,
            brake_mpa=2.5,
            soc_pct=77,
            fork_height_m=0.85,
            pitch_deg=3,
            left_travel_m=0.20,
            right_travel_m=0.25,
            fault_code=2,
            mileage_km=256.4,
        )
        t0 = time.time()
        for cid, payload in frames:
            col.process_can_frame(cid, payload, t0)

        c_latest = c_buf.latest_decoded()
        a_latest = a_buf.latest_decoded()
        self.assertIsNotNone(c_latest)
        self.assertIsNotNone(a_latest)

        vec = c_latest[1]["vector"]
        ctx = c_latest[1]["context"]
        self.assertAlmostEqual(float(vec[0]), -15.25, places=2)
        self.assertAlmostEqual(float(vec[1]), 1.45, places=3)
        self.assertAlmostEqual(float(vec[3]), 2.5, places=2)
        self.assertEqual(int(vec[4]), 2)
        self.assertEqual(ctx["drive_mode"], 1)
        self.assertEqual(ctx["e_stop"], 1)
        self.assertEqual(ctx["fault"], 1)
        self.assertEqual(ctx["soc_pct"], 77.0)

        arm = a_latest[1]
        self.assertAlmostEqual(float(arm[0]), 0.85, places=3)
        self.assertAlmostEqual(float(arm[1]), 3.0, places=1)
        # clamp_width = 0.20 + 0.25 + 0.67 = 1.12m; lateral_shift = 0.5 * (0.25 - 0.20) = 0.025m
        self.assertAlmostEqual(float(arm[2]), 1.12, places=3)
        self.assertAlmostEqual(float(arm[3]), 0.025, places=4)
        self.assertAlmostEqual(float(arm[4]), 0.20, places=3)
        self.assertAlmostEqual(float(arm[5]), 0.25, places=3)

    def test_reverse_signed_speed_and_new_old_control_frames(self) -> None:
        c_buf = SensorRingBuffer("chassis", "can_chassis")
        a_buf = SensorRingBuffer("arm", "can_arm")
        cmd_buf = SensorRingBuffer("action_cmd", "can_action_cmd")
        cfg_new = CanChassisConfig(protocol="jiabao_new", fork_wheel_offset_mm=330.0, clamp_base_mm=670.0)
        col_new = ChassisCanCollector(cfg_new, c_buf, a_buf, enable_socket=False, action_cmd_buffer=cmd_buf)

        t0 = time.time()
        # Reverse gear == 1 must decode to negative speed_mps on both feedback (0x201) and command (0x210)
        for cid, payload in encode_jiabao_frames(protocol="jiabao_new", gear=1, speed_mps=0.65):
            col_new.process_can_frame(cid, payload, t0)
        self.assertAlmostEqual(float(c_buf.latest_decoded()[1]["vector"][1]), -0.65, places=3)
        self.assertEqual(int(c_buf.latest_decoded()[1]["vector"][4]), 1)

        # Forward gear == 3 must decode to positive speed_mps
        for cid, payload in encode_jiabao_frames(protocol="jiabao_new", gear=3, speed_mps=0.80):
            col_new.process_can_frame(cid, payload, t0 + 0.02)
        self.assertAlmostEqual(float(c_buf.latest_decoded()[1]["vector"][1]), 0.80, places=3)

        # Newcar control frames (0x210, 0x220, 0x230, 0x240)
        cmd_frames_new = encode_jiabao_control_frames(
            protocol="jiabao_new",
            wire_enable=1,
            target_gear=1,
            target_speed_mps=0.55,
            target_steering_deg=-18.5,
            fork_mode=2,
            target_fork_height_m=1.15,
            tilt_mode=1,
            target_tilt_raw=88,
            clamp_mode=1,
            target_clamp_width_m=1.07,
            lateral_mode=2,
            target_lateral_m=0.24,
            fork_wheel_offset_mm=330.0,
            clamp_base_mm=670.0,
        )
        for cid, payload in cmd_frames_new:
            col_new.process_can_frame(cid, payload, t0 + 0.04)

        cmd_vec = cmd_buf.latest_decoded()[1]
        self.assertEqual(cmd_vec.shape, (ACTION_CMD_DIM,))
        self.assertAlmostEqual(float(cmd_vec[0]), -18.5, places=2)
        self.assertAlmostEqual(float(cmd_vec[1]), -0.55, places=3)
        self.assertEqual(int(cmd_vec[3]), 1)
        self.assertEqual(int(cmd_vec[4]), 2)
        self.assertAlmostEqual(float(cmd_vec[5]), 1.15, places=3)
        self.assertEqual(int(cmd_vec[6]), 1)
        self.assertAlmostEqual(float(cmd_vec[7]), 88.0, places=1)
        self.assertEqual(int(cmd_vec[8]), 1)
        self.assertAlmostEqual(float(cmd_vec[9]), 1.07, places=3)
        self.assertEqual(int(cmd_vec[10]), 2)
        self.assertAlmostEqual(float(cmd_vec[11]), 0.24, places=3)
        self.assertEqual(int(cmd_vec[12]), 1)

        # Oldcar control frames (0x210 with active brake in byte6, 0x220, 0x221)
        cmd_buf_old = SensorRingBuffer("action_cmd", "can_action_cmd")
        cfg_old = CanChassisConfig(protocol="jiabao_old", fork_wheel_offset_mm=330.0, clamp_base_mm=610.0)
        col_old = ChassisCanCollector(cfg_old, c_buf, a_buf, enable_socket=False, action_cmd_buffer=cmd_buf_old)
        cmd_frames_old = encode_jiabao_control_frames(
            protocol="jiabao_old",
            wire_enable=1,
            target_gear=3,
            target_speed_mps=0.9,
            target_steering_deg=12.0,
            target_brake_mpa=2.4,
            fork_mode=1,
            target_fork_height_m=0.60,
            clamp_mode=2,
            target_clamp_width_m=0.95,
            target_lateral_m=-0.04,
            fork_wheel_offset_mm=330.0,
            clamp_base_mm=610.0,
        )
        for cid, payload in cmd_frames_old:
            col_old.process_can_frame(cid, payload, t0 + 0.06)

        cmd_old = cmd_buf_old.latest_decoded()[1]
        self.assertAlmostEqual(float(cmd_old[1]), 0.0, places=3)  # Braking zeroes target velocity
        self.assertAlmostEqual(float(cmd_old[2]), 2.4, places=2)
        self.assertAlmostEqual(float(cmd_old[9]), 0.95, places=3)
        self.assertAlmostEqual(float(cmd_old[11]), -0.04, places=3)
        self.assertEqual(int(cmd_old[12]), 1)

    def test_jiabao_old_chassis_and_clamp(self) -> None:
        c_buf = SensorRingBuffer("chassis", "can_chassis")
        a_buf = SensorRingBuffer("arm", "can_arm")
        cfg = CanChassisConfig(protocol="jiabao_old", fork_wheel_offset_mm=330.0, clamp_base_mm=610.0)
        col = ChassisCanCollector(cfg, c_buf, a_buf, enable_socket=False)

        frames = encode_jiabao_frames(
            protocol="jiabao_old",
            fork_height_m=1.20,
            left_travel_m=0.15,
            right_travel_m=0.18,
            lateral_shift_m=-0.05,
            clamp_base_mm=610.0,
        )
        t0 = time.time()
        for cid, payload in frames:
            col.process_can_frame(cid, payload, t0)

        arm = a_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(arm[0]), 1.20, places=3)
        # 0.15 + 0.18 + 0.61 = 0.94m
        self.assertAlmostEqual(float(arm[2]), 0.94, places=3)
        self.assertAlmostEqual(float(arm[3]), -0.05, places=3)

    def test_0x204_zero_padded_negative_int16_height(self) -> None:
        c_buf = SensorRingBuffer("chassis", "can_chassis")
        a_buf = SensorRingBuffer("arm", "can_arm")
        cfg = CanChassisConfig(protocol="jiabao_new", fork_wheel_offset_mm=330.0, clamp_base_mm=670.0)
        col = ChassisCanCollector(cfg, c_buf, a_buf, enable_socket=False)

        t0 = time.time()
        # Live vehicle frame at ground rest: bytes 1..4 = FA FF 00 00 (-6 mm int16, zero-padded high word)
        col.process_can_frame(0x204, bytes.fromhex("80 FA FF 00 00 50 04 00"), t0)
        arm = a_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(arm[0]), (-6.0 - 330.0) * 0.001, places=4)
        self.assertAlmostEqual(float(arm[1]), 1104.0, places=1)

        # Live vehicle frame slightly lifted: bytes 1..4 = 26 00 00 00 (+38 mm)
        col.process_can_frame(0x204, bytes.fromhex("80 26 00 00 00 4F 04 00"), t0 + 0.02)
        arm = a_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(arm[0]), (38.0 - 330.0) * 0.001, places=4)
        self.assertAlmostEqual(float(arm[1]), 1103.0, places=1)

        # Standard sign-extended int32 negative (-6 mm: FA FF FF FF) still decodes identically
        col.process_can_frame(0x204, bytes.fromhex("00 FA FF FF FF 00 00 00"), t0 + 0.04)
        arm = a_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(arm[0]), (-6.0 - 330.0) * 0.001, places=4)

    def test_huace_ins_rtk_and_localization(self) -> None:
        imu_buf = SensorRingBuffer("imu", "can_imu")
        rtk_buf = SensorRingBuffer("rtk", "can_rtk")
        loc_buf = SensorRingBuffer("localization", "can_localization")

        lat, lon = 37.51521234, 121.32481234
        east0, north0, _ = wgs84_to_utm(lat, lon)
        cfg = CanInsConfig(
            world_origin_utm=(east0, north0, 0.0),
            lever_arm_offset_m=(1.0, 0.0),
        )
        col = InsRtkCanCollector(cfg, imu_buf, rtk_buf, loc_buf, enable_socket=False)

        unix_ts = 1731740000.5
        frames = encode_huace_frames(
            lat_deg=lat,
            lon_deg=lon,
            alt_m=15.5,
            heading_deg=90.0,  # Due East -> ENU yaw = 0 deg
            pitch_deg=1.2,
            roll_deg=-0.8,
            vel_e=1.5,
            vel_n=0.2,
            vel_u=0.0,
            vel_total=1.51,
            raw_gx_deg_s=10.0,
            raw_gy_deg_s=-5.0,
            raw_gz_deg_s=2.0,
            raw_ax_g=0.1,
            raw_ay_g=0.2,
            raw_az_g=-1.0,
            system_state=4,
            sats_used=27,
            pos_std_m=0.02,
            unix_ts=unix_ts,
        )
        t0 = time.time()
        for cid, payload in frames:
            col.process_can_frame(cid, payload, t0)

        self.assertIsNotNone(col.status()["gnss_unix_ts"])
        self.assertAlmostEqual(col.status()["gnss_unix_ts"], unix_ts, places=2)

        imu = imu_buf.latest_decoded()[1]
        # Body frame: wx = -raw_gy, wy = raw_gx, wz = raw_gz in rad/s
        self.assertAlmostEqual(float(imu[0]), math.radians(5.0), places=4)
        self.assertAlmostEqual(float(imu[1]), math.radians(10.0), places=4)
        self.assertAlmostEqual(float(imu[2]), math.radians(2.0), places=4)
        self.assertAlmostEqual(float(imu[8]), 90.0, places=2)

        rtk = rtk_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(rtk[0]), lat, places=5)
        self.assertAlmostEqual(float(rtk[1]), lon, places=5)
        self.assertAlmostEqual(float(rtk[8]), 27.0, places=1)
        self.assertAlmostEqual(float(rtk[9]), 4.0, places=1)

        loc = loc_buf.latest_decoded()[1]
        # heading=90 deg -> yaw=0 deg -> cos=1, sin=0 -> map_x = +offset_x = 1.0
        self.assertAlmostEqual(float(loc[0]), 1.0, places=2)
        self.assertAlmostEqual(float(loc[1]), 0.0, places=2)
        self.assertAlmostEqual(float(loc[2]), 15.5, places=2)
        self.assertAlmostEqual(float(loc[3]), 0.0, places=1)

    def test_huace_ins_le_real_frames_and_localization(self) -> None:
        imu_buf = SensorRingBuffer("imu", "can_imu")
        rtk_buf = SensorRingBuffer("rtk", "can_rtk")
        loc_buf = SensorRingBuffer("localization", "can_localization")

        # 1. Verify exact raw Intel little-endian frames captured on old car can1 @ 500k
        cfg_live = CanInsConfig(channel="can1", bitrate=500000, protocol="huace_ins_le")
        col_live = InsRtkCanCollector(cfg_live, imu_buf, rtk_buf, loc_buf, enable_socket=False)
        t0 = time.time()
        col_live.process_can_frame(0x320, bytes.fromhex("0100868b16000000"), t0)
        col_live.process_can_frame(0x321, bytes.fromhex("fdffffffffffff0f"), t0)
        col_live.process_can_frame(0x322, bytes.fromhex("dcff6ff2ff142700"), t0)
        col_live.process_can_frame(0x32A, bytes.fromhex("00003801e2ff0000"), t0)
        col_live.process_can_frame(0x32D, bytes.fromhex("0000000000000000"), t0)
        col_live.process_can_frame(0x32E, bytes.fromhex("0000000000000000"), t0)

        imu = imu_buf.latest_decoded()[1]
        # 0x321 LE: gx=-0.03, gy=-0.01, gz=-0.01 deg/s -> body: wx=-gy, wy=gx, wz=gz
        self.assertAlmostEqual(float(imu[0]), math.radians(0.01), places=5)
        self.assertAlmostEqual(float(imu[1]), math.radians(-0.03), places=5)
        self.assertAlmostEqual(float(imu[2]), math.radians(-0.01), places=5)
        # 0x322 LE: ax=-0.0036g, ay=-0.0218g, az=+1.0004g -> body: ax=ay*g, ay=-ax*g, az=-az*g
        self.assertAlmostEqual(float(imu[3]), -0.0218 * 9.81, places=3)
        self.assertAlmostEqual(float(imu[4]), 0.0036 * 9.81, places=3)
        self.assertAlmostEqual(float(imu[5]), -1.0004 * 9.81, places=3)
        # 0x32A LE: heading=0.00, huace_pitch=+3.12, huace_roll=-0.30 -> body roll=-3.12, pitch=-0.30
        self.assertAlmostEqual(float(imu[6]), -3.12, places=2)
        self.assertAlmostEqual(float(imu[7]), -0.30, places=2)
        self.assertAlmostEqual(float(imu[8]), 0.0, places=2)

        # 2. Verify full outdoor GNSS + yaw-rate roundtrip in Intel little-endian mode
        lat, lon = 37.51521234, 121.32481234
        east0, north0, _ = wgs84_to_utm(lat, lon)
        cfg_rt = CanInsConfig(
            protocol="huace_ins_le",
            world_origin_utm=(east0, north0, 0.0),
            lever_arm_offset_m=(1.0, 0.0),
        )
        col_rt = InsRtkCanCollector(cfg_rt, imu_buf, rtk_buf, loc_buf, enable_socket=False)
        unix_ts = 1731740000.5
        frames = encode_huace_frames(
            lat_deg=lat,
            lon_deg=lon,
            alt_m=15.5,
            heading_deg=90.0,
            pitch_deg=1.2,
            roll_deg=-0.8,
            vel_e=1.5,
            vel_n=0.2,
            vel_u=0.0,
            vel_total=1.51,
            raw_gx_deg_s=10.0,
            raw_gy_deg_s=-5.0,
            raw_gz_deg_s=12.5,
            raw_ax_g=0.1,
            raw_ay_g=0.2,
            raw_az_g=1.0,
            system_state=4,
            sats_used=27,
            pos_std_m=0.02,
            unix_ts=unix_ts,
            little_endian=True,
        )
        for cid, payload in frames:
            col_rt.process_can_frame(cid, payload, t0 + 0.1)

        self.assertAlmostEqual(col_rt.status()["gnss_unix_ts"], unix_ts, places=2)
        imu2 = imu_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(imu2[2]), math.radians(12.5), places=4)
        self.assertAlmostEqual(float(imu2[5]), -9.81, places=2)
        self.assertAlmostEqual(float(imu2[6]), -1.2, places=2)
        self.assertAlmostEqual(float(imu2[7]), -0.8, places=2)
        loc2 = loc_buf.latest_decoded()[1]
        self.assertAlmostEqual(float(loc2[0]), 1.0, places=2)
        self.assertAlmostEqual(float(loc2[2]), 15.5, places=2)

    def test_dbc_ruleset_parser(self) -> None:
        dbc_text = """
BO_ 513 CHASSIS_TEST: 8 VCU
 SG_ steering_deg : 8|16@1- (0.01,0) [-500|500] "deg" Vector__XXX
 SG_ speed_mps : 32|16@1+ (0.001,0) [0|50] "m/s" Vector__XXX
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.dbc"
            p.write_text(dbc_text, encoding="utf-8")
            rules = DbcRuleSet.from_file(p)
            frames = encode_jiabao_frames(steering_deg=23.45, speed_mps=1.80)
            decoded = rules.decode_frame(513, frames[0][1])
            self.assertAlmostEqual(decoded["steering_deg"], 23.45, places=2)
            self.assertAlmostEqual(decoded["speed_mps"], 1.80, places=3)


if __name__ == "__main__":
    unittest.main()
