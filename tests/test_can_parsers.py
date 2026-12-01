from __future__ import annotations

import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.collectors.can_chassis import ChassisCanCollector, encode_jiabao_frames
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
        # clamp_width = 0.20 + 0.25 + 0.67 = 1.12m
        self.assertAlmostEqual(float(arm[2]), 1.12, places=3)
        self.assertAlmostEqual(float(arm[4]), 0.20, places=3)
        self.assertAlmostEqual(float(arm[5]), 0.25, places=3)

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
