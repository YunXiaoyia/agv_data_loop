from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from agv_data_loop.collectors.raw_can_recorder import RawCanSidecarCollector
from agv_data_loop.config import load_config
from agv_data_loop.core.engine import DataLoopEngine
from agv_data_loop.core.validator import validate_episode
from agv_data_loop.core.zarr_writer import read_zarr_array
from read_episode_demo import read_episode_summary
from redecode_raw_can import export_candump_log, inspect_raw_can, redecode_episode


class TestLosslessRawCanAndOfflineRedecode(unittest.TestCase):
    def test_raw_can_sidecar_idle_zero_overhead_and_cursor_drain(self) -> None:
        col = RawCanSidecarCollector(
            channel_specs=[{"channel": "can0", "roles": ["chassis"], "bitrate": 500000, "protocol": "jiabao_new"}],
            enable_socket=False,
        )
        col.start()
        try:
            # While idle, ingest_frame ignores frames and zero sockets are open
            self.assertFalse(col.status()["recording_active"])
            col.ingest_frame("can0", 0x201, bytes.fromhex("08cc01000000204e"), 100.0)
            drained, cur = col.drain_since({"can0": 0})
            self.assertEqual(drained["can0"], [])

            # Activate recording and verify zero-drop cursor drains
            col.set_recording_active(True)
            c0 = col.latest_cursors()
            col.ingest_frame("can0", 0x201, bytes.fromhex("08cc01000000204e"), 101.0)
            col.ingest_frame("can0", 0x211, bytes.fromhex("000000000e010000"), 101.02)
            batch1, c1 = col.drain_since(c0)
            self.assertEqual(len(batch1["can0"]), 2)
            self.assertEqual(batch1["can0"][1][1], 0x211)

            # Second drain with updated cursor returns only new frames
            col.ingest_frame("can0", 0x215, bytes.fromhex("8501450100000000"), 101.04)
            batch2, c2 = col.drain_since(c1)
            self.assertEqual(len(batch2["can0"]), 1)
            self.assertEqual(batch2["can0"][0][1], 0x215)
            self.assertGreater(c2["can0"], c1["can0"])
        finally:
            col.stop()

    def test_sim_engine_records_raw_can_and_preserves_across_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("demo_sim", apply_runtime_overrides=False)
            cfg.simulation_mode = True
            cfg.storage.root_dir = str(tmp_path / "data_store")
            cfg.runtime_settings_path = str(tmp_path / "runtime.json")
            cfg.upload.auto_upload = False
            cfg.alignment.rate_hz = 10.0
            cfg.alignment.max_episode_seconds = 0.85
            cfg.alignment.video_backend = "builtin_mp4"
            cfg.alignment.enable_raw_can = True

            engine = DataLoopEngine(cfg, base_dir=tmp_path)
            engine.start()
            try:
                time.sleep(0.25)
                res = engine.start_recording(note="raw_can_split_test", tags=["raw_can"])
                self.assertTrue(res["ok"])
                time.sleep(1.7)
                engine.stop_recording(wait=True)

                eps = sorted((tmp_path / "data_store" / "episodes").iterdir())
                self.assertGreaterEqual(len(eps), 2, msg="Expected auto-split into >=2 episodes")

                for ep_dir in eps:
                    val = validate_episode(ep_dir)
                    self.assertTrue(val.valid, msg=f"{ep_dir.name} invalid: {val.errors}")
                    summary = read_episode_summary(ep_dir)
                    self.assertIn("raw_can", summary)
                    self.assertGreater(summary["raw_can"][cfg.can_chassis.channel]["count"], 0)
                    self.assertGreater(summary["raw_can"][cfg.can_ins.channel]["count"], 0)
            finally:
                engine.stop()

    def test_offline_redecode_recovers_wrong_endian_ins_and_keeps_unparsed_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("clamp_flipcar", apply_runtime_overrides=False)
            cfg.simulation_mode = False
            cfg.auto_bringup_sensors = False
            cfg.storage.root_dir = str(tmp_path / "data_store")
            cfg.runtime_settings_path = str(tmp_path / "runtime.json")
            cfg.upload.auto_upload = False
            cfg.alignment.record_mode = "vla_only"
            cfg.alignment.rate_hz = 10.0
            cfg.alignment.video_backend = "builtin_mp4"
            cfg.alignment.video_width = 160
            cfg.alignment.video_height = 90
            cfg.alignment.enable_raw_can = True
            for cam in cfg.cameras:
                cam.width = 160
                cam.height = 90
            # Deliberately misconfigure INS as big-endian `huace_ins` while real Intel LE frames arrive!
            cfg.can_ins.protocol = "huace_ins"

            engine = DataLoopEngine(cfg, base_dir=tmp_path)
            # Disable hardware socket threads so test feeds exact live-captured bytes deterministically
            if engine.chassis_collector is not None:
                engine.chassis_collector._reader = None
            if engine.ins_collector is not None:
                engine.ins_collector._reader = None
            if engine.raw_can_collector is not None:
                engine.raw_can_collector.enable_socket = False

            engine.start()
            try:
                engine.start_recording(note="wrong_endian_recovery_test", tags=["VLA采集"])
                assert engine.chassis_collector is not None
                assert engine.ins_collector is not None
                assert engine.raw_can_collector is not None

                # Feed 1.0s of real old-car CAN bytes:
                # - can0: 0x201, 0x204 (FA FF 00 00 = -6mm), 0x215, PLUS unparsed 0x211 (flip dump sensor)
                # - can1: real Intel LE 0x320, 0x321, 0x322 (az=+1.0004g), 0x32A (pitch=+3.12, roll=-0.30)
                can0_frames = [
                    (0x201, bytes.fromhex("08cc01000000204e")),
                    (0x204, bytes.fromhex("80faff0000500400")),
                    (0x211, bytes.fromhex("000000000e010000")),  # unparsed dump_position=270
                    (0x215, bytes.fromhex("8501450100000000")),
                ]
                can1_frames = [
                    (0x320, bytes.fromhex("0100868b16000000")),
                    (0x321, bytes.fromhex("fdffffffffffff0f")),
                    (0x322, bytes.fromhex("dcff6ff2ff142700")),
                    (0x32A, bytes.fromhex("00003801e2ff0000")),
                    (0x32D, bytes.fromhex("0000000000000000")),
                    (0x32E, bytes.fromhex("0000000000000000")),
                ]

                for _ in range(12):
                    now = time.time()
                    for cid, data in can0_frames:
                        engine.chassis_collector.process_can_frame(cid, data, now)
                        engine.raw_can_collector.ingest_frame("can0", cid, data, now)
                    for cid, data in can1_frames:
                        engine.ins_collector.process_can_frame(cid, data, now)
                        engine.raw_can_collector.ingest_frame("can1", cid, data, now)
                    time.sleep(0.08)

                stop_res = engine.stop_recording(wait=True)
                ep = stop_res["episode"]
                self.assertIsNotNone(ep)
                ep_dir = Path(ep["local_dir"])
                self.assertEqual(ep["valid_status"], "VALID", msg=str(ep["valid_errors"]))

                # 1. Confirm online IMU was corrupted by wrong big-endian protocol
                bad_imu = read_zarr_array(ep_dir / "data.zarr" / "imu")
                valid_bad = bad_imu[np.isfinite(bad_imu[:, 6])]
                self.assertGreater(len(valid_bad), 0)
                self.assertGreater(abs(float(valid_bad[-1, 6])), 100.0)

                # 2. Confirm lossless raw_can preserved unparsed 0x211 on can0 and all 0x32* on can1
                insp = inspect_raw_can(ep_dir)
                self.assertIn("0x211", insp["channels"]["can0"]["ids"])
                self.assertEqual(
                    insp["channels"]["can0"]["ids"]["0x211"]["sample_hex"], "000000000e010000"
                )
                self.assertIn("0x32A", insp["channels"]["can1"]["ids"])

                # 3. Export candump -l log and check format
                candump_path = tmp_path / "export.candump.log"
                exported = export_candump_log(ep_dir, candump_path)
                self.assertGreater(exported, 0)
                lines = candump_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), exported)
                self.assertTrue(any(" can0 211#000000000E010000" in ln for ln in lines))
                self.assertTrue(any(" can1 32A#00003801E2FF0000" in ln for ln in lines))

                # 4. Offline re-decode with corrected `huace_ins_le` into a clean new directory
                fixed_dir = tmp_path / "fixed_episode"
                redec = redecode_episode(
                    ep_dir,
                    output_dir=fixed_dir,
                    ins_protocol="huace_ins_le",
                    chassis_protocol="jiabao_new",
                )
                self.assertTrue(redec["valid"], msg=str(redec["errors"]))

                fixed_imu = read_zarr_array(fixed_dir / "data.zarr" / "imu")
                valid_fixed = fixed_imu[np.isfinite(fixed_imu[:, 6])]
                self.assertGreater(len(valid_fixed), 0)
                # Recovered physical IMU: az ~ -9.81 m/s^2, roll = -3.12 deg, pitch = -0.30 deg
                self.assertAlmostEqual(float(valid_fixed[-1, 5]), -1.0004 * 9.81, places=2)
                self.assertAlmostEqual(float(valid_fixed[-1, 6]), -3.12, places=2)
                self.assertAlmostEqual(float(valid_fixed[-1, 7]), -0.30, places=2)

                fixed_arm = read_zarr_array(fixed_dir / "data.zarr" / "arm")
                valid_arm = fixed_arm[np.isfinite(fixed_arm[:, 0])]
                self.assertAlmostEqual(float(valid_arm[-1, 0]), (-6.0 - 330.0) * 0.001, places=4)

                meta_fixed = json.loads((fixed_dir / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(len(meta_fixed["redecoded_history"]), 1)
                self.assertEqual(meta_fixed["redecoded_history"][0]["ins"]["protocol"], "huace_ins_le")
            finally:
                engine.stop()


if __name__ == "__main__":
    unittest.main()
