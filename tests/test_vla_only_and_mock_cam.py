from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from agv_data_loop.app.server import AgvLoopHttpServer
from agv_data_loop.collectors.mock_camera import MockBlackCameraCollector
from agv_data_loop.collectors.ros2_std_bridge import Ros2StdBridgeCollector
from agv_data_loop.config import CameraSpec, LidarSpec, load_config
from agv_data_loop.core.engine import DataLoopEngine
from agv_data_loop.core.ring_buffer import SensorRingBuffer
from agv_data_loop.core.validator import validate_episode
from read_episode_demo import read_episode_summary


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestMockBlackCameraAndVlaOnlyMode(unittest.TestCase):
    def test_clamp_flipcar_profile_loads_cleanly(self) -> None:
        cfg = load_config("clamp_flipcar", apply_runtime_overrides=False)
        self.assertEqual(cfg.profile_name, "clamp_flipcar")
        self.assertEqual(cfg.can_chassis.channel, "can0")
        self.assertEqual(cfg.can_chassis.bitrate, 500000)
        self.assertEqual(cfg.can_chassis.protocol, "jiabao_new")
        self.assertEqual(cfg.can_ins.channel, "can1")
        self.assertEqual(cfg.can_ins.bitrate, 500000)
        self.assertEqual(cfg.can_ins.protocol, "huace_ins_le")
        self.assertEqual([c.name for c in cfg.enabled_cameras()], ["front_cam", "left_cam", "right_cam"])
        self.assertTrue(all(c.source == "mock_black" for c in cfg.enabled_cameras()))
        self.assertEqual([l.name for l in cfg.enabled_lidars()], ["front_lidar", "left_lidar", "right_lidar"])
        self.assertEqual(cfg.alignment.record_mode, "full")

        cfg.alignment.record_mode = "vla_only"
        cfg.validate()
        self.assertEqual(cfg.active_lidars(), [])

    def test_mock_black_collector_produces_zero_rgb_frames(self) -> None:
        cams = [
            CameraSpec(name="front_cam", source="mock_black", width=320, height=180, fps=10),
            CameraSpec(name="right_cam", source="mock_black", width=320, height=180, fps=10),
        ]
        bufs = {c.name: SensorRingBuffer(c.name, "camera", maxlen=8) for c in cams}
        col = MockBlackCameraCollector(cams, bufs, record_hz=10.0, idle_hz=4.0)
        col.start()
        try:
            col.set_recording_active(True)
            time.sleep(0.25)
            for c in cams:
                snap = bufs[c.name].health_snapshot()
                self.assertTrue(snap["online"])
                self.assertEqual(snap["summary"].get("source"), "mock_black")
                item = bufs[c.name].latest_decoded()
                self.assertIsNotNone(item)
                assert item is not None
                _, img = item
                self.assertEqual(img.shape, (180, 320, 3))
                self.assertEqual(img.dtype, np.uint8)
                self.assertEqual(int(img.max()), 0)
        finally:
            col.stop()

    def test_ros2_bridge_skips_lidars_when_include_lidars_false(self) -> None:
        cams = [CameraSpec(name="front_cam", source="ros2", topic="/cam/front", width=320, height=180)]
        lids = [LidarSpec(name="front_lidar", source="ros2", topic="/front_points")]
        cbufs = {"front_cam": SensorRingBuffer("front_cam", "camera", maxlen=4)}
        lbufs = {"front_lidar": SensorRingBuffer("front_lidar", "lidar", maxlen=4)}
        bridge = Ros2StdBridgeCollector("rmw_cyclonedds_cpp", cams, lids, cbufs, lbufs, on_demand=True)

        bridge.set_recording_active(True, wait_sync_s=0.0, wait_first_frame_s=0.0, include_lidars=False)
        want_cams, want_lids = bridge.desired_active_sensors()
        self.assertEqual(want_cams, {"front_cam"})
        self.assertEqual(want_lids, set())

        bridge.set_recording_active(True, wait_sync_s=0.0, wait_first_frame_s=0.0, include_lidars=True)
        want_cams, want_lids = bridge.desired_active_sensors()
        self.assertEqual(want_cams, {"front_cam"})
        self.assertEqual(want_lids, {"front_lidar"})

    def test_vla_only_record_mode_e2e_api_and_mock_black_mp4(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config("clamp_flipcar", apply_runtime_overrides=False)
            cfg.simulation_mode = False
            cfg.auto_bringup_sensors = False
            # Disable hardware SocketCAN sockets for portable CI/dev test while keeping mock_black cameras live
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = False
            cfg.storage.root_dir = str(tmp_path / "data_store")
            cfg.runtime_settings_path = str(tmp_path / "runtime.json")
            cfg.upload.auto_upload = False
            cfg.alignment.rate_hz = 5.0
            cfg.alignment.video_backend = "builtin_mp4"
            cfg.alignment.video_width = 160
            cfg.alignment.video_height = 90
            cfg.alignment.keyframe_interval_s = 0.5  # verify mock_black still skips black keyframes
            for cam in cfg.cameras:
                cam.width = 160
                cam.height = 90

            engine = DataLoopEngine(cfg, base_dir=tmp_path)
            engine.start()
            api_srv = AgvLoopHttpServer(("127.0.0.1", 0), engine)
            api_thread = threading.Thread(target=api_srv.serve_forever, daemon=True)
            api_thread.start()
            base = f"http://127.0.0.1:{api_srv.server_address[1]}"

            try:
                # 1. Switch to VLA-only mode via REST API (and test mutual exclusion with mapping mode)
                code, res_map = _http_json(f"{base}/api/system/lidar_dtype", "POST", {"mapping_mode": True})
                self.assertEqual(code, 200)
                self.assertTrue(res_map["mapping_mode"])
                self.assertFalse(res_map["vla_only"])

                code, res_vla = _http_json(f"{base}/api/system/record_mode", "POST", {"vla_only": True})
                self.assertEqual(code, 200)
                self.assertTrue(res_vla["ok"])
                self.assertTrue(res_vla["vla_only"])
                self.assertFalse(res_vla["mapping_mode"])
                self.assertEqual(res_vla["record_mode"], "vla_only")

                # 2. Readiness should mark cameras as mock_black ready and lidars as skipped-ready
                code, st = _http_json(f"{base}/api/status")
                self.assertEqual(code, 200)
                self.assertTrue(st["vla_only"])
                groups = {g["key"]: g for g in st["readiness"]["groups"]}
                self.assertTrue(groups["cameras"]["ready"])
                self.assertIn("全黑模拟", groups["cameras"]["detail"])
                self.assertTrue(groups["lidars"]["ready"])
                self.assertIn("VLA", groups["lidars"]["detail"])
                self.assertTrue(st["readiness"]["all_ready"])

                # Preview endpoint serves valid PNG from mock_black camera
                with urllib.request.urlopen(f"{base}/api/cameras/front_cam/preview.png", timeout=5.0) as r:
                    self.assertTrue(r.read().startswith(b"\x89PNG"))

                # 3. Record episode; switching record_mode during recording must return 409 CONFLICT
                code, start_res = _http_json(
                    f"{base}/api/record/start", "POST", {"tags": "VLA采集", "note": "mock_cam_vla_test"}
                )
                self.assertEqual(code, 200)
                self.assertTrue(start_res["ok"])

                code_conflict, res_conflict = _http_json(
                    f"{base}/api/system/record_mode", "POST", {"record_mode": "full"}
                )
                self.assertEqual(code_conflict, 409)
                self.assertFalse(res_conflict["ok"])

                time.sleep(1.1)
                code, stop_res = _http_json(f"{base}/api/record/stop", "POST", {})
                self.assertEqual(code, 200)
                ep = stop_res["episode"]
                self.assertIsNotNone(ep)
                self.assertEqual(ep["valid_status"], "VALID", msg=str(ep["valid_errors"]))

                ep_dir = Path(ep["local_dir"])
                meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["record_mode"], "vla_only")
                self.assertTrue(meta["vla_only"])
                self.assertEqual(meta["enabled_lidars"], [])
                self.assertEqual(meta["enabled_cameras"], ["front_cam", "left_cam", "right_cam"])
                self.assertEqual(meta["camera_sources"]["front_cam"], "mock_black")
                self.assertFalse((ep_dir / "data.zarr" / "lidars").exists())
                # Mock black cameras must not waste disk on 1080p black keyframes
                self.assertEqual(meta["keyframes"]["images_written"], 0)
                # Alignment stats should not carry skipped unrecorded lidar keys
                self.assertNotIn("front_lidar", meta["alignment_stats"])

                val = validate_episode(ep_dir)
                self.assertTrue(val.valid, msg=str(val.errors))
                summary = read_episode_summary(ep_dir)
                self.assertTrue(summary["valid"])
                self.assertEqual(summary["lidars"], {})
                self.assertEqual(set(summary["videos"].keys()), {"front_cam", "left_cam", "right_cam"})
            finally:
                api_srv.shutdown()
                api_srv.server_close()
                engine.stop()


if __name__ == "__main__":
    unittest.main()
