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
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.app.server import AgvLoopHttpServer
from agv_data_loop.collectors.v4l2_camera import (
    frame_signal_stats,
    is_uniform_dead_frame,
    probe_v4l2_devices,
)
from agv_data_loop.config import load_config
from agv_data_loop.core.engine import DataLoopEngine
from agv_data_loop.core.validator import validate_episode


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestFlexibleCameraManagement(unittest.TestCase):
    def test_dead_frame_detection_catches_miivii_solid_green_and_passes_real_image(self) -> None:
        # Miivii unconnected GMSL2 returns BGR=(0, 154, 0) solid green
        green_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        green_bgr[:, :, 1] = 154
        st_green = frame_signal_stats(green_bgr, is_bgr=True)
        self.assertTrue(st_green["is_dead"])
        self.assertIn("纯绿", st_green["reason"])
        self.assertTrue(is_uniform_dead_frame(green_bgr, is_bgr=True))

        # Solid black dead frame
        black_bgr = np.zeros((540, 960, 3), dtype=np.uint8)
        st_black = frame_signal_stats(black_bgr, is_bgr=True)
        self.assertTrue(st_black["is_dead"])
        self.assertIn("纯黑", st_black["reason"])

        # Real textured camera image passes
        rng = np.random.default_rng(42)
        real_bgr = rng.integers(30, 220, size=(540, 960, 3), dtype=np.uint8)
        st_real = frame_signal_stats(real_bgr, is_bgr=True)
        self.assertFalse(st_real["is_dead"])
        self.assertFalse(is_uniform_dead_frame(real_bgr, is_bgr=True))
        self.assertGreater(st_real["max_std"], 20.0)

    def test_probe_v4l2_reuses_active_collectors_without_reopening(self) -> None:
        class _FakeV4l2:
            def __init__(self, dev: str, sig: bool) -> None:
                self.spec = type("S", (), {"device": dev})()
                self._sig = sig

            def status(self) -> dict:
                return {
                    "opened": True,
                    "signal_ok": self._sig,
                    "actual_resolution": "1920x1080",
                    "device_name": "vi-output, mv-max9296 2-0005",
                    "rgb_mean": [140.0, 140.0, 140.0],
                    "rgb_std": [45.0, 44.0, 46.0],
                    "last_error": "",
                }

        active = {"left_cam": _FakeV4l2("/dev/video1", True)}
        probed_paths: list[str] = []

        def _fake_probe_one(path: str, dev_name: str, std_thresh: float = 1.5) -> dict:
            probed_paths.append(path)
            return {
                "path": path,
                "name": dev_name,
                "opened": True,
                "has_signal": False,
                "res": "1920x1080",
                "rgb_mean": [0.0, 154.0, 0.0],
                "rgb_std": [0.0, 0.0, 0.0],
                "in_use_by": "",
                "reason": "纯绿无信号帧(未接相机)",
                "probe_ms": 50.0,
            }

        with mock.patch(
            "agv_data_loop.collectors.v4l2_camera._probe_single_v4l2_device",
            side_effect=_fake_probe_one,
        ):
            res = probe_v4l2_devices(
                devices=["/dev/video0", "/dev/video1", "/dev/video2"],
                active_collectors=active,  # type: ignore[arg-type]
            )

        # /dev/video1 must NOT be probed via cv2 because left_cam already holds it
        self.assertEqual(sorted(probed_paths), ["/dev/video0", "/dev/video2"])
        by_path = {d["path"]: d for d in res}
        self.assertTrue(by_path["/dev/video1"]["has_signal"])
        self.assertEqual(by_path["/dev/video1"]["in_use_by"], "left_cam")
        self.assertFalse(by_path["/dev/video0"]["has_signal"])
        self.assertFalse(by_path["/dev/video2"]["has_signal"])

    def test_hot_swap_cameras_persistence_master_fallback_and_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rt_path = tmp_path / "runtime_clamp_flipcar.json"
            cfg = load_config("clamp_flipcar", runtime_settings_path=str(rt_path), apply_runtime_overrides=False)
            cfg.simulation_mode = False
            cfg.auto_bringup_sensors = False
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = False
            cfg.storage.root_dir = str(tmp_path / "data_store")
            cfg.upload.auto_upload = False
            cfg.alignment.rate_hz = 5.0
            cfg.alignment.record_mode = "vla_only"
            cfg.alignment.video_backend = "builtin_mp4"
            cfg.alignment.video_width = 160
            cfg.alignment.video_height = 90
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
                # 1. GET /api/cameras/config returns all 3 cameras
                code, cur = _http_json(f"{base}/api/cameras/config")
                self.assertEqual(code, 200)
                self.assertEqual([c["name"] for c in cur["cameras"]], ["front_cam", "left_cam", "right_cam"])
                self.assertEqual(cur["master_sensor"], "front_cam")

                # 2. Reject duplicate V4L2 device binding with HTTP 400
                code_dup, err_dup = _http_json(
                    f"{base}/api/cameras/config",
                    "POST",
                    {
                        "cameras": [
                            {"name": "front_cam", "enabled": True, "source": "v4l2", "device": "/dev/video1"},
                            {"name": "left_cam", "enabled": True, "source": "v4l2", "device": "/dev/video1"},
                        ]
                    },
                )
                self.assertEqual(code_dup, 400)
                self.assertFalse(err_dup["ok"])

                # 3. Disable front_cam and right_cam, keep only left_cam (mock_black) -> master_sensor falls back to left_cam
                code, upd = _http_json(
                    f"{base}/api/cameras/config",
                    "POST",
                    {
                        "cameras": [
                            {"name": "front_cam", "enabled": False},
                            {"name": "left_cam", "enabled": True, "source": "mock_black"},
                            {"name": "right_cam", "enabled": False},
                        ]
                    },
                )
                self.assertEqual(code, 200, msg=str(upd))
                self.assertTrue(upd["ok"])
                self.assertEqual(upd["master_sensor"], "left_cam")
                self.assertEqual([c.name for c in engine.cfg.enabled_cameras()], ["left_cam"])
                self.assertIn("left_cam", engine.camera_buffers)
                self.assertNotIn("front_cam", engine.camera_buffers)
                self.assertNotIn("right_cam", engine.camera_buffers)

                # Verify persistence to runtime_clamp_flipcar.json
                self.assertTrue(rt_path.is_file())
                reloaded = load_config(
                    "clamp_flipcar", runtime_settings_path=str(rt_path), apply_runtime_overrides=True
                )
                self.assertEqual([c.name for c in reloaded.enabled_cameras()], ["left_cam"])
                self.assertEqual(reloaded.effective_master_sensor(), "left_cam")

                # 4. Record a 1-camera episode and verify camera edits return 409 CONFLICT while recording
                code, st_rec = _http_json(f"{base}/api/record/start", "POST", {"tags": "单目测试"})
                self.assertEqual(code, 200)
                self.assertTrue(st_rec["ok"])

                code_409, res_409 = _http_json(
                    f"{base}/api/cameras/config",
                    "POST",
                    {"cameras": [{"name": "front_cam", "enabled": True, "source": "mock_black"}]},
                )
                self.assertEqual(code_409, 409)
                self.assertTrue(res_409["recording"])

                code_p409, _ = _http_json(
                    f"{base}/api/cameras/probe", "POST", {"auto_apply": True, "fallback_mode": "mock_black"}
                )
                self.assertEqual(code_p409, 409)

                time.sleep(0.9)
                code, stop_res = _http_json(f"{base}/api/record/stop", "POST", {})
                self.assertEqual(code, 200)
                ep = stop_res["episode"]
                self.assertIsNotNone(ep)
                self.assertEqual(ep["valid_status"], "VALID", msg=str(ep["valid_errors"]))

                ep_dir = Path(ep["local_dir"])
                meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
                self.assertEqual(meta["enabled_cameras"], ["left_cam"])
                self.assertTrue((ep_dir / "videos" / "left_cam.mp4").is_file())
                self.assertFalse((ep_dir / "videos" / "front_cam.mp4").exists())
                self.assertFalse((ep_dir / "videos" / "right_cam.mp4").exists())
                val = validate_episode(ep_dir)
                self.assertTrue(val.valid, msg=str(val.errors))

                # 5. Disable ALL cameras -> master_sensor becomes "" (clock fallback) and recording still validates!
                code, all_off = _http_json(
                    f"{base}/api/cameras/config",
                    "POST",
                    {"cameras": [{"name": "left_cam", "enabled": False}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(all_off["master_sensor"], "")
                code, status_now = _http_json(f"{base}/api/status")
                groups = {g["key"]: g for g in status_now["readiness"]["groups"]}
                self.assertTrue(groups["cameras"]["ready"])
                self.assertIn("停用", groups["cameras"]["detail"])

                # 6. Probe with mocked V4L2 response (/dev/video1 live -> front_cam, others solid green) & auto_apply
                fake_scan = [
                    {"path": "/dev/video0", "name": "mv-max9296", "opened": True, "has_signal": False, "res": "1920x1080", "reason": "纯绿无信号帧(未接相机)"},
                    {"path": "/dev/video1", "name": "mv-max9296", "opened": True, "has_signal": True, "res": "1920x1080", "reason": "正常实拍画面"},
                    {"path": "/dev/video3", "name": "mv-max9296", "opened": True, "has_signal": False, "res": "1920x1080", "reason": "纯绿无信号帧(未接相机)"},
                ]
                with mock.patch.object(engine, "_scan_v4l2_devices", return_value=fake_scan), mock.patch(
                    "agv_data_loop.collectors.v4l2_camera.V4l2CameraCollector.start"
                ):
                    code, pr = _http_json(
                        f"{base}/api/cameras/probe",
                        "POST",
                        {"auto_apply": True, "fallback_mode": "mock_black"},
                    )
                self.assertEqual(code, 200, msg=str(pr))
                self.assertTrue(pr["ok"])
                self.assertTrue(pr["applied"])
                self.assertEqual(pr["live_v4l2_count"], 1)
                by_cam = {c["name"]: c for c in pr["cameras"]}
                self.assertEqual(by_cam["front_cam"]["source"], "v4l2")
                self.assertEqual(by_cam["front_cam"]["device"], "/dev/video1")
                self.assertTrue(by_cam["front_cam"]["enabled"])
                self.assertEqual(by_cam["left_cam"]["source"], "mock_black")
                self.assertEqual(by_cam["right_cam"]["source"], "mock_black")
                self.assertEqual(pr["master_sensor"], "front_cam")

                # Re-probe with fallback_mode="disabled" -> only front_cam stays enabled
                with mock.patch.object(engine, "_scan_v4l2_devices", return_value=fake_scan), mock.patch(
                    "agv_data_loop.collectors.v4l2_camera.V4l2CameraCollector.start"
                ):
                    code, pr2 = _http_json(
                        f"{base}/api/cameras/probe",
                        "POST",
                        {"auto_apply": True, "fallback_mode": "disabled"},
                    )
                self.assertEqual(code, 200)
                by_cam2 = {c["name"]: c for c in pr2["cameras"]}
                self.assertTrue(by_cam2["front_cam"]["enabled"])
                self.assertFalse(by_cam2["left_cam"]["enabled"])
                self.assertFalse(by_cam2["right_cam"]["enabled"])

                # Also verify real non-front V4L2 camera becomes master_sensor even when front_cam is mock_black
                fake_scan_left = [
                    {"path": "/dev/video0", "name": "mv-max9296", "opened": True, "has_signal": True, "res": "1920x1080", "reason": "正常实拍画面"},
                    {"path": "/dev/video1", "name": "mv-max9296", "opened": True, "has_signal": False, "res": "1920x1080", "reason": "纯绿无信号帧(未接相机)"},
                ]
                with mock.patch.object(engine, "_scan_v4l2_devices", return_value=fake_scan_left), mock.patch(
                    "agv_data_loop.collectors.v4l2_camera.V4l2CameraCollector.start"
                ):
                    code, pr3 = _http_json(
                        f"{base}/api/cameras/probe",
                        "POST",
                        {"auto_apply": True, "fallback_mode": "mock_black"},
                    )
                self.assertEqual(code, 200)
                self.assertEqual(pr3["master_sensor"], "left_cam")
            finally:
                api_srv.shutdown()
                api_srv.server_close()
                engine.stop()


if __name__ == "__main__":
    unittest.main()
