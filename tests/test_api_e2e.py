from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import urllib.request
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agv_data_loop.app.server import AgvLoopHttpServer
from agv_data_loop.config import load_config
from agv_data_loop.core.engine import DataLoopEngine
from agv_data_loop.core.validator import validate_episode
from test_catalog_and_uploaders import MockChunkServer


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestEndToEndClosedLoop(unittest.TestCase):
    def test_full_sim_ui_record_validate_sqlite_http_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_srv = MockChunkServer(tmp_path / "cloud_server")
            mock_thread = threading.Thread(target=mock_srv.serve_forever, daemon=True)
            mock_thread.start()
            cloud_url = f"http://127.0.0.1:{mock_srv.server_address[1]}"

            cfg = load_config("demo_sim", apply_runtime_overrides=False)
            cfg.storage.root_dir = str(tmp_path / "data_store")
            cfg.runtime_settings_path = str(tmp_path / "runtime.json")
            cfg.upload.auto_upload = True
            cfg.upload.target_url = cloud_url
            cfg.alignment.rate_hz = 5.0
            cfg.alignment.video_backend = "builtin_mp4"

            engine = DataLoopEngine(cfg, base_dir=tmp_path)
            engine.start()
            api_srv = AgvLoopHttpServer(("127.0.0.1", 0), engine)
            api_thread = threading.Thread(target=api_srv.serve_forever, daemon=True)
            api_thread.start()
            api_base = f"http://127.0.0.1:{api_srv.server_address[1]}"

            try:
                # 1. Wait until simulated sensors come online and camera preview renders PNG
                deadline = time.time() + 5.0
                online = False
                while time.time() < deadline:
                    st = _http_json(f"{api_base}/api/status")
                    sensors = {s["name"]: s for s in st["sensors"]}
                    if sensors.get("front_cam", {}).get("online") and sensors.get("chassis", {}).get("online"):
                        online = True
                        break
                    time.sleep(0.1)
                self.assertTrue(online, "Simulated sensors failed to come online")

                with urllib.request.urlopen(f"{api_base}/api/cameras/front_cam/preview.png", timeout=5.0) as r:
                    png_data = r.read()
                    self.assertTrue(png_data.startswith(b"\x89PNG"))

                # 2. Test HTTP upload destination via API
                test_res = _http_json(f"{api_base}/api/upload/test", "POST", {"target_url": cloud_url})
                self.assertTrue(test_res["ok"])

                # 3. Start recording via UI REST endpoint
                start_res = _http_json(f"{api_base}/api/record/start", "POST", {"note": "e2e_test"})
                self.assertTrue(start_res["ok"])
                ep_id = start_res["episode_id"]

                # Collect ~1.2s of 5Hz frames, inject takeover + manual bookmark in the middle
                time.sleep(0.5)
                _http_json(f"{api_base}/api/sim/takeover", "POST", {"duration_s": 0.6})
                _http_json(f"{api_base}/api/record/mark", "POST", {"note": "pallet_clamp_check"})
                time.sleep(1.0)

                # 4. Stop recording -> synchronously writes Zarr + faststart MP4 + validates + registers SQLite
                stop_res = _http_json(f"{api_base}/api/record/stop", "POST", {})
                ep = stop_res["episode"]
                self.assertIsNotNone(ep)
                self.assertEqual(ep["episode_id"], ep_id)
                self.assertEqual(ep["valid_status"], "VALID", msg=str(ep["valid_errors"]))
                self.assertGreaterEqual(ep["num_frames"], 5)
                self.assertTrue(ep["has_takeover"])
                self.assertGreaterEqual(ep["manual_mark_count"], 1)

                # Independently validate episode on disk
                val = validate_episode(Path(ep["local_dir"]))
                self.assertTrue(val.valid, msg=str(val.errors))

                # 5. Wait for background UploadManager to finish uploading episode to mock HTTP server
                up_deadline = time.time() + 10.0
                final_ep = None
                while time.time() < up_deadline:
                    final_ep = _http_json(f"{api_base}/api/episodes/{ep_id}")
                    if final_ep["upload_status"] == "UPLOADED":
                        break
                    time.sleep(0.15)

                self.assertIsNotNone(final_ep)
                assert final_ep is not None
                self.assertEqual(final_ep["upload_status"], "UPLOADED", msg=str(final_ep))
                self.assertEqual(final_ep["upload_progress"], 100.0)
                self.assertTrue((mock_srv.merged_dir / f"{ep_id}.tar").exists())

                # 6. Verify dashboard HTML serves cleanly
                with urllib.request.urlopen(f"{api_base}/", timeout=5.0) as html_r:
                    html = html_r.read().decode("utf-8")
                    self.assertIn("AGV 独立数据闭环工作台", html)
            finally:
                api_srv.shutdown()
                api_srv.server_close()
                engine.stop()
                mock_srv.shutdown()
                mock_srv.server_close()


if __name__ == "__main__":
    unittest.main()
