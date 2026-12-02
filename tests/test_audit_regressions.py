from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import unittest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.app.cli import main as cli_main
from agv_data_loop.app.server import AgvLoopHttpServer
from agv_data_loop.catalog.sqlite_store import SQLiteEpisodeStore
from agv_data_loop.collectors.can_chassis import ChassisCanCollector, encode_jiabao_frames
from agv_data_loop.collectors.can_ins_rtk import InsRtkCanCollector, encode_huace_frames
from agv_data_loop.collectors.can_manager import required_can_channels
from agv_data_loop.collectors.can_utils import DbcRuleSet, build_can_raw_filters
from agv_data_loop.collectors.perception_launcher import (
    PerceptionLauncher,
    _find_dds_asset,
    _select_camera_launch_cmd,
    discover_perception_workspaces,
)
from agv_data_loop.collectors.ros2_std_bridge import Ros2StdBridgeCollector, _header_stamp_or_now
from agv_data_loop.config import (
    AppConfig,
    CameraSpec,
    CanChassisConfig,
    CanInsConfig,
    LidarSpec,
    apply_user_settings,
    find_project_root,
    load_config,
    resolve_dbc_path,
)
from agv_data_loop.core.aligner import MultiSensorAligner
from agv_data_loop.core.engine import DataLoopEngine
from agv_data_loop.core.ring_buffer import BufferSample, SensorRingBuffer
from agv_data_loop.core.video_writer import inspect_mp4_container
from agv_data_loop.uploader.http_chunk import HttpChunkDriver


class TestAuditRegressions(unittest.TestCase):
    def test_concurrent_lazy_decode_race_safety(self) -> None:
        """Regression #1: Concurrent Web preview + Aligner decode must invoke decoder once and never see None."""
        calls = 0
        calls_lock = threading.Lock()
        errors: list[Exception] = []

        def slow_decoder(payload: bytes) -> np.ndarray:
            nonlocal calls
            if payload is None:
                raise RuntimeError("raw_payload was cleared before decode finished!")
            time.sleep(0.015)
            with calls_lock:
                calls += 1
            return np.frombuffer(payload, dtype=np.uint8)

        sample = BufferSample(timestamp=100.0, raw_payload=b"\x01\x02\x03\x04", decoder=slow_decoder)

        def worker() -> None:
            try:
                out = sample.decode()
                assert out.tolist() == [1, 2, 3, 4]
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(calls, 1)
        self.assertIsNone(sample.raw_payload)

    def test_max_hold_expiry_and_seamless_split_continuity(self) -> None:
        """Regression #9: Unplugged sensor must expire hold after max_hold_s; split must preserve live hold."""
        buf = SensorRingBuffer("chassis", "can_chassis")
        aligner = MultiSensorAligner(rate_hz=5.0, master_sensor="front_cam", fallback_to_clock=True)
        aligner.register_sensor("chassis", buf, tolerance_ms=100.0, allow_hold=True, max_hold_s=0.6)

        buf.push(10.0, {"v": 42})
        f0 = aligner.step(clock_now=10.0)
        self.assertEqual(f0.sensors["chassis"].status, "new")

        # Seamless episode split preserves held data within max_hold_s
        aligner.reset_for_split()
        f1 = aligner.step(clock_now=10.2)
        self.assertEqual(f1.sensors["chassis"].status, "hold")
        self.assertEqual(f1.sensors["chassis"].data, {"v": 42})

        # Once unplugged longer than max_hold_s (0.6s), transitions to skip instead of freezing forever
        f_expired = aligner.step(clock_now=10.8)
        self.assertEqual(f_expired.sensors["chassis"].status, "skip")
        self.assertIsNone(f_expired.sensors["chassis"].data)

    def test_ros2_clock_skew_fallback_and_huace_body_roll_pitch(self) -> None:
        """Regressions #6 & #8: Unsynced header.stamp falls back to wall clock; Huace 810 transforms roll/pitch."""

        class _FakeMsg:
            class header:
                class stamp:
                    sec = 1700000000  # Far in the past vs current time.time()
                    nanosec = 0

        now = time.time()
        chosen_ts = _header_stamp_or_now(_FakeMsg(), max_clock_skew_s=0.5)
        self.assertLess(abs(chosen_ts - now), 0.1)

        imu_buf = SensorRingBuffer("imu", "can_imu")
        rtk_buf = SensorRingBuffer("rtk", "can_rtk")
        col = InsRtkCanCollector(CanInsConfig(), imu_buf, rtk_buf, enable_socket=False)
        for cid, payload in encode_huace_frames(pitch_deg=3.5, roll_deg=-1.8, heading_deg=120.0):
            col.process_can_frame(cid, payload, now)

        imu = imu_buf.latest_decoded()[1]
        # Body roll = -huace_pitch = -3.5; Body pitch = huace_roll = -1.8
        self.assertAlmostEqual(float(imu[6]), -3.5, places=2)
        self.assertAlmostEqual(float(imu[7]), -1.8, places=2)
        self.assertAlmostEqual(float(imu[8]), 120.0, places=2)

    def test_failed_upload_exponential_backoff_and_active_delete_guard(self) -> None:
        """Regressions #2a & #10: Failed episode backs off; deleting UPLOADING episode is rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteEpisodeStore(Path(tmp) / "catalog.db")
            try:
                store.register_episode(
                    {
                        "episode_id": "ep_1",
                        "local_dir": str(Path(tmp) / "ep_1"),
                        "valid_status": "VALID",
                        "upload_status": "PENDING",
                    }
                )
                claimed = store.claim_next_upload_candidate(max_retries=5)
                self.assertIsNotNone(claimed)

                # Deleting while UPLOADING must raise RuntimeError
                with self.assertRaises(RuntimeError):
                    store.delete_episode("ep_1")

                # Mark failed -> immediate next poll must NOT spin-claim within < 2s backoff!
                store.mark_upload_failed("ep_1", "network_unreachable")
                self.assertIsNone(store.claim_next_upload_candidate(max_retries=5))

                # Manual retry (specific_episode_id) bypasses backoff immediately
                manual = store.claim_next_upload_candidate(max_retries=5, specific_episode_id="ep_1")
                self.assertIsNotNone(manual)
            finally:
                store.close()

    def test_path_traversal_vehicle_id_sanitization_and_corrupt_mp4_safety(self) -> None:
        """Regressions #2b, #4b, #12: Sanitize vehicle_id, block traversal IDs, handle truncated moov."""
        cfg = AppConfig(vehicle_id="clamp_car_01")
        with self.assertRaises(ValueError):
            apply_user_settings(cfg, {"vehicle_id": "../../evil/car"}, persist=False)
        # In-memory vehicle_id remains uncorrupted when validation rejects input
        self.assertEqual(cfg.vehicle_id, "clamp_car_01")

        with tempfile.TemporaryDirectory() as tmp:
            bad_mp4 = Path(tmp) / "trunc.mp4"
            # Valid outer box headers (moov=8 bytes empty, mdat=8 bytes empty) -> truncated moov interior
            bad_mp4.write_bytes(b"\x00\x00\x00\x08moov\x00\x00\x00\x08mdat")
            info = inspect_mp4_container(bad_mp4)
            self.assertFalse(info["valid"])

            cfg.storage.root_dir = str(Path(tmp) / "store")
            cfg.simulation_mode = False
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = False
            eng = DataLoopEngine(cfg, base_dir=Path(tmp))
            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                req = urllib.request.Request(f"{base}/api/episodes/..%2F..%2Fetc", method="DELETE")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5.0)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

    def test_cli_dedup_guard_and_readonly_diagnostics(self) -> None:
        """Duplicate CLI launch on active port exits 0 cleanly; offline ROS2/indoor RTK emit clear hints."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(vehicle_id="clamp_car_01", simulation_mode=False)
            cfg.storage.root_dir = str(Path(tmp) / "store")
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = True
            eng = DataLoopEngine(cfg, base_dir=Path(tmp))
            # Push indoor RTK sample (lat=0, sats=0) -> rtk online, localization offline
            eng.buffers["rtk"].push(time.time(), np.zeros((10,), dtype=np.float32), summary={"lat": 0.0, "sats": 0})

            st = eng.get_dashboard_status()
            diag_texts = " | ".join(d["text"] for d in st["diagnostics"])
            self.assertIn("无卫星信号", diag_texts)

            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            port = srv.server_address[1]
            try:
                rc = cli_main(["--profile", "demo_sim", "--port", str(port)])
                self.assertEqual(rc, 0)
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

    def test_perception_workspace_discovery_and_web_api(self) -> None:
        """Auto-discovers workspaces with install/setup.bash + driver packages and exposes Web API."""
        with tempfile.TemporaryDirectory() as tmp:
            fake_ws = Path(tmp) / "Cotton_Agv"
            (fake_ws / "install" / "rslidar_sdk").mkdir(parents=True)
            (fake_ws / "install" / "livox_ros_driver2").mkdir(parents=True)
            (fake_ws / "install" / "setup.bash").write_text("# mock setup\n", encoding="utf-8")

            fake_tool_dir = fake_ws / "tools" / "agv_data_loop"
            fake_tool_dir.mkdir(parents=True)

            found = discover_perception_workspaces(fake_tool_dir)
            matching = [w for w in found if Path(w["path"]).resolve() == fake_ws.resolve()]
            self.assertEqual(len(matching), 1)
            self.assertIn("rslidar_sdk", matching[0]["packages"])
            self.assertIn("livox_ros_driver2", matching[0]["packages"])

            cfg = AppConfig(vehicle_id="clamp_car_01", simulation_mode=True)
            cfg.storage.root_dir = str(Path(tmp) / "store")
            eng = DataLoopEngine(cfg, base_dir=fake_tool_dir)
            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                req = urllib.request.Request(
                    f"{base}/api/perception/start",
                    data=b'{"workspace_dir": ""}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(res["ok"])  # Simulation mode safely refuses hardware launch

                stop_req = urllib.request.Request(f"{base}/api/perception/stop", data=b"{}", method="POST")
                with urllib.request.urlopen(stop_req, timeout=5.0) as resp:
                    stop_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(stop_res["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

    def test_relative_workspace_and_dds_asset_resolution(self) -> None:
        """Relative workspace paths resolve against tool base_dir and prefer ConfigFile DDS assets."""
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "Cotton_Agv"
            (ws / "install").mkdir(parents=True)
            (ws / "install" / "setup.bash").write_text("# mock setup\n", encoding="utf-8")
            (ws / "ConfigFile").mkdir(parents=True)
            dds_cfg = ws / "ConfigFile" / "lidar_dds_config.xml"
            dds_cfg.write_text("<CycloneDDS/>", encoding="utf-8")

            tool_dir = ws / "tools" / "agv_data_loop"
            tool_dir.mkdir(parents=True)

            cfg = AppConfig(vehicle_id="clamp_car_old_01", simulation_mode=True)
            cfg.perception_workspace_dir = "../.."
            launcher = PerceptionLauncher(cfg, tool_dir)

            resolved = launcher._effective_workspace()
            self.assertEqual(resolved, ws.resolve())
            self.assertEqual(launcher._effective_workspace("../.."), ws.resolve())
            self.assertEqual(_find_dds_asset(ws, "lidar_dds_config.xml"), dds_cfg)
            self.assertIsNone(_find_dds_asset(ws, "nonexistent_asset_12345.so"))

    def test_sqlite_migration_and_episode_label_editing(self) -> None:
        """Legacy DB migrates tags_json/operator_note columns; /labels API updates DB, metadata.json & cache."""
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "catalog.db"
            # Create a legacy catalog schema lacking tags_json and operator_note
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE episodes (
                    episode_id TEXT PRIMARY KEY,
                    vehicle_id TEXT NOT NULL,
                    profile_name TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    num_frames INTEGER NOT NULL,
                    rate_hz REAL NOT NULL,
                    local_dir TEXT NOT NULL,
                    local_deleted INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    has_takeover INTEGER NOT NULL DEFAULT 0,
                    takeover_count INTEGER NOT NULL DEFAULT 0,
                    e_stop_count INTEGER NOT NULL DEFAULT 0,
                    manual_mark_count INTEGER NOT NULL DEFAULT 0,
                    valid_status TEXT NOT NULL DEFAULT 'PENDING',
                    valid_errors_json TEXT NOT NULL DEFAULT '[]',
                    upload_status TEXT NOT NULL DEFAULT 'PENDING',
                    upload_target TEXT NOT NULL DEFAULT '',
                    upload_progress REAL NOT NULL DEFAULT 0.0,
                    uploaded_bytes INTEGER NOT NULL DEFAULT 0,
                    upload_retries INTEGER NOT NULL DEFAULT 0,
                    upload_error TEXT NOT NULL DEFAULT '',
                    uploaded_at REAL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )
            ep_id = "clamp_old_test_001"
            ep_dir = tmp_path / "episodes" / ep_id
            ep_dir.mkdir(parents=True)
            meta_file = ep_dir / "metadata.json"
            meta_file.write_text(
                json.dumps(
                    {
                        "episode_id": ep_id,
                        "context": {
                            "has_takeover": False,
                            "takeover_count": 0,
                            "e_stop_count": 1,
                            "manual_mark_count": 0,
                            "events": [
                                {"frame_idx": 0, "timestamp": 100.0, "event_type": "e_stop", "note": "emergency_stop"}
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, vehicle_id, profile_name, start_time, end_time, duration_s,
                    num_frames, rate_hz, local_dir, e_stop_count, valid_status, upload_status, created_at, updated_at
                ) VALUES (?, 'clamp_agv_old_01', 'clamp_oldcar', 100.0, 102.0, 2.0, 10, 5.0, ?, 1, 'VALID', 'PENDING', 100.0, 100.0)
                """,
                (ep_id, str(ep_dir)),
            )
            conn.execute(
                "INSERT INTO events (episode_id, frame_idx, timestamp, event_type, note) VALUES (?, 0, 100.0, 'e_stop', 'emergency_stop')",
                (ep_id,),
            )
            conn.commit()
            conn.close()

            cache_dir = tmp_path / ".upload_cache"
            cache_dir.mkdir(parents=True)
            stale_tar = cache_dir / f"{ep_id}.tar"
            stale_tar.write_bytes(b"stale-tar")

            cfg = AppConfig(vehicle_id="clamp_agv_old_01", simulation_mode=True)
            cfg.storage.root_dir = str(tmp_path)
            eng = DataLoopEngine(cfg, base_dir=tmp_path)
            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                req = urllib.request.Request(
                    f"{base}/api/episodes/{ep_id}/labels",
                    data=json.dumps(
                        {
                            "tags": ["棉包取放", "窄道测试", "棉包取放"],
                            "operator_note": "驻车测试误报清理",
                            "clear_e_stop": True,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(res["ok"])
                updated = res["episode"]
                self.assertEqual(updated["tags"], ["棉包取放", "窄道测试"])
                self.assertEqual(updated["operator_note"], "驻车测试误报清理")
                self.assertEqual(updated["e_stop_count"], 0)
                self.assertEqual(updated["events"], [])
                self.assertFalse(stale_tar.exists())

                disk_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self.assertEqual(disk_meta["tags"], ["棉包取放", "窄道测试"])
                self.assertEqual(disk_meta["operator_note"], "驻车测试误报清理")
                self.assertEqual(disk_meta["context"]["e_stop_count"], 0)
                self.assertEqual(disk_meta["context"]["events"], [])
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

    def test_force_delete_cancels_active_uploading_episode_and_fast_fail_status(self) -> None:
        """Unreachable HTTP upload fails fast; DELETE ?force=1 aborts active upload and cleans cache."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Part 1: Unreachable status probe must propagate error quickly (< 4s), not swallow into 180s retries
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            closed_port = sock.getsockname()[1]
            sock.close()

            probe_ep = tmp_path / "probe_ep"
            probe_ep.mkdir(parents=True)
            (probe_ep / "metadata.json").write_text('{"episode_id": "probe_ep"}', encoding="utf-8")
            (probe_ep / "blob.bin").write_bytes(b"A" * 65536)

            driver = HttpChunkDriver(
                base_url=f"http://127.0.0.1:{closed_port}",
                cache_dir=tmp_path / "probe_cache",
                chunk_size_mb=1,
                timeout_sec=1.5,
            )
            t0 = time.monotonic()
            with self.assertRaises((urllib.error.URLError, OSError, RuntimeError)):
                driver.upload_episode("probe_ep", probe_ep, vehicle_id="clamp_car_01")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 4.0, f"Unreachable probe stalled for {elapsed:.2f}s")

            # Part 2: Force delete during active in-flight chunk upload aborts cleanly & purges cache
            chunk_started = threading.Event()
            release_chunk = threading.Event()

            class _SlowHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    body = json.dumps({"uploaded": False, "uploaded_chunks": []}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length > 0:
                        self.rfile.read(length)
                    if self.path == "/file/upload/chunk":
                        chunk_started.set()
                        release_chunk.wait(timeout=5.0)
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            slow_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
            slow_th = threading.Thread(target=slow_srv.serve_forever, daemon=True)
            slow_th.start()
            slow_url = f"http://127.0.0.1:{slow_srv.server_address[1]}"

            storage_root = tmp_path / "store"
            ep_id = "ep_active_del"
            ep_dir = storage_root / "episodes" / ep_id
            ep_dir.mkdir(parents=True)
            (ep_dir / "metadata.json").write_text(f'{{"episode_id": "{ep_id}"}}', encoding="utf-8")
            (ep_dir / "payload.bin").write_bytes(b"Z" * 131072)

            cfg = AppConfig(vehicle_id="clamp_car_01", simulation_mode=False)
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = False
            cfg.cameras = []
            cfg.lidars = []
            cfg.storage.root_dir = str(storage_root)
            cfg.upload.auto_upload = True
            cfg.upload.target_url = slow_url
            cfg.upload.timeout_sec = 5.0

            eng = DataLoopEngine(cfg, base_dir=tmp_path)
            eng.store.register_episode(
                {
                    "episode_id": ep_id,
                    "vehicle_id": "clamp_car_01",
                    "profile_name": "unit_test",
                    "start_time": time.time(),
                    "end_time": time.time() + 1.0,
                    "duration_s": 1.0,
                    "num_frames": 10,
                    "rate_hz": 10.0,
                    "local_dir": str(ep_dir),
                    "size_bytes": 131072,
                    "valid_status": "VALID",
                    "upload_status": "PENDING",
                }
            )
            eng.start()
            api_srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            api_th = threading.Thread(target=api_srv.serve_forever, daemon=True)
            api_th.start()
            base = f"http://127.0.0.1:{api_srv.server_address[1]}"

            try:
                self.assertTrue(chunk_started.wait(timeout=5.0), "Upload did not enter active chunk upload")

                # Confirm episode is currently UPLOADING
                with urllib.request.urlopen(f"{base}/api/episodes/{ep_id}", timeout=5.0) as r:
                    cur_ep = json.loads(r.read().decode("utf-8"))
                self.assertEqual(cur_ep["upload_status"], "UPLOADING")

                # Non-force DELETE still returns 409 Conflict
                req_no_force = urllib.request.Request(f"{base}/api/episodes/{ep_id}", method="DELETE")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_no_force, timeout=5.0)
                self.assertEqual(ctx.exception.code, 409)

                # Force DELETE succeeds immediately and clears local files
                req_force = urllib.request.Request(
                    f"{base}/api/episodes/{ep_id}?force=1", method="DELETE"
                )
                with urllib.request.urlopen(req_force, timeout=5.0) as r_del:
                    del_res = json.loads(r_del.read().decode("utf-8"))
                self.assertTrue(del_res["ok"])
                self.assertFalse(ep_dir.exists())

                # Unblock worker socket and wait for clean unwind
                release_chunk.set()
                deadline = time.monotonic() + 5.0
                while eng.upload_manager.active_episode_id is not None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertIsNone(eng.upload_manager.active_episode_id)

                # Deleted episode stays absent (not resurrected as FAILED/UPLOADED) and cache is cleaned
                with self.assertRaises(urllib.error.HTTPError) as ctx_gone:
                    urllib.request.urlopen(f"{base}/api/episodes/{ep_id}", timeout=5.0)
                self.assertEqual(ctx_gone.exception.code, 404)
                cache_dir = storage_root / ".upload_cache"
                for ext in (".tar", ".sha256", ".tar.tmp"):
                    self.assertFalse((cache_dir / f"{ep_id}{ext}").exists())
            finally:
                release_chunk.set()
                api_srv.shutdown()
                api_srv.server_close()
                eng.stop()
                slow_srv.shutdown()
                slow_srv.server_close()

    def test_low_overhead_can_filters_idle_throttle_and_on_demand_ros2(self) -> None:
        """Performance fixes: kernel CAN filters, idle CAN throttling, on-demand ROS2, and preview.jpg."""
        # 1. CAN kernel filter generation + idle throttling vs full-rate recording
        c_buf = SensorRingBuffer("chassis", "can_chassis", maxlen=200)
        a_buf = SensorRingBuffer("arm", "can_arm", maxlen=200)
        chassis_col = ChassisCanCollector(CanChassisConfig(protocol="jiabao_new"), c_buf, a_buf, enable_socket=False)
        self.assertEqual(
            chassis_col.expected_can_ids(),
            [0x201, 0x202, 0x203, 0x204, 0x215, 0x210, 0x220, 0x230, 0x240],
        )
        filt = build_can_raw_filters(chassis_col.expected_can_ids())
        self.assertEqual(len(filt), 9 * 8)

        chassis_col_old = ChassisCanCollector(
            CanChassisConfig(protocol="jiabao_old"), c_buf, a_buf, enable_socket=False
        )
        self.assertEqual(
            chassis_col_old.expected_can_ids(),
            [0x201, 0x202, 0x203, 0x204, 0x206, 0x209, 0x210, 0x220, 0x221],
        )

        frames = encode_jiabao_frames(protocol="jiabao_new")
        chassis_col.set_recording_active(False)
        t0 = 1000.0
        for i in range(20):
            # 100Hz chassis frames -> idle mode throttles pushes to <= 10Hz
            chassis_col.process_can_frame(0x201, frames[0][1], t0 + i * 0.01)
        idle_count = c_buf.latest_seq()
        self.assertLessEqual(idle_count, 3)

        chassis_col.set_recording_active(True)
        for i in range(10):
            chassis_col.process_can_frame(0x201, frames[0][1], t0 + 1.0 + i * 0.01)
        self.assertEqual(c_buf.latest_seq() - idle_count, 10)

        # 2. On-demand ROS2 subscription state machine (zero heavy topics when idle)
        cams = [CameraSpec(name="front_cam", source="ros2"), CameraSpec(name="left_cam", source="ros2")]
        lids = [LidarSpec(name="main_lidar", source="ros2")]
        cam_bufs = {c.name: SensorRingBuffer(c.name, "camera", maxlen=12) for c in cams}
        lid_bufs = {l.name: SensorRingBuffer(l.name, "lidar", maxlen=12) for l in lids}
        bridge = Ros2StdBridgeCollector("rmw_cyclonedds_cpp", cams, lids, cam_bufs, lid_bufs, on_demand=True)

        want_cams, want_lids = bridge.desired_active_sensors()
        self.assertEqual(want_cams, set())
        self.assertEqual(want_lids, set())

        bridge.request_preview("front_cam", ttl_s=2.0)
        want_cams, want_lids = bridge.desired_active_sensors()
        self.assertEqual(want_cams, {"front_cam"})
        self.assertEqual(want_lids, set())

        bridge.set_recording_active(True, wait_sync_s=0.0)
        want_cams, want_lids = bridge.desired_active_sensors()
        self.assertEqual(want_cams, {"front_cam", "left_cam"})
        self.assertEqual(want_lids, {"main_lidar"})

        bridge.set_recording_active(False, wait_sync_s=0.0)
        want_cams, want_lids = bridge.desired_active_sensors(now_mono=time.monotonic() + 10.0)
        self.assertEqual(want_cams, set())
        self.assertEqual(want_lids, set())

        # 3. Preview JPEG endpoint returns valid JPEG or PNG bytes
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(vehicle_id="clamp_car_01", simulation_mode=False)
            cfg.can_chassis.enabled = False
            cfg.can_ins.enabled = False
            cfg.cameras = [CameraSpec(name="front_cam", source="ros2", width=64, height=48)]
            cfg.lidars = []
            cfg.storage.root_dir = str(Path(tmp) / "store")
            eng = DataLoopEngine(cfg, base_dir=Path(tmp))
            eng.camera_buffers["front_cam"].push(
                time.time(), np.full((48, 64, 3), 120, dtype=np.uint8)
            )
            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                with urllib.request.urlopen(f"{base}/api/cameras/front_cam/preview.jpg", timeout=5.0) as r:
                    blob = r.read()
                    self.assertTrue(blob.startswith(b"\xff\xd8") or blob.startswith(b"\x89PNG"))
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

    def test_standalone_bundle_assets_can_channels_and_driver_ws_priority(self) -> None:
        """Standalone package keeps storage in-tree, resolves bundled DBC/DDS/driver_ws, and exposes CAN APIs."""
        proj_root = find_project_root().resolve()

        # 1. Both vehicle profiles keep storage_root inside standalone directory & enable auto_bringup_sensors
        cfg_new = load_config("clamp_newcar", apply_runtime_overrides=False)
        cfg_old = load_config("clamp_oldcar", apply_runtime_overrides=False)
        self.assertEqual(cfg_new.storage.resolved_root(proj_root), (proj_root / "data_store").resolve())
        self.assertEqual(cfg_old.storage.resolved_root(proj_root), (proj_root / "data_store").resolve())
        self.assertTrue(cfg_new.auto_bringup_sensors)
        self.assertTrue(cfg_old.auto_bringup_sensors)

        # 2. Required CAN channels & bitrates match NewCar vs OldCar hardware specs
        new_cans = required_can_channels(cfg_new)
        old_cans = required_can_channels(cfg_old)
        self.assertEqual(
            [(c["channel"], c["bitrate"]) for c in new_cans],
            [("can1", 500000), ("can2", 250000)],
        )
        self.assertEqual(
            [(c["channel"], c["bitrate"]) for c in old_cans],
            [("can0", 500000), ("can1", 250000)],
        )

        # 3. Bundled DBC & DDS assets resolve from configs/dbc and configs/dds
        dbc_file = resolve_dbc_path("HuaCe_620.dbc", base_dir=proj_root)
        self.assertTrue(dbc_file.is_file())
        rules = DbcRuleSet.from_file(dbc_file)
        self.assertGreater(len(rules.messages), 0)

        dds_xml = _find_dds_asset(proj_root / "driver_ws", "lidar_dds_config.xml", base_dir=proj_root)
        self.assertIsNotNone(dds_xml)
        self.assertEqual(dds_xml.resolve(), (proj_root / "configs" / "dds" / "lidar_dds_config.xml").resolve())
        self.assertTrue((proj_root / "configs" / "dds" / "socket_hook.c").is_file())
        self.assertTrue((proj_root / "driver_ws" / "src" / "rslidar_sdk" / "package.xml").is_file())
        self.assertTrue((proj_root / "driver_ws" / "src" / "livox_ros_driver2" / "launch" / "two_mid_launch.py").is_file())
        self.assertTrue((proj_root / "driver_ws" / "src" / "camera_dev" / "config" / "camera_dev_params_oldcar_3cam.yaml").is_file())

        # 4. Bundled driver_ws takes priority over parent fallback, and oldcar camera config auto-selects
        with tempfile.TemporaryDirectory() as tmp:
            parent_ws = Path(tmp) / "ParentRepo"
            (parent_ws / "install" / "rslidar_sdk").mkdir(parents=True)
            (parent_ws / "install" / "setup.bash").write_text("# parent\n", encoding="utf-8")

            standalone_dir = parent_ws / "tools" / "agv_data_loop"
            bundled_ws = standalone_dir / "driver_ws"
            oldcar_cam_cfg = (
                bundled_ws
                / "install"
                / "camera_dev"
                / "share"
                / "camera_dev"
                / "config"
                / "camera_dev_params_oldcar_3cam.yaml"
            )
            oldcar_cam_cfg.parent.mkdir(parents=True)
            oldcar_cam_cfg.write_text("algorothm_hz: 10\n", encoding="utf-8")
            (bundled_ws / "install" / "rslidar_sdk").mkdir(parents=True)
            (bundled_ws / "install" / "setup.bash").write_text("# bundled\n", encoding="utf-8")

            discovered = discover_perception_workspaces(standalone_dir)
            self.assertGreaterEqual(len(discovered), 2)
            self.assertEqual(Path(discovered[0]["path"]).resolve(), bundled_ws.resolve())
            self.assertTrue(discovered[0]["bundled"])

            cmd_new = _select_camera_launch_cmd(cfg_new, bundled_ws / "install")
            cmd_old = _select_camera_launch_cmd(cfg_old, bundled_ws / "install")
            self.assertEqual(cmd_new, "ros2 launch camera_dev camera_node.launch.py")
            self.assertIn("camera_dev_params_oldcar_3cam.yaml", cmd_old)

            # 5. Verify /api/can/status and /api/can/up endpoints
            cfg_sim = AppConfig(vehicle_id="clamp_car_01", simulation_mode=True)
            cfg_sim.storage.root_dir = str(Path(tmp) / "store")
            eng = DataLoopEngine(cfg_sim, base_dir=standalone_dir)
            srv = AgvLoopHttpServer(("127.0.0.1", 0), eng)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            try:
                with urllib.request.urlopen(f"{base}/api/can/status", timeout=5.0) as r_st:
                    can_st = json.loads(r_st.read().decode("utf-8"))
                self.assertIn("interfaces", can_st)

                req_up = urllib.request.Request(f"{base}/api/can/up", data=b"{}", method="POST")
                with urllib.request.urlopen(req_up, timeout=5.0) as r_up:
                    up_res = json.loads(r_up.read().decode("utf-8"))
                self.assertFalse(up_res["ok"])

                req_ready = urllib.request.Request(
                    f"{base}/api/system/ensure_ready",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_ready, timeout=5.0) as r_rdy:
                    rdy_res = json.loads(r_rdy.read().decode("utf-8"))
                self.assertTrue(rdy_res["ok"])

                with urllib.request.urlopen(f"{base}/", timeout=5.0) as r_html:
                    html = r_html.read().decode("utf-8")
                self.assertIn("operatorView", html)
                self.assertIn("engineerView", html)
                self.assertIn("开始采集", html)
                self.assertIn("建图采集", html)
            finally:
                srv.shutdown()
                srv.server_close()
                eng.stop()

            # 6. Verify default float16 vs one-click float32 mapping mode toggle & mid-record lock
            cfg_dt = load_config("demo_sim", apply_runtime_overrides=False)
            self.assertEqual(cfg_dt.alignment.lidar_dtype, "float16")
            cfg_dt.storage.root_dir = str(Path(tmp) / "store_dtype")
            cfg_dt.upload.auto_upload = False
            cfg_dt.alignment.rate_hz = 10.0
            cfg_dt.alignment.video_backend = "builtin_mp4"

            eng_dt = DataLoopEngine(cfg_dt, base_dir=standalone_dir)
            eng_dt.start()
            srv_dt = AgvLoopHttpServer(("127.0.0.1", 0), eng_dt)
            th_dt = threading.Thread(target=srv_dt.serve_forever, daemon=True)
            th_dt.start()
            base_dt = f"http://127.0.0.1:{srv_dt.server_address[1]}"
            try:
                # Wait for sim lidar buffer
                deadline = time.time() + 4.0
                while time.time() < deadline:
                    if eng_dt.lidar_buffers["main_lidar"].latest_sample() is not None:
                        break
                    time.sleep(0.05)

                # Record default episode -> must be float16
                eng_dt.start_recording(note="default_f16")
                # Attempting to switch lidar_dtype while recording must return 409 Conflict
                req_conflict = urllib.request.Request(
                    f"{base_dt}/api/system/lidar_dtype",
                    data=b'{"mapping_mode": true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_409:
                    urllib.request.urlopen(req_conflict, timeout=5.0)
                self.assertEqual(ctx_409.exception.code, 409)

                time.sleep(0.35)
                ep16 = eng_dt.stop_recording(wait=True)["episode"]
                self.assertIsNotNone(ep16)
                self.assertEqual(ep16["valid_status"], "VALID", msg=str(ep16["valid_errors"]))
                z16 = Path(ep16["local_dir"]) / "data.zarr" / "lidars" / "main_lidar" / "lidar_data"
                z16_meta = json.loads((z16 / ".zarray").read_text(encoding="utf-8"))
                self.assertEqual(z16_meta["dtype"], "<f2")

                # Switch to mapping_mode (float32) via API
                req_map = urllib.request.Request(
                    f"{base_dt}/api/system/lidar_dtype",
                    data=b'{"mapping_mode": true}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_map, timeout=5.0) as r_map:
                    res_map = json.loads(r_map.read().decode("utf-8"))
                self.assertTrue(res_map["ok"])
                self.assertEqual(res_map["lidar_dtype"], "float32")
                self.assertTrue(res_map["mapping_mode"])

                eng_dt.start_recording(note="mapping_f32", tags="建图采集")
                time.sleep(0.35)
                ep32 = eng_dt.stop_recording(wait=True)["episode"]
                self.assertIsNotNone(ep32)
                self.assertEqual(ep32["valid_status"], "VALID", msg=str(ep32["valid_errors"]))
                z32 = Path(ep32["local_dir"]) / "data.zarr" / "lidars" / "main_lidar" / "lidar_data"
                z32_meta = json.loads((z32 / ".zarray").read_text(encoding="utf-8"))
                self.assertEqual(z32_meta["dtype"], "<f4")
                self.assertIn("建图采集", ep32["tags"])
            finally:
                srv_dt.shutdown()
                srv_dt.server_close()
                eng_dt.stop()

            # 7. Verify indoor cotton warehouse readiness (imu+rtk online, localization offline -> ready!)
            cfg_indoor = AppConfig(vehicle_id="clamp_car_indoor", simulation_mode=False)
            cfg_indoor.can_chassis.enabled = True
            cfg_indoor.can_ins.enabled = True
            cfg_indoor.cameras = []
            cfg_indoor.lidars = []
            cfg_indoor.storage.root_dir = str(Path(tmp) / "store_indoor")
            eng_in = DataLoopEngine(cfg_indoor, base_dir=standalone_dir)
            now_ts = time.time()
            eng_in.buffers["chassis"].push(now_ts, {"vector": np.zeros(5, dtype=np.float32), "context": {}})
            eng_in.buffers["arm"].push(now_ts, np.zeros(6, dtype=np.float32))
            eng_in.buffers["imu"].push(now_ts, np.zeros(10, dtype=np.float32))
            eng_in.buffers["rtk"].push(now_ts, np.zeros(10, dtype=np.float32), summary={"lat": 0.0, "sats": 0})
            try:
                st_in = eng_in.get_dashboard_status()
                self.assertEqual(st_in["readiness"]["state"], "ready")
                self.assertTrue(st_in["readiness"]["all_ready"])
                ins_grp = [g for g in st_in["readiness"]["groups"] if g["key"] == "ins"][0]
                self.assertEqual(ins_grp["detail"], "正常(室内)")
            finally:
                eng_in.stop()


if __name__ == "__main__":
    unittest.main()
