from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.collectors.ros2_std_bridge import decode_pointcloud2_xyzi, decode_ros_image_msg
from agv_data_loop.config import AppConfig, CameraSpec, LidarSpec, load_config
from agv_data_loop.core.aligner import AlignedFrame, AlignedSensorValue
from agv_data_loop.core.episode_manager import ActiveEpisodeRecorder
from agv_data_loop.core.ring_buffer import SensorRingBuffer
from agv_data_loop.core.validator import validate_episode
from agv_data_loop.core.video_writer import inspect_image_sequence, inspect_mp4_container
from agv_data_loop.core.zarr_writer import read_zarr_array


class TestEpisodeZarrAndVideo(unittest.TestCase):
    def test_multibatch_episode_skip_frames_faststart_and_validation(self) -> None:
        cfg = AppConfig(vehicle_id="clamp_test_01", profile_name="unit_test")
        cfg.cameras = [
            CameraSpec(name="front_cam", width=64, height=48, fps=5),
            CameraSpec(name="left_cam", width=64, height=48, fps=5),
        ]
        cfg.lidars = [LidarSpec(name="main_lidar", max_points=500)]
        cfg.alignment.rate_hz = 5.0
        cfg.alignment.flush_every_frames = 4  # Force multiple micro-batch flushes across 11 frames
        cfg.alignment.takeover_window_seconds = 0.6
        cfg.alignment.video_backend = "builtin_mp4"

        with tempfile.TemporaryDirectory() as tmp:
            episodes_root = Path(tmp) / "episodes"
            rec = ActiveEpisodeRecorder(cfg, episodes_root, operator_note="unit_run")

            stats = {
                "front_cam": {"new": 0, "hold": 0, "skip": 0},
                "left_cam": {"new": 0, "hold": 0, "skip": 0},
                "main_lidar": {"new": 0, "hold": 0, "skip": 0},
                "chassis": {"new": 0, "hold": 0, "skip": 0},
                "arm": {"new": 0, "hold": 0, "skip": 0},
                "imu": {"new": 0, "hold": 0, "skip": 0},
                "rtk": {"new": 0, "hold": 0, "skip": 0},
                "localization": {"new": 0, "hold": 0, "skip": 0},
            }

            t0 = 1731741000.0
            total_frames = 11
            for k in range(total_frames):
                ts = t0 + k * 0.2
                rgb_front = np.full((48, 64, 3), fill_value=(k * 20) % 255, dtype=np.uint8)
                # Intentionally simulate first 3 frames missing ("skip") on left_cam!
                if k < 3:
                    left_val = AlignedSensorValue("skip", 0.0, 0.0, None)
                    stats["left_cam"]["skip"] += 1
                else:
                    left_val = AlignedSensorValue(
                        "new", ts, 0.0, np.full((48, 64, 3), 128, dtype=np.uint8)
                    )
                    stats["left_cam"]["new"] += 1

                pts = np.full((10 + k, 4), float(k), dtype=np.float32)
                frame = AlignedFrame(
                    slot_time=ts,
                    anchor_source="front_cam",
                    sensors={
                        "front_cam": AlignedSensorValue("new", ts, 0.0, rgb_front),
                        "left_cam": left_val,
                        "main_lidar": AlignedSensorValue("new", ts, 0.0, pts),
                        "chassis": AlignedSensorValue(
                            "new",
                            ts,
                            0.0,
                            {
                                "vector": np.array([1.0, 1.2, 0.0, 0.0, 1.0], dtype=np.float32),
                                "context": {"drive_mode": 0 if k >= 6 else 1, "e_stop": 0, "fault": 0},
                            },
                        ),
                        "arm": AlignedSensorValue("new", ts, 0.0, np.ones((6,), dtype=np.float32)),
                        "imu": AlignedSensorValue("new", ts, 0.0, np.zeros((10,), dtype=np.float32)),
                        "rtk": AlignedSensorValue("new", ts, 0.0, np.zeros((10,), dtype=np.float32)),
                        "localization": AlignedSensorValue("new", ts, 0.0, np.zeros((5,), dtype=np.float32)),
                    },
                )
                for key in ("front_cam", "main_lidar", "chassis", "arm", "imu", "rtk", "localization"):
                    stats[key]["new"] += 1
                rec.record_aligned_frame(frame)

            res = rec.finalize(stats)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["valid_status"], "VALID", msg=str(res["valid_errors"]))
            self.assertEqual(res["num_frames"], total_frames)
            self.assertTrue(res["has_takeover"])

            ep_dir = Path(res["local_dir"])
            report = validate_episode(ep_dir)
            self.assertTrue(report.valid, msg=str(report.errors))

            # Every camera video must strictly match T=11 frames and have moov before mdat
            for cam_name in ("front_cam", "left_cam"):
                info = inspect_mp4_container(ep_dir / "videos" / f"{cam_name}.mp4")
                self.assertTrue(info["valid"])
                self.assertTrue(info["faststart"])
                self.assertEqual(info["num_frames"], total_frames)

            # Verify Zarr CSR lidar array & timestamps
            zdir = ep_dir / "data.zarr"
            ts_arr = read_zarr_array(zdir / "timestamps")
            self.assertEqual(ts_arr.shape, (total_frames,))
            self.assertTrue(np.all(np.diff(ts_arr) > 0))

            llen = read_zarr_array(zdir / "lidars" / "main_lidar" / "lidar_len")
            ldata = read_zarr_array(zdir / "lidars" / "main_lidar" / "lidar_data")
            self.assertEqual(llen.tolist(), [10 + k for k in range(total_frames)])
            self.assertEqual(ldata.shape, (sum(10 + k for k in range(total_frames)), 4))

            # Verify read_episode_demo.py CLI works cleanly on the generated episode
            demo_script = Path(__file__).resolve().parent.parent / "scripts" / "read_episode_demo.py"
            proc = subprocess.run(
                [sys.executable, str(demo_script), str(ep_dir), "--frame", "5"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('"valid": true', proc.stdout)

    def test_raw_streams_high_rate_capture_and_split_continuity(self) -> None:
        """Dual-layer Zarr captures native 100Hz/150Hz streams without dropping or duplicating across splits."""
        cfg = AppConfig(vehicle_id="clamp_raw_01", profile_name="unit_test")
        cfg.cameras = [CameraSpec(name="front_cam", width=64, height=48, fps=10)]
        cfg.lidars = [LidarSpec(name="main_lidar", max_points=256)]
        cfg.alignment.rate_hz = 10.0
        cfg.alignment.flush_every_frames = 4
        cfg.alignment.video_backend = "builtin_mp4"

        bufs = {
            "chassis": SensorRingBuffer("chassis", "can_chassis", maxlen=200),
            "arm": SensorRingBuffer("arm", "can_arm", maxlen=200),
            "imu": SensorRingBuffer("imu", "can_imu", maxlen=200),
            "rtk": SensorRingBuffer("rtk", "can_rtk", maxlen=200),
            "localization": SensorRingBuffer("localization", "can_localization", maxlen=200),
        }

        with tempfile.TemporaryDirectory() as tmp:
            episodes_root = Path(tmp) / "episodes"
            # Pre-recording sample should NOT be included in ep1
            bufs["chassis"].push(99.9, {"vector": np.zeros((5,), dtype=np.float32), "context": {"drive_mode": 0, "e_stop": 1, "fault": 0}})

            rec1 = ActiveEpisodeRecorder(cfg, episodes_root, state_buffers=bufs)
            stats = {
                s: {"new": 0, "hold": 0, "skip": 0}
                for s in ("front_cam", "main_lidar", "chassis", "arm", "imu", "rtk", "localization")
            }

            t0 = 1731742000.0
            for k in range(3):
                # Push 4 high-rate samples per 10Hz aligned frame (12 samples total in ep1)
                for j in range(4):
                    ts_raw = t0 + k * 0.1 + j * 0.025
                    c_val = float(k * 10 + j)
                    bufs["chassis"].push(
                        ts_raw,
                        {
                            "vector": np.array([c_val, 1.0, 0.0, 0.0, 1.0], dtype=np.float32),
                            "context": {"drive_mode": 1, "e_stop": 0, "fault": 0},
                        },
                    )
                    bufs["arm"].push(ts_raw, np.full((6,), c_val, dtype=np.float32))
                    bufs["imu"].push(ts_raw, np.full((10,), c_val, dtype=np.float32))
                    bufs["rtk"].push(ts_raw, np.full((10,), c_val, dtype=np.float32))

                ts = t0 + k * 0.1
                frame = AlignedFrame(
                    slot_time=ts,
                    anchor_source="front_cam",
                    sensors={
                        "front_cam": AlignedSensorValue("new", ts, 0.0, np.zeros((48, 64, 3), dtype=np.uint8)),
                        "main_lidar": AlignedSensorValue("new", ts, 0.0, np.ones((8, 4), dtype=np.float32)),
                        "chassis": AlignedSensorValue(
                            "new",
                            ts,
                            0.0,
                            {"vector": np.ones((5,), dtype=np.float32), "context": {"drive_mode": 1, "e_stop": 0, "fault": 0}},
                        ),
                        "arm": AlignedSensorValue("new", ts, 0.0, np.ones((6,), dtype=np.float32)),
                        "imu": AlignedSensorValue("new", ts, 0.0, np.ones((10,), dtype=np.float32)),
                        "rtk": AlignedSensorValue("new", ts, 0.0, np.ones((10,), dtype=np.float32)),
                        "localization": AlignedSensorValue("skip", 0.0, 0.0, None),
                    },
                )
                for key in ("front_cam", "main_lidar", "chassis", "arm", "imu", "rtk"):
                    stats[key]["new"] += 1
                stats["localization"]["skip"] += 1
                rec1.record_aligned_frame(frame)

            # Simulate seamless split handoff to rec2 with trailing samples
            rec1.drain_raw_streams(detach_buffers=True)
            handoff_cursors = dict(rec1._raw_cursors)
            res1 = rec1.finalize(stats)
            self.assertIsNotNone(res1)
            assert res1 is not None
            self.assertEqual(res1["valid_status"], "VALID", msg=str(res1["valid_errors"]))
            ep1_dir = Path(res1["local_dir"])
            z1 = ep1_dir / "data.zarr"
            self.assertEqual(read_zarr_array(z1 / "raw_streams" / "chassis" / "data").shape, (12, 5))
            self.assertEqual(read_zarr_array(z1 / "raw_streams" / "chassis" / "context").shape, (12, 3))
            self.assertEqual(read_zarr_array(z1 / "raw_streams" / "imu" / "data").shape, (12, 10))
            # Localization never received samples -> valid (0,) / (0, 5) arrays
            self.assertEqual(read_zarr_array(z1 / "raw_streams" / "localization" / "timestamps").shape, (0,))
            self.assertEqual(read_zarr_array(z1 / "raw_streams" / "localization" / "data").shape, (0, 5))

            # Second episode continues from exact split cursor without losing or repeating samples
            rec2 = ActiveEpisodeRecorder(
                cfg, episodes_root, state_buffers=bufs, initial_raw_cursors=handoff_cursors
            )
            bufs["chassis"].push(
                t0 + 0.5,
                {"vector": np.array([99.0, 2.0, 0.0, 0.0, 1.0], dtype=np.float32), "context": {"drive_mode": 0, "e_stop": 0, "fault": 0}},
            )
            stats2 = {s: {"new": 1, "hold": 0, "skip": 0} for s in stats}
            rec2.record_aligned_frame(
                AlignedFrame(
                    slot_time=t0 + 0.5,
                    anchor_source="front_cam",
                    sensors={
                        "front_cam": AlignedSensorValue("new", t0 + 0.5, 0.0, np.zeros((48, 64, 3), dtype=np.uint8)),
                        "main_lidar": AlignedSensorValue("new", t0 + 0.5, 0.0, np.ones((8, 4), dtype=np.float32)),
                        "chassis": AlignedSensorValue("new", t0 + 0.5, 0.0, np.ones((5,), dtype=np.float32)),
                        "arm": AlignedSensorValue("skip", 0.0, 0.0, None),
                        "imu": AlignedSensorValue("skip", 0.0, 0.0, None),
                        "rtk": AlignedSensorValue("skip", 0.0, 0.0, None),
                        "localization": AlignedSensorValue("skip", 0.0, 0.0, None),
                    },
                )
            )
            res2 = rec2.finalize(stats2)
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertEqual(res2["valid_status"], "VALID", msg=str(res2["valid_errors"]))
            c2 = read_zarr_array(Path(res2["local_dir"]) / "data.zarr" / "raw_streams" / "chassis" / "data")
            self.assertEqual(c2.shape, (1, 5))
            self.assertAlmostEqual(float(c2[0, 0]), 99.0, places=4)

    def test_raw_bmp_image_sequence_lossless_native_res_and_validation(self) -> None:
        """Default raw_bmp writes bit-exact uncompressed BMPs at native resolution with T-frame lockstep."""
        import struct

        cfg = AppConfig(vehicle_id="clamp_rawimg_01", profile_name="unit_test")
        # Deliberately set spec dims (64x48) different from incoming native frame (65x37, odd width tests 4B row padding)
        cfg.cameras = [
            CameraSpec(name="front_cam", width=64, height=48, fps=10),
            CameraSpec(name="left_cam", width=64, height=48, fps=10),
        ]
        cfg.lidars = [LidarSpec(name="main_lidar", max_points=0)]
        cfg.alignment.rate_hz = 10.0
        cfg.alignment.flush_every_frames = 4
        self.assertEqual(cfg.alignment.video_backend, "raw_bmp")

        rng = np.random.default_rng(12345)
        expected_frames = [rng.integers(0, 256, size=(37, 65, 3), dtype=np.uint8) for _ in range(5)]

        with tempfile.TemporaryDirectory() as tmp:
            episodes_root = Path(tmp) / "episodes"
            rec = ActiveEpisodeRecorder(cfg, episodes_root, operator_note="raw_bmp_run")
            stats = {
                s: {"new": 0, "hold": 0, "skip": 0}
                for s in ("front_cam", "left_cam", "main_lidar", "chassis", "arm", "imu", "rtk", "localization")
            }

            t0 = 1731743000.0
            for k, rgb in enumerate(expected_frames):
                ts = t0 + k * 0.1
                if k == 0:
                    left_val = AlignedSensorValue("skip", 0.0, 0.0, None)
                    stats["left_cam"]["skip"] += 1
                else:
                    left_val = AlignedSensorValue("new", ts, 0.0, rgb)
                    stats["left_cam"]["new"] += 1
                frame = AlignedFrame(
                    slot_time=ts,
                    anchor_source="front_cam",
                    sensors={
                        "front_cam": AlignedSensorValue("new", ts, 0.0, rgb),
                        "left_cam": left_val,
                        "main_lidar": AlignedSensorValue("new", ts, 0.0, np.ones((12, 4), dtype=np.float32)),
                        "chassis": AlignedSensorValue("new", ts, 0.0, np.zeros((5,), dtype=np.float32)),
                        "arm": AlignedSensorValue("new", ts, 0.0, np.zeros((6,), dtype=np.float32)),
                        "imu": AlignedSensorValue("new", ts, 0.0, np.zeros((10,), dtype=np.float32)),
                        "rtk": AlignedSensorValue("new", ts, 0.0, np.zeros((10,), dtype=np.float32)),
                        "localization": AlignedSensorValue("new", ts, 0.0, np.zeros((5,), dtype=np.float32)),
                    },
                )
                for key in ("front_cam", "main_lidar", "chassis", "arm", "imu", "rtk", "localization"):
                    stats[key]["new"] += 1
                rec.record_aligned_frame(frame)

            res = rec.finalize(stats)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["valid_status"], "VALID", msg=str(res["valid_errors"]))

            ep_dir = Path(res["local_dir"])
            self.assertFalse((ep_dir / "videos").exists())

            for cam_name in ("front_cam", "left_cam"):
                seq_dir = ep_dir / "images" / cam_name
                info = inspect_image_sequence(seq_dir, image_format="bmp")
                self.assertTrue(info["valid"], msg=str(info))
                self.assertEqual(info["num_frames"], 5)
                self.assertEqual(info["width"], 65)
                self.assertEqual(info["height"], 37)

            # Bit-exact pixel check directly from BMP binary (no OpenCV dependency required)
            bmp_bytes = (ep_dir / "images" / "front_cam" / "frame_000002.bmp").read_bytes()
            self.assertEqual(bmp_bytes[:2], b"BM")
            pixel_off = struct.unpack_from("<I", bmp_bytes, 10)[0]
            w, h = struct.unpack_from("<ii", bmp_bytes, 18)
            self.assertEqual((w, abs(h)), (65, 37))
            row_stride = (w * 3 + 3) & ~3
            raw = np.frombuffer(bmp_bytes[pixel_off : pixel_off + abs(h) * row_stride], dtype=np.uint8)
            bgr = raw.reshape(abs(h), row_stride)[:, : w * 3].reshape(abs(h), w, 3)
            decoded_rgb = (bgr[::-1, :, ::-1] if h > 0 else bgr[:, :, ::-1])
            self.assertTrue(np.array_equal(decoded_rgb, expected_frames[2]))

            # Verify read_episode_demo.py supports raw image sequence episodes
            demo_script = Path(__file__).resolve().parent.parent / "scripts" / "read_episode_demo.py"
            proc = subprocess.run(
                [sys.executable, str(demo_script), str(ep_dir), "--frame", "2"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn('"valid": true', proc.stdout)

            # Deleting one frame must fail validation
            (ep_dir / "images" / "front_cam" / "frame_000003.bmp").unlink()
            bad_report = validate_episode(ep_dir)
            self.assertFalse(bad_report.valid)

    def test_pointcloud2_no_truncation_and_native_ros_image_decode(self) -> None:
        """PointCloud2 retains all finite points (>32768) with zero truncation; Image decode preserves native size."""

        class _Field:
            def __init__(self, name: str, offset: int, datatype: int = 7) -> None:
                self.name = name
                self.offset = offset
                self.datatype = datatype

        class _FakePC2:
            def __init__(self, pts: np.ndarray) -> None:
                self.width = int(pts.shape[0])
                self.height = 1
                self.point_step = 16
                self.is_bigendian = False
                self.fields = [_Field("x", 0), _Field("y", 4), _Field("z", 8), _Field("intensity", 12)]
                self.data = np.ascontiguousarray(pts, dtype="<f4").tobytes()

        n_valid = 50000
        n_nan = 2000
        pts = np.zeros((n_valid + n_nan, 4), dtype=np.float32)
        pts[:n_valid, 0] = np.arange(n_valid, dtype=np.float32) * 0.001
        pts[:n_valid, 1] = -1.5
        pts[:n_valid, 2] = 2.0
        pts[:n_valid, 3] = 42.0
        pts[n_valid:, 0] = np.nan

        msg = _FakePC2(pts)
        # Even if a legacy caller passes max_points=32768, truncation must NOT happen
        out = decode_pointcloud2_xyzi(msg, max_points=32768)
        self.assertEqual(out.shape, (n_valid, 4))
        self.assertAlmostEqual(float(out[-1, 0]), (n_valid - 1) * 0.001, places=3)

        class _FakeImage:
            def __init__(self, bgr: np.ndarray) -> None:
                self.height, self.width = bgr.shape[:2]
                self.step = self.width * 3
                self.encoding = "bgr8"
                self.data = np.ascontiguousarray(bgr, dtype=np.uint8).tobytes()

        rng = np.random.default_rng(7)
        bgr_native = rng.integers(0, 256, size=(90, 160, 3), dtype=np.uint8)
        img_msg = _FakeImage(bgr_native)
        native_rgb = decode_ros_image_msg(img_msg, 0, 0)
        self.assertEqual(native_rgb.shape, (90, 160, 3))
        self.assertTrue(np.array_equal(native_rgb, bgr_native[:, :, ::-1]))

        preview_rgb = decode_ros_image_msg(img_msg, 320, 180)
        self.assertEqual(preview_rgb.shape, (180, 320, 3))

        for prof in ("clamp_oldcar", "clamp_newcar", "demo_sim"):
            pcfg = load_config(prof, apply_runtime_overrides=False)
            self.assertEqual(pcfg.alignment.video_backend, "raw_bmp")
            for lid in pcfg.lidars:
                self.assertEqual(lid.max_points, 0)
            if prof in ("clamp_oldcar", "clamp_newcar"):
                front_lids = [lid for lid in pcfg.lidars if lid.name == "front_lidar"]
                self.assertEqual(len(front_lids), 1)
                self.assertTrue(front_lids[0].enabled)
                self.assertEqual(front_lids[0].topic, "/front_points")


if __name__ == "__main__":
    unittest.main()
