from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.core.aligner import MultiSensorAligner
from agv_data_loop.core.context_tracker import DrivingContextTracker
from agv_data_loop.core.ring_buffer import SensorRingBuffer


class TestAlignerAndContext(unittest.TestCase):
    def test_monotonic_slot_guard_and_lazy_decode(self) -> None:
        cam_buf = SensorRingBuffer("front_cam", "camera", maxlen=20)
        lid_buf = SensorRingBuffer("main_lidar", "lidar", maxlen=20)

        aligner = MultiSensorAligner(rate_hz=5.0, master_sensor="front_cam", fallback_to_clock=True)
        aligner.register_sensor("front_cam", cam_buf, tolerance_ms=100.0, allow_hold=True)
        aligner.register_sensor("main_lidar", lid_buf, tolerance_ms=100.0, allow_hold=False)

        decode_calls = {"cam": 0, "lid": 0}

        def dec_cam(v: int) -> np.ndarray:
            decode_calls["cam"] += 1
            return np.full((8, 8, 3), v, dtype=np.uint8)

        def dec_lid(v: int) -> np.ndarray:
            decode_calls["lid"] += 1
            return np.full((v, 4), 1.0, dtype=np.float32)

        t0 = 1000.0
        # Push 3 camera frames closely spaced; middle one should NEVER be decoded when unaligned
        cam_buf.push(t0 + 0.00, 10, decoder=dec_cam)
        cam_buf.push(t0 + 0.03, 20, decoder=dec_cam)
        cam_buf.push(t0 + 0.21, 30, decoder=dec_cam)
        lid_buf.push(t0 + 0.01, 16, decoder=dec_lid)

        f1 = aligner.step(clock_now=t0 + 0.21)
        self.assertIsNotNone(f1)
        assert f1 is not None
        self.assertEqual(f1.slot_time, t0 + 0.21)
        self.assertEqual(decode_calls["cam"], 1)  # Only selected sample decoded!
        self.assertEqual(f1.sensors["main_lidar"].status, "skip")  # Outside 100ms tol, allow_hold=False

        # Now master stalls -> clock falls back, must advance monotonically AND never repeat timestamp
        f_blocked = aligner.step(clock_now=t0 + 0.22)  # < 0.5 * period_s -> blocked
        self.assertIsNone(f_blocked)

        f2 = aligner.step(clock_now=t0 + 0.45)
        self.assertIsNotNone(f2)
        assert f2 is not None
        self.assertGreater(f2.slot_time, f1.slot_time)
        self.assertEqual(f2.anchor_source, "clock")

        # Duplicate clock_now rejected strictly
        self.assertIsNone(aligner.step(clock_now=t0 + 0.45))

    def test_context_takeover_retroactive_backfill_and_manual_mark(self) -> None:
        # 5Hz with 0.6s window = 3 frames before and 3 frames after
        tracker = DrivingContextTracker(rate_hz=5.0, takeover_window_seconds=0.6)

        modes = [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1]
        #                      ^ k=5: 1->0 takeover edge!
        for k, m in enumerate(modes):
            tracker.step(timestamp=100.0 + k * 0.2, drive_mode=m, e_stop=1 if k == 10 else 0, fault=0)
            if k == 10:
                tracker.trigger_manual_mark("tight_aisle")

        arrs = tracker.export_arrays()
        tf = arrs["takeover_flag"].tolist()
        mm = arrs["manual_mark"].tolist()

        # Window k=5 +- 3 -> indices [2..8] must all be 1!
        self.assertEqual(tf, [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
        # Manual mark triggered at k=10 -> backfills [7..10] and will continue +3 frames
        self.assertEqual(mm, [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

        summary = tracker.summary()
        self.assertTrue(summary["has_takeover"])
        self.assertEqual(summary["takeover_count"], 1)
        self.assertEqual(summary["e_stop_count"], 1)
        self.assertEqual(summary["manual_mark_count"], 1)
        self.assertEqual(len(summary["segments"]), 3)

    def test_parked_estop_and_fault_no_false_event_while_midrun_rising_edge_kept(self) -> None:
        # Parked at episode start with e_stop=1 and fault=1 -> should NOT emit false events
        tracker = DrivingContextTracker(rate_hz=5.0, takeover_window_seconds=0.6)
        for k in range(5):
            dm = -1 if k == 0 else 0
            tracker.step(timestamp=200.0 + k * 0.2, drive_mode=dm, e_stop=1, fault=1)
        arrs = tracker.export_arrays()
        self.assertEqual(arrs["e_stop"].tolist(), [1, 1, 1, 1, 1])
        self.assertEqual(tracker.summary()["e_stop_count"], 0)
        self.assertEqual(tracker.summary()["fault_count"], 0)

        # Release e_stop mid-run, then press again -> real 0 -> 1 rising edge IS recorded
        tracker.step(timestamp=201.0, drive_mode=0, e_stop=0, fault=0)
        tracker.step(timestamp=201.2, drive_mode=0, e_stop=1, fault=1)
        summary = tracker.summary()
        self.assertEqual(summary["e_stop_count"], 1)
        self.assertEqual(summary["fault_count"], 1)

    def test_10hz_lidar_midpoint_never_skips_available_scan(self) -> None:
        """At 10Hz alignment, a 10Hz LiDAR (allow_hold=False) must advance to unconsumed scan past midpoint."""
        cam_buf = SensorRingBuffer("front_cam", "camera", maxlen=20)
        lid_buf = SensorRingBuffer("front_lidar", "lidar", maxlen=20)

        aligner = MultiSensorAligner(rate_hz=10.0, master_sensor="front_cam", fallback_to_clock=False)
        aligner.register_sensor("front_cam", cam_buf, tolerance_ms=120.0, allow_hold=True)
        aligner.register_sensor("front_lidar", lid_buf, tolerance_ms=120.0, allow_hold=False)

        # Scans arrive at 10Hz: t = 100.00, 100.10, 100.20
        for idx, lt in enumerate((100.00, 100.10, 100.20)):
            lid_buf.push(lt, np.full((8, 4), float(idx + 1), dtype=np.float32))

        # Camera slot f0 at 100.06 consumes closest scan 100.10 (40ms vs 60ms).
        # Next slot f1 at 100.148 is closer to already-consumed 100.10 (48ms) than 100.20 (52ms),
        # so min_exclusive_ts prevents skipping and advances cleanly to unconsumed 100.20.
        cam_buf.push(100.06, np.zeros((4, 4, 3), dtype=np.uint8))
        f0 = aligner.step(clock_now=100.06)
        self.assertIsNotNone(f0)
        assert f0 is not None
        self.assertEqual(f0.sensors["front_lidar"].status, "new")
        self.assertAlmostEqual(f0.sensors["front_lidar"].timestamp, 100.10, places=4)

        cam_buf.push(100.148, np.zeros((4, 4, 3), dtype=np.uint8))
        f1 = aligner.step(clock_now=100.148)
        self.assertIsNotNone(f1)
        assert f1 is not None
        self.assertEqual(f1.sensors["front_lidar"].status, "new")
        self.assertAlmostEqual(f1.sensors["front_lidar"].timestamp, 100.20, places=4)


if __name__ == "__main__":
    unittest.main()
