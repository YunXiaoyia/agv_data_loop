from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.collectors.miivii_sync import (
    SyncPulseMatcher,
    parse_miivii_sync_out_a_packet,
    resolve_v4l2_eof_realtime_s,
    should_retrieve_on_sync_grid,
)


def _make_sync_pkt(ts_ns: int, mask: int = 0xFF) -> bytes:
    header = bytes([0xFE, 0x02, mask & 0xFF, 0, 0, 0]) + struct.pack("<Q", ts_ns)
    xor_val = 0
    for b in header:
        xor_val ^= b
    return header + bytes([xor_val])


class MiiviiSyncTests(unittest.TestCase):
    def test_parse_packet_valid_and_invalid(self) -> None:
        ts_ns = 1797306152_000_213_000
        pkt = _make_sync_pkt(ts_ns, mask=0xFF)
        self.assertEqual(parse_miivii_sync_out_a_packet(pkt), (ts_ns, 0xFF))
        # Trailing padding bytes (e.g. 64-byte read) should still parse cleanly
        self.assertEqual(parse_miivii_sync_out_a_packet(pkt + b"\x00" * 49), (ts_ns, 0xFF))
        # Corrupted checksum
        bad_xor = bytearray(pkt)
        bad_xor[14] ^= 0x01
        self.assertIsNone(parse_miivii_sync_out_a_packet(bytes(bad_xor)))
        # Wrong header or truncated
        self.assertIsNone(parse_miivii_sync_out_a_packet(b"\xfe\x01" + pkt[2:]))
        self.assertIsNone(parse_miivii_sync_out_a_packet(pkt[:14]))

    def test_resolve_v4l2_eof_tegra_immune_to_python_stall(self) -> None:
        # Mirrors exact measurement on Jetson Orin L4T 35.x (/dev/video1):
        # Even after a 50ms Python stall where grab_realtime_s arrives 17ms late,
        # pos_msec = (CLOCK_MONOTONIC_RAW + offset_ns) * 1000 recovers exact EOF.
        offset_ns = 14_905_607_840
        true_mono_raw = 3635.796483
        stall_s = 0.01705
        grab_mono_raw = true_mono_raw + stall_s
        grab_mono = grab_mono_raw - 0.0155
        grab_real = 1797306326.719139
        pos_msec = (true_mono_raw + offset_ns * 1e-9) * 1000.0

        eof_real = resolve_v4l2_eof_realtime_s(
            pos_msec=pos_msec,
            grab_realtime_s=grab_real,
            grab_mono_raw_s=grab_mono_raw,
            grab_mono_s=grab_mono,
            tegra_offset_ns=offset_ns,
        )
        self.assertAlmostEqual(eof_real, grab_real - stall_s, places=5)

    def test_resolve_v4l2_eof_standard_monotonic_and_fallback(self) -> None:
        grab_real = 1797306326.500
        grab_mono = 1234.500
        # Standard Linux V4L2 monotonic timestamp 8ms earlier
        eof = resolve_v4l2_eof_realtime_s(
            pos_msec=(grab_mono - 0.008) * 1000.0,
            grab_realtime_s=grab_real,
            grab_mono_raw_s=grab_mono,
            grab_mono_s=grab_mono,
            tegra_offset_ns=None,
        )
        self.assertAlmostEqual(eof, grab_real - 0.008, places=6)

        # Invalid pos_msec <= 0 falls back to grab_realtime_s
        self.assertEqual(
            resolve_v4l2_eof_realtime_s(0.0, grab_real, grab_mono, grab_mono, None),
            grab_real,
        )

    def test_matcher_direct_hit_and_stolen_pulse_grid_reconstruction(self) -> None:
        matcher = SyncPulseMatcher()
        period = 1.0 / 30.0
        base = 1797306152.000213
        mono = 100.0

        # Feed 12 pulses at 30Hz, deliberately dropping pulse #7 and #8 (simulating GmslServer stealing FIFO)
        for i in range(12):
            if i in (7, 8):
                continue
            ts = base + i * period
            ok = matcher.add_pulse(
                raw_ts_ns=int(round(ts * 1e9)),
                host_recv_s=ts + 0.00005,
                read_elapsed_s=period,
                now_mono=mono + i * period,
            )
            self.assertTrue(ok)

        # Pulse #6 directly present: EOF at +35.15ms (note pulse #7 is NOT present, pulse #9 is later)
        eof_6 = base + 6 * period + 0.03515
        matched_6, src_6 = matcher.match(eof_6)
        self.assertEqual(src_6, "miivii_sync_out_a")
        self.assertAlmostEqual(matched_6, base + 6 * period, places=5)

        # Pulse #7 was stolen by GmslServer: must reconstruct exact trigger grid, NOT jump by +/-33.3ms
        eof_7 = base + 7 * period + 0.03515
        matched_7, src_7 = matcher.match(eof_7)
        self.assertEqual(src_7, "miivii_sync_out_a_grid")
        self.assertAlmostEqual(matched_7, base + 7 * period, places=5)

        # Pulse #10 directly present AND pulse #11 is already in buffer (1.8ms before EOF #10):
        # min_delay=15ms must skip pulse #11 and lock to pulse #10!
        eof_10 = base + 10 * period + 0.03515
        matched_10, src_10 = matcher.match(eof_10)
        self.assertEqual(src_10, "miivii_sync_out_a")
        self.assertAlmostEqual(matched_10, base + 10 * period, places=5)

        # Silence > 2.0s falls back cleanly
        matched_stale, src_stale = matcher.match(base + 11 * period + 2.5)
        self.assertIsNone(matched_stale)
        self.assertEqual(src_stale, "fallback_eof")

    def test_matcher_rejects_fifo_history_replay_burst(self) -> None:
        matcher = SyncPulseMatcher()
        period = 1.0 / 30.0
        base = 1797306152.000213
        for i in range(6):
            ts = base + i * period
            self.assertTrue(
                matcher.add_pulse(int(round(ts * 1e9)), ts + 0.00005, period, 10.0 + i * period)
            )
        # Replayed 200ms-old packets arriving in <0.1ms burst must be dropped and not poison bias
        host_now = base + 5 * period + 0.0001
        for old_i in range(0, 6):
            old_ts = base + old_i * period
            self.assertFalse(
                matcher.add_pulse(int(round(old_ts * 1e9)), host_now, 0.00002, 10.2)
            )
        st = matcher.status(now_mono=10.2)
        self.assertEqual(st["pulse_count"], 6)
        self.assertEqual(st["replay_dropped"], 6)
        self.assertEqual(st["clock_bias_ms"], 0.0)

    def test_matcher_calibrates_indoor_unsynced_mcu_drift(self) -> None:
        # Reproduces the exact 13.16ms indoor unsynced MCU offset observed before GPS lock
        matcher = SyncPulseMatcher()
        period = 1.0 / 30.0
        host_base = 1797305050.044532
        mcu_ahead_s = 0.01316

        for i in range(6):
            host_t = host_base + i * period
            mcu_t = host_t + mcu_ahead_s
            matcher.add_pulse(
                raw_ts_ns=int(round(mcu_t * 1e9)),
                host_recv_s=host_t,
                read_elapsed_s=period,
                now_mono=50.0 + i * period,
            )

        # Frame EOF in Linux CLOCK_REALTIME is 35.15ms after true physical trigger (host_t)
        eof_4 = host_base + 4 * period + 0.03515
        matched, src = matcher.match(eof_4)
        self.assertEqual(src, "miivii_sync_out_a")
        # Matched timestamp must align to Linux CLOCK_REALTIME (host_t), NOT shifted +13.16ms
        self.assertAlmostEqual(matched, host_base + 4 * period, places=4)
        self.assertAlmostEqual(matcher.status(50.2)["clock_bias_ms"], -13.16, delta=0.05)

    def test_sync_grid_decimation_aligns_lidar_and_three_cameras(self) -> None:
        period = 1.0 / 30.0
        base = 1797306152.000213  # real GPS-locked sync-out-a phase (+0.213ms from Airy .000s)

        # Simulate 3 independent cameras starting on different 30Hz pulses (0, 1, 2)
        picks = {}
        for cam_name, start_idx in (("front", 0), ("left", 1), ("right", 2)):
            last_slot = None
            last_ts = None
            chosen = []
            for i in range(start_idx, 18):
                ts = base + i * period
                take, next_slot = should_retrieve_on_sync_grid(
                    trig_ts=ts,
                    target_hz=10.0,
                    last_slot_idx=last_slot,
                    last_retrieved_trig_ts=last_ts,
                    period_s=period,
                )
                if take:
                    chosen.append(round(ts, 6))
                    last_slot = next_slot
                    last_ts = ts
            picks[cam_name] = chosen

        # From the first complete 0.1s boundary (.100213) onward, ALL 3 cameras select the EXACT same pulses
        self.assertEqual(picks["front"][1:], picks["left"])
        self.assertEqual(picks["left"], picks["right"])
        # And every chosen pulse sits within 0.25ms of an exact 0.1s Airy scan boundary
        for ts in picks["front"]:
            nearest_airy = round(ts * 10.0) / 10.0
            self.assertLess(abs(ts - nearest_airy) * 1000.0, 0.25)


if __name__ == "__main__":
    unittest.main()
