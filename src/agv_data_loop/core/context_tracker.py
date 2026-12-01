"""Driving mode segmentation, takeover detection, and retroactive window backfilling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np


DRIVE_MODE_LABELS = {
    -1: "unknown",
    0: "manual",
    1: "auto",
    2: "remote",
}


@dataclass
class EpisodeEvent:
    frame_idx: int
    timestamp: float
    event_type: str  # "human_takeover" | "e_stop" | "fault" | "manual_mark"
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp": round(self.timestamp, 6),
            "event_type": self.event_type,
            "note": self.note,
        }


class DrivingContextTracker:
    """Tracks frame-level driving context with full [k - W, k + W] retroactive backfill."""

    def __init__(self, rate_hz: float = 10.0, takeover_window_seconds: float = 3.0) -> None:
        self.rate_hz = float(rate_hz)
        self.window_frames = max(1, int(round(takeover_window_seconds * rate_hz)))
        self.reset()

    def reset(self) -> None:
        self.drive_modes: List[int] = []
        self.e_stops: List[int] = []
        self.faults: List[int] = []
        self.takeover_flags: List[int] = []
        self.manual_marks: List[int] = []
        self.timestamps: List[float] = []
        self.events: List[EpisodeEvent] = []

        self._takeover_active_until: int = -1
        self._mark_active_until: int = -1
        self._pending_manual_notes: List[str] = []

    def trigger_manual_mark(self, note: str = "operator_bookmark") -> None:
        """Called asynchronously by operator UI button to bookmark the current moment."""
        k = len(self.timestamps) - 1
        if k >= 0:
            start = max(0, k - self.window_frames)
            for idx in range(start, k + 1):
                self.manual_marks[idx] = 1
            self._mark_active_until = max(self._mark_active_until, k + self.window_frames)
            self.events.append(
                EpisodeEvent(
                    frame_idx=k,
                    timestamp=self.timestamps[k],
                    event_type="manual_mark",
                    note=note or "operator_bookmark",
                )
            )
        else:
            self._pending_manual_notes.append(note or "operator_bookmark")

    def step(
        self,
        timestamp: float,
        drive_mode: int = -1,
        e_stop: int = 0,
        fault: int = 0,
    ) -> Dict[str, int]:
        k = len(self.timestamps)
        prev_mode = self.drive_modes[-1] if k > 0 else None
        prev_estop = self.e_stops[-1] if k > 0 else None
        prev_fault = self.faults[-1] if k > 0 else None

        dm = int(drive_mode) if drive_mode in (-1, 0, 1, 2) else -1
        es = 1 if int(e_stop) != 0 else 0
        ft = 1 if int(fault) != 0 else 0

        self.timestamps.append(float(timestamp))
        self.drive_modes.append(dm)
        self.e_stops.append(es)
        self.faults.append(ft)

        # Detect auto (1) -> manual (0) human takeover
        is_takeover_edge = prev_mode == 1 and dm == 0
        if is_takeover_edge:
            start = max(0, k - self.window_frames)
            for idx in range(start, k):
                self.takeover_flags[idx] = 1
            self._takeover_active_until = max(self._takeover_active_until, k + self.window_frames)
            self.events.append(
                EpisodeEvent(
                    frame_idx=k,
                    timestamp=float(timestamp),
                    event_type="human_takeover",
                    note="auto_to_manual",
                )
            )

        tf = 1 if k <= self._takeover_active_until else 0
        self.takeover_flags.append(tf)

        # Detect e_stop & fault rising edges; ignore pre-existing parked e_stop/fault at episode start
        has_prior_chassis = k > 0 and prev_mode != -1
        if (prev_estop == 0 and es == 1) and (has_prior_chassis or dm == -1):
            self.events.append(
                EpisodeEvent(frame_idx=k, timestamp=float(timestamp), event_type="e_stop", note="emergency_stop")
            )
        if (prev_fault == 0 and ft == 1) and (has_prior_chassis or dm == -1):
            self.events.append(
                EpisodeEvent(frame_idx=k, timestamp=float(timestamp), event_type="fault", note="chassis_fault")
            )

        # Handle any manual marks queued right at episode start before frame 0
        if self._pending_manual_notes:
            for note in self._pending_manual_notes:
                self._mark_active_until = max(self._mark_active_until, k + self.window_frames)
                self.events.append(
                    EpisodeEvent(frame_idx=k, timestamp=float(timestamp), event_type="manual_mark", note=note)
                )
            self._pending_manual_notes.clear()

        mm = 1 if k <= self._mark_active_until else 0
        self.manual_marks.append(mm)

        return {
            "drive_mode": dm,
            "e_stop": es,
            "fault": ft,
            "takeover_flag": tf,
            "manual_mark": mm,
        }

    def export_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "drive_mode": np.asarray(self.drive_modes, dtype=np.int8),
            "e_stop": np.asarray(self.e_stops, dtype=np.int8),
            "fault": np.asarray(self.faults, dtype=np.int8),
            "takeover_flag": np.asarray(self.takeover_flags, dtype=np.int8),
            "manual_mark": np.asarray(self.manual_marks, dtype=np.int8),
        }

    def build_segments(self) -> List[Dict[str, Any]]:
        if not self.drive_modes:
            return []
        segments: List[Dict[str, Any]] = []
        seg_start = 0
        cur_mode = self.drive_modes[0]
        for idx in range(1, len(self.drive_modes)):
            if self.drive_modes[idx] != cur_mode:
                segments.append(
                    {
                        "start_frame": seg_start,
                        "end_frame": idx - 1,
                        "start_time": round(self.timestamps[seg_start], 6),
                        "end_time": round(self.timestamps[idx - 1], 6),
                        "drive_mode": int(cur_mode),
                        "label": DRIVE_MODE_LABELS.get(cur_mode, "unknown"),
                    }
                )
                seg_start = idx
                cur_mode = self.drive_modes[idx]
        segments.append(
            {
                "start_frame": seg_start,
                "end_frame": len(self.drive_modes) - 1,
                "start_time": round(self.timestamps[seg_start], 6),
                "end_time": round(self.timestamps[-1], 6),
                "drive_mode": int(cur_mode),
                "label": DRIVE_MODE_LABELS.get(cur_mode, "unknown"),
            }
        )
        return segments

    def summary(self) -> Dict[str, Any]:
        takeover_cnt = sum(1 for e in self.events if e.event_type == "human_takeover")
        estop_cnt = sum(1 for e in self.events if e.event_type == "e_stop")
        fault_cnt = sum(1 for e in self.events if e.event_type == "fault")
        mark_cnt = sum(1 for e in self.events if e.event_type == "manual_mark")
        return {
            "has_takeover": takeover_cnt > 0,
            "takeover_count": takeover_cnt,
            "e_stop_count": estop_cnt,
            "fault_count": fault_cnt,
            "manual_mark_count": mark_cnt,
            "segments": self.build_segments(),
            "events": [e.to_dict() for e in self.events],
        }
