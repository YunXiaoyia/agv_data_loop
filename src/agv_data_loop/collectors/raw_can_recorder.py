"""Lossless unfiltered sidecar SocketCAN frame recorder for offline protocol re-decoding.

Runs with zero idle overhead on Linux: unfiltered `CAN_RAW` sockets are opened only while an
episode recording is active and closed immediately on stop. In simulation or unit tests
(`enable_socket=False`), callers can push frames directly via `ingest_frame()`.
"""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from .base import BaseCollector
from .can_utils import SocketCanReader


RawCanFrame = Tuple[float, int, int, bytes]  # (recv_ts, can_id, dlc, data_padded_8B)


class RawCanChannelBuffer:
    """Thread-safe ring buffer of raw CAN frames with monotonic sequence cursors."""

    def __init__(self, channel: str, maxlen: int = 32768) -> None:
        self.channel = str(channel)
        self._lock = threading.Lock()
        self._buf: Deque[Tuple[int, RawCanFrame]] = deque(maxlen=max(256, int(maxlen)))
        self._seq: int = 0
        self._dropped_overflow: int = 0

    def push(self, recv_ts: float, can_id: int, data: bytes) -> int:
        raw = bytes(data[:8])
        dlc = len(raw)
        padded = raw.ljust(8, b"\x00")
        frame: RawCanFrame = (float(recv_ts), int(can_id) & 0xFFFFFFFF, dlc, padded)
        with self._lock:
            if len(self._buf) == self._buf.maxlen:
                self._dropped_overflow += 1
            self._seq += 1
            seq = self._seq
            self._buf.append((seq, frame))
            return seq

    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    def drain_since(self, after_seq: int) -> Tuple[List[RawCanFrame], int]:
        with self._lock:
            latest = self._seq
            if not self._buf or after_seq >= latest:
                return [], latest
            out = [frame for seq, frame in self._buf if seq > after_seq]
            return out, latest

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "seq": self._seq,
                "buffered": len(self._buf),
                "dropped_overflow": self._dropped_overflow,
            }


class RawCanSidecarCollector(BaseCollector):
    """Captures all unfiltered CAN frames on configured channels during active recording."""

    def __init__(
        self,
        channel_specs: Sequence[Dict[str, Any]],
        enable_socket: bool = True,
        buffer_maxlen: int = 32768,
    ) -> None:
        self.channel_specs: List[Dict[str, Any]] = [dict(s) for s in channel_specs if s.get("channel")]
        self.enable_socket = bool(enable_socket)
        self._lock = threading.Lock()
        self._recording_active: bool = False
        self._buffers: Dict[str, RawCanChannelBuffer] = {
            str(s["channel"]): RawCanChannelBuffer(str(s["channel"]), maxlen=buffer_maxlen)
            for s in self.channel_specs
        }
        self._readers: Dict[str, SocketCanReader] = {}
        self._frames_captured: Dict[str, int] = {str(s["channel"]): 0 for s in self.channel_specs}

    def channels(self) -> List[str]:
        return [str(s["channel"]) for s in self.channel_specs]

    def channel_specs_list(self) -> List[Dict[str, Any]]:
        return [dict(s) for s in self.channel_specs]

    def latest_cursors(self) -> Dict[str, int]:
        return {ch: buf.latest_seq() for ch, buf in self._buffers.items()}

    def drain_since(self, cursors: Dict[str, int]) -> Tuple[Dict[str, List[RawCanFrame]], Dict[str, int]]:
        drained: Dict[str, List[RawCanFrame]] = {}
        next_cursors: Dict[str, int] = {}
        for ch, buf in self._buffers.items():
            frames, latest = buf.drain_since(int(cursors.get(ch, 0)))
            drained[ch] = frames
            next_cursors[ch] = latest
        return drained, next_cursors

    def ingest_frame(self, channel: str, can_id: int, data: bytes, recv_ts: float) -> None:
        """Record a raw CAN frame into the channel buffer (only while recording is active)."""
        buf = self._buffers.get(channel)
        if buf is None:
            return
        with self._lock:
            if not self._recording_active:
                return
            self._frames_captured[channel] = self._frames_captured.get(channel, 0) + 1
        buf.push(recv_ts, can_id, data)

    def _make_reader_cb(self, channel: str):
        def _cb(can_id: int, data: bytes, recv_ts: float) -> None:
            self.ingest_frame(channel, can_id, data, recv_ts)

        return _cb

    def set_recording_active(self, active: bool, wait_bind_s: float = 0.3) -> None:
        """Open unfiltered CAN_RAW sockets on record start; close them when idle."""
        target = bool(active)
        readers_to_start: List[SocketCanReader] = []
        readers_to_stop: List[SocketCanReader] = []

        with self._lock:
            if self._recording_active == target:
                return
            self._recording_active = target
            if target:
                if self.enable_socket and SocketCanReader.is_supported():
                    for spec in self.channel_specs:
                        ch = str(spec["channel"])
                        if ch not in self._readers:
                            rdr = SocketCanReader(
                                channel=ch,
                                on_frame=self._make_reader_cb(ch),
                                reconnect_interval_s=1.5,
                                can_ids=None,  # Unfiltered full-bus capture
                            )
                            self._readers[ch] = rdr
                            readers_to_start.append(rdr)
            else:
                readers_to_stop = list(self._readers.values())
                self._readers.clear()

        for rdr in readers_to_start:
            rdr.start()
        if readers_to_start and wait_bind_s > 0:
            deadline = time.monotonic() + float(wait_bind_s)
            while time.monotonic() < deadline:
                if all(r.bound or bool(r.last_error) for r in readers_to_start):
                    break
                time.sleep(0.01)

        for rdr in readers_to_stop:
            rdr.stop()

    def start(self) -> None:
        # Intentionally lazy: sockets stay closed until recording starts.
        return

    def stop(self) -> None:
        self.set_recording_active(False)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            ch_status: Dict[str, Any] = {}
            for spec in self.channel_specs:
                ch = str(spec["channel"])
                rdr = self._readers.get(ch)
                bstats = self._buffers[ch].stats()
                ch_status[ch] = {
                    "roles": list(spec.get("roles", [])),
                    "bitrate": int(spec.get("bitrate", 0)),
                    "protocol": str(spec.get("protocol", "")),
                    "bound": bool(rdr.bound) if rdr is not None else False,
                    "kernel_filter_active": False,
                    "frames_captured": int(self._frames_captured.get(ch, 0)),
                    "dropped_overflow": int(bstats["dropped_overflow"]),
                    "last_error": str(rdr.last_error) if rdr is not None else "",
                }
            return {
                "enabled": True,
                "unfiltered": True,
                "recording_active": self._recording_active,
                "channels": ch_status,
            }
