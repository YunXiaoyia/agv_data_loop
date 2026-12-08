"""Linux SocketCAN raw read-only listener, big-endian bitfield extractor, and DBC parser."""

from __future__ import annotations

import re
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple


CAN_FRAME_FMT = "=IB3x8s"
CAN_FRAME_SIZE = struct.calcsize(CAN_FRAME_FMT)
CAN_FILTER_FMT = "=II"
CAN_SFF_MASK = 0x000007FF
CAN_EFF_MASK = 0x1FFFFFFF
CAN_ERR_FLAG = 0x20000000
CAN_RTR_FLAG = 0x40000000
CAN_EFF_FLAG = 0x80000000


def build_can_raw_filters(can_ids: Iterable[int]) -> bytes:
    """Pack Linux SocketCAN `struct can_filter` array for kernel-level ID filtering."""
    parts: List[bytes] = []
    seen = set()
    for raw_id in can_ids:
        cid = int(raw_id)
        if cid in seen:
            continue
        seen.add(cid)
        if cid & CAN_EFF_FLAG:
            filt_id = CAN_EFF_FLAG | (cid & CAN_EFF_MASK)
            filt_mask = CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_EFF_MASK
        else:
            filt_id = cid & CAN_SFF_MASK
            filt_mask = CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_SFF_MASK
        parts.append(struct.pack(CAN_FILTER_FMT, filt_id, filt_mask))
    return b"".join(parts)


def extract_bits_be_uint(data: bytes, start_bit: int, length: int) -> int:
    """Extract unsigned integer using Huace big-endian bit-string indexing (bit 0 = MSB of byte 0)."""
    if length <= 0 or start_bit < 0 or (start_bit + length) > 64:
        raise ValueError(f"Invalid bit slice start={start_bit}, length={length}")
    padded = bytes(data[:8]).ljust(8, b"\x00")
    u64 = int.from_bytes(padded, byteorder="big", signed=False)
    shift = 64 - (start_bit + length)
    mask = (1 << length) - 1
    return (u64 >> shift) & mask


def extract_bits_be_sint(data: bytes, start_bit: int, length: int) -> int:
    """Extract two's-complement signed integer using Huace big-endian bit-string indexing."""
    raw = extract_bits_be_uint(data, start_bit, length)
    sign_bit = 1 << (length - 1)
    if raw & sign_bit:
        return raw - (1 << length)
    return raw


def pack_bits_be(fields: Iterable[Tuple[int, int, int]]) -> bytes:
    """Pack `(start_bit, length, int_value)` tuples into an 8-byte CAN payload (MSB bit 0)."""
    u64 = 0
    for start_bit, length, val in fields:
        mask = (1 << length) - 1
        shift = 64 - (start_bit + length)
        u64 |= (int(val) & mask) << shift
    return u64.to_bytes(8, byteorder="big", signed=False)


def extract_bits_le_uint(data: bytes, start_bit: int, length: int) -> int:
    """Extract unsigned integer using Intel little-endian bit indexing (bit 0 = LSB of byte 0, DBC `@1+`)."""
    if length <= 0 or start_bit < 0 or (start_bit + length) > 64:
        raise ValueError(f"Invalid bit slice start={start_bit}, length={length}")
    padded = bytes(data[:8]).ljust(8, b"\x00")
    u64 = int.from_bytes(padded, byteorder="little", signed=False)
    mask = (1 << length) - 1
    return (u64 >> start_bit) & mask


def extract_bits_le_sint(data: bytes, start_bit: int, length: int) -> int:
    """Extract two's-complement signed integer using Intel little-endian bit indexing (DBC `@1-`)."""
    raw = extract_bits_le_uint(data, start_bit, length)
    sign_bit = 1 << (length - 1)
    if raw & sign_bit:
        return raw - (1 << length)
    return raw


def pack_bits_le(fields: Iterable[Tuple[int, int, int]]) -> bytes:
    """Pack `(start_bit, length, int_value)` tuples into an 8-byte Intel little-endian CAN payload."""
    u64 = 0
    for start_bit, length, val in fields:
        mask = (1 << length) - 1
        u64 |= (int(val) & mask) << start_bit
    return u64.to_bytes(8, byteorder="little", signed=False)


@dataclass
class DbcSignalRule:
    name: str
    start_bit: int
    length: int
    little_endian: bool
    is_signed: bool
    factor: float
    offset: float

    def decode(self, data: bytes) -> float:
        padded = bytes(data[:8]).ljust(8, b"\x00")
        if self.little_endian:
            u64 = int.from_bytes(padded, byteorder="little", signed=False)
            raw = (u64 >> self.start_bit) & ((1 << self.length) - 1)
        else:
            byte_idx = self.start_bit // 8
            bit_in_byte = self.start_bit % 8
            be_start = byte_idx * 8 + (7 - bit_in_byte)
            raw = extract_bits_be_uint(padded, be_start, self.length)

        if self.is_signed and (raw & (1 << (self.length - 1))):
            raw -= 1 << self.length
        return raw * self.factor + self.offset


class DbcRuleSet:
    """Lightweight standalone `.dbc` file parser requiring zero third-party CAN libraries."""

    _BO_RE = re.compile(r"^BO_\s+(\d+)\s+(\w+)\s*:\s*(\d+)\s+(\w+)")
    _SG_RE = re.compile(
        r"^\s*SG_\s+(\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-])\s*\(\s*([^,]+)\s*,\s*([^)]+)\s*\)"
    )

    def __init__(self, messages: Dict[int, List[DbcSignalRule]]) -> None:
        self.messages = messages

    @classmethod
    def from_file(cls, dbc_path: Path | str) -> "DbcRuleSet":
        messages: Dict[int, List[DbcSignalRule]] = {}
        cur_id: Optional[int] = None
        for line in Path(dbc_path).read_text(encoding="utf-8", errors="ignore").splitlines():
            m_bo = cls._BO_RE.match(line)
            if m_bo:
                raw_bo_id = int(m_bo.group(1))
                if raw_bo_id & CAN_EFF_FLAG:
                    cur_id = CAN_EFF_FLAG | (raw_bo_id & CAN_EFF_MASK)
                else:
                    cur_id = raw_bo_id & CAN_SFF_MASK
                messages.setdefault(cur_id, [])
                continue
            if cur_id is not None:
                m_sg = cls._SG_RE.match(line)
                if m_sg:
                    sig = DbcSignalRule(
                        name=m_sg.group(1),
                        start_bit=int(m_sg.group(2)),
                        length=int(m_sg.group(3)),
                        little_endian=(m_sg.group(4) == "1"),
                        is_signed=(m_sg.group(5) == "-"),
                        factor=float(m_sg.group(6)),
                        offset=float(m_sg.group(7)),
                    )
                    messages[cur_id].append(sig)
                elif not line.strip():
                    cur_id = None
        return cls(messages)

    def decode_frame(self, can_id: int, data: bytes) -> Dict[str, float]:
        sigs = self.messages.get(can_id)
        if not sigs:
            return {}
        return {s.name: s.decode(data) for s in sigs}


class SocketCanReader:
    """Read-only Linux `PF_CAN` raw socket listener with automatic hot-plug reconnect."""

    def __init__(
        self,
        channel: str,
        on_frame: Callable[[int, bytes, float], None],
        reconnect_interval_s: float = 3.0,
        can_ids: Optional[Iterable[int]] = None,
    ) -> None:
        self.channel = channel
        self.on_frame = on_frame
        self.reconnect_interval_s = float(reconnect_interval_s)
        self.can_ids: Optional[List[int]] = sorted({int(x) for x in can_ids}) if can_ids else None

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.bound: bool = False
        self.frames_read: int = 0
        self.kernel_filter_active: bool = False
        self.last_error: str = ""

    @staticmethod
    def is_supported() -> bool:
        return hasattr(socket, "AF_CAN") and hasattr(socket, "CAN_RAW")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"can-{self.channel}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        self.bound = False

    def _run_loop(self) -> None:
        if not self.is_supported():
            self.last_error = "AF_CAN not supported on this OS (use --sim or Linux SocketCAN)"
            return

        af_can = getattr(socket, "AF_CAN")
        can_raw = getattr(socket, "CAN_RAW")

        while not self._stop_evt.is_set():
            sock: Optional[socket.socket] = None
            try:
                sock = socket.socket(af_can, socket.SOCK_RAW, can_raw)
                sock.settimeout(0.25)
                self.kernel_filter_active = False
                if self.can_ids and hasattr(socket, "SOL_CAN_RAW") and hasattr(socket, "CAN_RAW_FILTER"):
                    try:
                        filt_bytes = build_can_raw_filters(self.can_ids)
                        if filt_bytes:
                            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filt_bytes)
                            self.kernel_filter_active = True
                    except OSError:
                        self.kernel_filter_active = False
                sock.bind((self.channel,))
                self.bound = True
                self.last_error = ""

                while not self._stop_evt.is_set():
                    try:
                        pkt = sock.recv(CAN_FRAME_SIZE)
                    except socket.timeout:
                        continue
                    if len(pkt) < CAN_FRAME_SIZE:
                        continue
                    raw_id, dlc, payload = struct.unpack(CAN_FRAME_FMT, pkt[:CAN_FRAME_SIZE])
                    if raw_id & (CAN_ERR_FLAG | CAN_RTR_FLAG):
                        continue
                    if raw_id & CAN_EFF_FLAG:
                        can_id = CAN_EFF_FLAG | (raw_id & CAN_EFF_MASK)
                    else:
                        can_id = raw_id & CAN_SFF_MASK
                    dlc = min(8, max(0, int(dlc)))
                    self.frames_read += 1
                    self.on_frame(can_id, payload[:dlc], time.time())
            except Exception as exc:
                self.bound = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._stop_evt.wait(self.reconnect_interval_s)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
                self.bound = False
