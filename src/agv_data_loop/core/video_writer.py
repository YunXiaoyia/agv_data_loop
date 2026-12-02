"""Asynchronous multi-backend MP4 video writer with strict T-frame lockstep & MP4 faststart."""

from __future__ import annotations

import json
import os
import platform
import queue
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .png_utils import encode_rgb_to_bmp, encode_rgb_to_jpeg, encode_rgb_to_png, resize_rgb_nearest


IMAGE_SEQUENCE_BACKENDS = {"raw_bmp", "raw_png", "bmp", "png"}
CONTAINER_ATOMS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def is_image_sequence_backend(backend: str) -> bool:
    return str(backend or "").strip().lower() in IMAGE_SEQUENCE_BACKENDS


def image_sequence_format_for_backend(backend: str) -> str:
    b = str(backend or "").strip().lower()
    if b in ("raw_png", "png"):
        return "png"
    return "bmp"


def _inspect_raw_image_header(img_path: Path, ext: str) -> Tuple[bool, int, int, str]:
    try:
        hdr = img_path.read_bytes()[:32]
    except OSError as exc:
        return False, 0, 0, f"read_failed:{exc}"

    if ext == "bmp":
        if len(hdr) < 26 or hdr[:2] != b"BM":
            return False, 0, 0, "invalid_bmp_header"
        w, h = struct.unpack_from("<ii", hdr, 18)
        h = abs(int(h))
        if w <= 0 or h <= 0:
            return False, 0, 0, f"invalid_bmp_dims:{w}x{h}"
        return True, int(w), h, ""

    if ext == "png":
        if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
            return False, 0, 0, "invalid_png_header"
        w, h = struct.unpack_from(">II", hdr, 16)
        if w <= 0 or h <= 0:
            return False, 0, 0, f"invalid_png_dims:{w}x{h}"
        return True, int(w), int(h), ""

    return False, 0, 0, f"unsupported_image_format:{ext}"


def inspect_image_sequence(seq_dir: Path, image_format: Optional[str] = None) -> Dict[str, Any]:
    """Verify a directory of per-frame raw images (`frame_000000.<ext>`) and return summary info."""
    seq_path = Path(seq_dir)
    if not seq_path.is_dir():
        return {
            "valid": False,
            "storage_mode": "image_sequence",
            "image_format": image_format or "",
            "num_frames": -1,
            "error": "missing_image_dir",
        }

    ext = str(image_format or "").strip().lower().lstrip(".")
    if not ext:
        for cand in ("bmp", "png"):
            if any(seq_path.glob(f"frame_*.{cand}")):
                ext = cand
                break
        if not ext:
            ext = "bmp"

    files = sorted(seq_path.glob(f"frame_*.{ext}"))
    n = len(files)
    if n == 0:
        return {
            "valid": False,
            "storage_mode": "image_sequence",
            "image_format": ext,
            "num_frames": 0,
            "error": f"no_{ext}_frames",
        }

    total_bytes = 0
    for idx, fpath in enumerate(files):
        expected_name = f"frame_{idx:06d}.{ext}"
        if fpath.name != expected_name:
            return {
                "valid": False,
                "storage_mode": "image_sequence",
                "image_format": ext,
                "num_frames": n,
                "error": f"non_contiguous_frame:{fpath.name}!={expected_name}",
            }
        try:
            fsize = fpath.stat().st_size
        except OSError as exc:
            return {
                "valid": False,
                "storage_mode": "image_sequence",
                "image_format": ext,
                "num_frames": n,
                "error": f"stat_failed:{exc}",
            }
        if fsize <= 0:
            return {
                "valid": False,
                "storage_mode": "image_sequence",
                "image_format": ext,
                "num_frames": n,
                "error": f"empty_frame:{fpath.name}",
            }
        total_bytes += fsize

    check_indices = [0] if n == 1 else [0, n - 1]
    width = 0
    height = 0
    for idx in check_indices:
        ok, w, h, err = _inspect_raw_image_header(files[idx], ext)
        if not ok:
            return {
                "valid": False,
                "storage_mode": "image_sequence",
                "image_format": ext,
                "num_frames": n,
                "error": f"{files[idx].name}:{err}",
            }
        width, height = w, h

    return {
        "valid": True,
        "storage_mode": "image_sequence",
        "image_format": ext,
        "num_frames": n,
        "width": width,
        "height": height,
        "total_bytes": total_bytes,
    }


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_fullbox(box_type: bytes, version: int, flags: int, payload: bytes) -> bytes:
    vf = ((version & 0xFF) << 24) | (flags & 0xFFFFFF)
    return _mp4_box(box_type, struct.pack(">I", vf) + payload)


class _PurePythonMp4Muxer:
    """Minimal ISO/IEC 14496-12 MP4 muxer storing PNG frames (`png ` sample entry).

    Guarantees valid `.mp4` output with exact sample tables (`stts`, `stsz`, `stco`)
    even on bare machines where neither OpenCV nor FFmpeg is installed.
    """

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(0.5, float(fps))
        self._fp = open(self.output_path, "wb")
        self._sizes: List[int] = []
        self._offsets: List[int] = []

        ftyp = _mp4_box(
            b"ftyp",
            b"isom" + struct.pack(">I", 0x200) + b"isomiso2mp41",
        )
        self._fp.write(ftyp)
        self._mdat_header_pos = self._fp.tell()
        # Reserve 16-byte extended-size mdat header so files >4GB are also safe
        self._fp.write(struct.pack(">I4sQ", 1, b"mdat", 0))

    def write_rgb_frame(self, rgb: np.ndarray) -> None:
        png_bytes = encode_rgb_to_png(rgb, compress_level=1)
        offset = self._fp.tell()
        self._fp.write(png_bytes)
        self._offsets.append(offset)
        self._sizes.append(len(png_bytes))

    def close(self) -> None:
        mdat_end = self._fp.tell()
        mdat_size = mdat_end - self._mdat_header_pos
        self._fp.seek(self._mdat_header_pos)
        self._fp.write(struct.pack(">I4sQ", 1, b"mdat", mdat_size))
        self._fp.seek(mdat_end)

        num_frames = len(self._sizes)
        timescale = max(1000, int(round(self.fps * 1000.0)))
        sample_delta = 1000
        duration = num_frames * sample_delta

        # Build stsd (`png ` VisualSampleEntry)
        compressor_name = b"\x03png" + b"\x00" * 28  # 32-byte Pascal string
        visual_entry = (
            b"\x00" * 6
            + struct.pack(">H", 1)  # data_reference_index
            + b"\x00" * 16
            + struct.pack(">HHII", self.width, self.height, 0x00480000, 0x00480000)
            + struct.pack(">I", 0)
            + struct.pack(">H", 1)  # frame_count
            + compressor_name
            + struct.pack(">Hh", 0x0018, -1)
        )
        png_box = _mp4_box(b"png ", visual_entry)
        stsd = _mp4_fullbox(b"stsd", 0, 0, struct.pack(">I", 1) + png_box)

        if num_frames > 0:
            stts = _mp4_fullbox(b"stts", 0, 0, struct.pack(">III", 1, num_frames, sample_delta))
            stsc = _mp4_fullbox(b"stsc", 0, 0, struct.pack(">IIII", 1, 1, 1, 1))
        else:
            stts = _mp4_fullbox(b"stts", 0, 0, struct.pack(">I", 0))
            stsc = _mp4_fullbox(b"stsc", 0, 0, struct.pack(">I", 0))

        stsz_payload = struct.pack(">II", 0, num_frames) + (
            struct.pack(f">{num_frames}I", *self._sizes) if num_frames else b""
        )
        stsz = _mp4_fullbox(b"stsz", 0, 0, stsz_payload)

        use_co64 = any(off > 0xEFFFFFFF for off in self._offsets)
        if use_co64:
            co_payload = struct.pack(">I", num_frames) + (
                struct.pack(f">{num_frames}Q", *self._offsets) if num_frames else b""
            )
            chunk_off_box = _mp4_fullbox(b"co64", 0, 0, co_payload)
        else:
            co_payload = struct.pack(">I", num_frames) + (
                struct.pack(f">{num_frames}I", *self._offsets) if num_frames else b""
            )
            chunk_off_box = _mp4_fullbox(b"stco", 0, 0, co_payload)

        stbl = _mp4_box(b"stbl", stsd + stts + stsc + stsz + chunk_off_box)
        vmhd = _mp4_fullbox(b"vmhd", 0, 1, struct.pack(">HHHH", 0, 0, 0, 0))
        url_box = _mp4_fullbox(b"url ", 0, 1, b"")
        dref = _mp4_fullbox(b"dref", 0, 0, struct.pack(">I", 1) + url_box)
        dinf = _mp4_box(b"dinf", dref)
        minf = _mp4_box(b"minf", vmhd + dinf + stbl)

        mdhd = _mp4_fullbox(b"mdhd", 0, 0, struct.pack(">IIIIHH", 0, 0, timescale, duration, 0x55C4, 0))
        hdlr = _mp4_fullbox(
            b"hdlr", 0, 0, struct.pack(">I4sIII", 0, b"vide", 0, 0, 0) + b"VideoHandler\x00"
        )
        mdia = _mp4_box(b"mdia", mdhd + hdlr + minf)

        identity_matrix = struct.pack(
            ">9I", 0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000
        )
        tkhd = _mp4_fullbox(
            b"tkhd",
            0,
            3,  # track_enabled | track_in_movie
            struct.pack(">III4sI", 0, 0, 1, b"\x00" * 4, duration)
            + b"\x00" * 8
            + struct.pack(">HHHH", 0, 0, 0, 0)
            + identity_matrix
            + struct.pack(">II", self.width << 16, self.height << 16),
        )
        trak = _mp4_box(b"trak", tkhd + mdia)

        mvhd = _mp4_fullbox(
            b"mvhd",
            0,
            0,
            struct.pack(">IIIIIIH", 0, 0, timescale, duration, 0x00010000, 0x01000000, 0)
            + b"\x00" * 10
            + identity_matrix
            + b"\x00" * 24
            + struct.pack(">I", 2),  # next_track_ID
        )
        moov = _mp4_box(b"moov", mvhd + trak)
        self._fp.write(moov)
        self._fp.close()


def _iter_mp4_boxes(buf: bytes | bytearray, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size32, btype = struct.unpack_from(">I4s", buf, pos)
        hdr_len = 8
        if size32 == 1:
            if pos + 16 > end:
                break
            box_size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr_len = 16
        elif size32 == 0:
            box_size = end - pos
        else:
            box_size = size32
        if box_size < hdr_len or pos + box_size > end:
            break
        yield pos, hdr_len, box_size, btype
        pos += box_size


def _shift_moov_chunk_offsets(moov_buf: bytearray, start: int, end: int, delta: int) -> None:
    for pos, hdr_len, box_size, btype in _iter_mp4_boxes(moov_buf, start, end):
        body_start = pos + hdr_len
        body_end = pos + box_size
        if btype in CONTAINER_ATOMS:
            _shift_moov_chunk_offsets(moov_buf, body_start, body_end, delta)
        elif btype == b"stco":
            if body_start + 8 <= body_end:
                count = struct.unpack_from(">I", moov_buf, body_start + 4)[0]
                off = body_start + 8
                for _ in range(count):
                    if off + 4 > body_end:
                        break
                    old_val = struct.unpack_from(">I", moov_buf, off)[0]
                    new_val = old_val + delta
                    if new_val > 0xFFFFFFFF:
                        raise OverflowError("stco chunk offset exceeds 4GB; use co64")
                    struct.pack_into(">I", moov_buf, off, new_val)
                    off += 4
        elif btype == b"co64":
            if body_start + 8 <= body_end:
                count = struct.unpack_from(">I", moov_buf, body_start + 4)[0]
                off = body_start + 8
                for _ in range(count):
                    if off + 8 > body_end:
                        break
                    old_val = struct.unpack_from(">Q", moov_buf, off)[0]
                    struct.pack_into(">Q", moov_buf, off, old_val + delta)
                    off += 8


def fix_mp4_faststart(mp4_path: Path) -> bool:
    """Relocate `moov` atom ahead of `mdat` for instant HTTP/browser seekability.

    Returns True if already faststart or successfully relocated.
    """
    mp4_path = Path(mp4_path)
    if not mp4_path.exists() or mp4_path.stat().st_size < 16:
        return False

    file_size = mp4_path.stat().st_size
    atoms: List[Tuple[int, int, int, bytes]] = []
    with open(mp4_path, "rb") as fp:
        pos = 0
        while pos + 8 <= file_size:
            fp.seek(pos)
            hdr = fp.read(16)
            if len(hdr) < 8:
                break
            size32, btype = struct.unpack_from(">I4s", hdr, 0)
            hdr_len = 8
            if size32 == 1:
                if len(hdr) < 16:
                    break
                box_size = struct.unpack_from(">Q", hdr, 8)[0]
                hdr_len = 16
            elif size32 == 0:
                box_size = file_size - pos
            else:
                box_size = size32
            if box_size < hdr_len or pos + box_size > file_size:
                break
            atoms.append((pos, hdr_len, box_size, btype))
            pos += box_size

    moov_entry = next((a for a in atoms if a[3] == b"moov"), None)
    mdat_entry = next((a for a in atoms if a[3] == b"mdat"), None)
    if moov_entry is None or mdat_entry is None:
        return False

    # Already faststart!
    if moov_entry[0] < mdat_entry[0]:
        return True

    moov_pos, moov_hdr_len, moov_size, _ = moov_entry
    with open(mp4_path, "rb") as fp:
        fp.seek(moov_pos)
        moov_buf = bytearray(fp.read(moov_size))

    try:
        _shift_moov_chunk_offsets(moov_buf, moov_hdr_len, len(moov_buf), delta=moov_size)
    except OverflowError:
        return False

    tmp_path = mp4_path.with_suffix(".faststart.tmp")
    with open(mp4_path, "rb") as src, open(tmp_path, "wb") as dst:
        # 1. Write all atoms preceding mdat (e.g., ftyp)
        insert_pos = mdat_entry[0]
        src.seek(0)
        _copy_range(src, dst, insert_pos)
        # 2. Insert patched moov right before mdat
        dst.write(moov_buf)
        # 3. Copy everything from mdat up to old moov
        src.seek(insert_pos)
        _copy_range(src, dst, moov_pos - insert_pos)
        # 4. Copy any trailing atoms after old moov
        after_moov = moov_pos + moov_size
        if after_moov < file_size:
            src.seek(after_moov)
            _copy_range(src, dst, file_size - after_moov)

    tmp_path.replace(mp4_path)
    return True


def _copy_range(src, dst, byte_count: int, chunk_size: int = 1024 * 1024) -> None:
    rem = byte_count
    while rem > 0:
        blk = src.read(min(chunk_size, rem))
        if not blk:
            break
        dst.write(blk)
        rem -= len(blk)


def inspect_mp4_container(mp4_path: Path) -> Dict[str, Any]:
    """Parse MP4 container atoms directly to verify faststart and exact sample count."""
    mp4_path = Path(mp4_path)
    if not mp4_path.exists() or mp4_path.stat().st_size < 16:
        return {"valid": False, "faststart": False, "num_frames": -1, "error": "missing_or_empty"}

    file_size = mp4_path.stat().st_size
    moov_pos = -1
    moov_size = 0
    mdat_pos = -1

    with open(mp4_path, "rb") as fp:
        pos = 0
        while pos + 8 <= file_size:
            fp.seek(pos)
            hdr = fp.read(16)
            if len(hdr) < 8:
                break
            size32, btype = struct.unpack_from(">I4s", hdr, 0)
            hdr_len = 8
            if size32 == 1:
                if len(hdr) < 16:
                    break
                box_size = struct.unpack_from(">Q", hdr, 8)[0]
                hdr_len = 16
            elif size32 == 0:
                box_size = file_size - pos
            else:
                box_size = size32
            if box_size < hdr_len or pos + box_size > file_size:
                break
            if btype == b"moov":
                moov_pos = pos
                moov_size = box_size
            elif btype == b"mdat" and mdat_pos < 0:
                mdat_pos = pos
            pos += box_size

        if moov_pos < 0 or mdat_pos < 0:
            return {"valid": False, "faststart": False, "num_frames": -1, "error": "missing_moov_or_mdat"}

        fp.seek(moov_pos)
        moov_bytes = fp.read(moov_size)

    frame_counts: List[int] = []

    def _scan_stsz(buf: bytes, start: int, end: int) -> None:
        for bpos, bhdr, bsize, btype in _iter_mp4_boxes(buf, start, end):
            bstart = bpos + bhdr
            bend = bpos + bsize
            if btype in CONTAINER_ATOMS:
                _scan_stsz(buf, bstart, bend)
            elif btype == b"stsz" and bstart + 12 <= bend:
                _, sample_count = struct.unpack_from(">II", buf, bstart + 4)
                frame_counts.append(int(sample_count))

    first_box = next(_iter_mp4_boxes(moov_bytes, 0, len(moov_bytes)), None)
    if first_box is None:
        return {"valid": False, "faststart": False, "num_frames": -1, "error": "corrupt_moov_header"}
    _, mhdr, _, _ = first_box
    _scan_stsz(moov_bytes, mhdr, len(moov_bytes))

    return {
        "valid": len(frame_counts) > 0,
        "faststart": moov_pos < mdat_pos,
        "num_frames": frame_counts[0] if frame_counts else -1,
        "file_size": file_size,
    }


class AsyncCameraVideoWriter:
    """Queued asynchronous video encoder guaranteeing exact T-frame lockstep."""

    def __init__(
        self,
        output_path: Path,
        width: int,
        height: int,
        fps: float = 5.0,
        preferred_backend: str = "auto",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.preferred_backend = preferred_backend

        self.frames_written: int = 0
        self.placeholder_frames: int = 0
        self.active_backend: str = "uninitialized"
        self._error: Optional[Exception] = None

        self._queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=64)
        self._cv2_writer: Any = None
        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._py_muxer: Optional[_PurePythonMp4Muxer] = None

        self._init_backend()
        self._worker = threading.Thread(
            target=self._encode_loop, name=f"vid-{self.output_path.stem}", daemon=True
        )
        self._worker.start()

    def _init_backend(self) -> None:
        pref = str(self.preferred_backend or "auto").strip().lower()

        # 1. Jetson GStreamer NVENC (aarch64 Linux)
        if pref in ("auto", "gstreamer_nvenc", "gstreamer_nvenc_mp4") and platform.machine().lower() in (
            "aarch64",
            "arm64",
        ):
            try:
                import cv2  # type: ignore

                gst_pipelines = [
                    (
                        "gstreamer_nvenc_mp4",
                        f"appsrc ! video/x-raw,format=BGR ! videoconvert ! video/x-raw,format=BGRx ! "
                        f"nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
                        f"nvv4l2h264enc insert-sps-pps=true iframeinterval=10 bitrate=4000000 ! "
                        f"h264parse ! mp4mux ! filesink location={self.output_path}",
                    ),
                    (
                        "gstreamer_nvenc",
                        f"appsrc ! videoconvert ! video/x-raw,format=BGRx ! "
                        f"nvvidconv ! nvv4l2h264enc insert-sps-pps=true iframeinterval=10 bitrate=4000000 ! "
                        f"h264parse ! qtmux ! filesink location={self.output_path}",
                    ),
                ]
                for backend_label, gst in gst_pipelines:
                    w = cv2.VideoWriter(gst, cv2.CAP_GSTREAMER, 0, self.fps, (self.width, self.height), True)
                    if w.isOpened():
                        self._cv2_writer = w
                        self.active_backend = backend_label
                        return
            except Exception:
                pass

        # 2. OpenCV VideoWriter
        if pref in ("auto", "opencv", "opencv_mp4", "gstreamer_nvenc", "gstreamer_nvenc_mp4"):
            try:
                import cv2  # type: ignore

                for fourcc_str in ("avc1", "mp4v"):
                    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
                    w = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height), True)
                    if w.isOpened():
                        self._cv2_writer = w
                        self.active_backend = f"opencv_{fourcc_str}"
                        return
            except Exception:
                pass

        # 3. FFmpeg subprocess pipe
        if pref in ("auto", "ffmpeg", "ffmpeg_mp4", "gstreamer_nvenc", "gstreamer_nvenc_mp4"):
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                try:
                    cmd = [
                        ffmpeg_bin,
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-vcodec",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        f"{self.width}x{self.height}",
                        "-r",
                        f"{self.fps}",
                        "-i",
                        "-",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-pix_fmt",
                        "yuv420p",
                        str(self.output_path),
                    ]
                    self._ffmpeg_proc = subprocess.Popen(
                        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    self.active_backend = "ffmpeg_libx264"
                    return
                except Exception:
                    self._ffmpeg_proc = None

        # 4. Pure-Python ISO-BMFF MP4 muxer (zero external dependency fallback)
        self._py_muxer = _PurePythonMp4Muxer(self.output_path, self.width, self.height, self.fps)
        self.active_backend = "builtin_mp4"

    def submit_frame(self, rgb_frame: Optional[np.ndarray]) -> None:
        if rgb_frame is None:
            self.placeholder_frames += 1
            self._queue.put(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        else:
            # Defer resizing (e.g. 1920x1080 -> 960x540) to the background encode thread
            self._queue.put(np.asarray(rgb_frame, dtype=np.uint8))

    def _encode_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                if item.shape[1] != self.width or item.shape[0] != self.height:
                    item = resize_rgb_nearest(item, self.width, self.height)
                if self._cv2_writer is not None:
                    # Convert RGB -> BGR for OpenCV
                    bgr = np.ascontiguousarray(item[:, :, ::-1])
                    self._cv2_writer.write(bgr)
                elif self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
                    self._ffmpeg_proc.stdin.write(np.ascontiguousarray(item).tobytes())
                elif self._py_muxer is not None:
                    self._py_muxer.write_rgb_frame(item)
                self.frames_written += 1
            except Exception as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def close(self) -> Dict[str, Any]:
        self._queue.put(None)
        self._worker.join(timeout=30.0)

        if self._cv2_writer is not None:
            self._cv2_writer.release()
            self._cv2_writer = None
        if self._ffmpeg_proc is not None:
            if self._ffmpeg_proc.stdin:
                try:
                    self._ffmpeg_proc.stdin.close()
                except Exception:
                    pass
            rc = self._ffmpeg_proc.wait(timeout=15.0)
            if rc != 0 and self._error is None:
                self._error = RuntimeError(f"ffmpeg exited with code {rc}")
            self._ffmpeg_proc = None
        if self._py_muxer is not None:
            self._py_muxer.close()
            self._py_muxer = None

        faststart_ok = fix_mp4_faststart(self.output_path)
        return {
            "storage_mode": "mp4",
            "backend": self.active_backend,
            "width": self.width,
            "height": self.height,
            "frames_written": self.frames_written,
            "placeholder_frames": self.placeholder_frames,
            "faststart": faststart_ok,
            "error": str(self._error) if self._error else "",
        }


class AsyncRawImageSequenceWriter:
    """Queued asynchronous writer saving uncompressed/lossless per-frame raw original images.

    Preserves each frame's native `(H, W, 3)` pixels without lossy video compression or forced
    resizing, while maintaining strict T-frame lockstep (`frame_000000.<ext>` .. `frame_{T-1:06d}.<ext>`).
    """

    def __init__(
        self,
        output_dir: Path,
        width: int,
        height: int,
        image_format: str = "bmp",
        rel_dir: str = "",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        fmt = str(image_format or "bmp").strip().lower().lstrip(".")
        if fmt not in ("bmp", "png"):
            raise ValueError(f"Unsupported raw image format: {image_format!r}")
        self.image_format = fmt
        self.rel_dir = rel_dir or f"images/{self.output_dir.name}"
        self.active_backend = f"raw_{self.image_format}"

        self.frames_written: int = 0
        self.placeholder_frames: int = 0
        self.total_bytes: int = 0
        self._observed_width: int = 0
        self._observed_height: int = 0
        self._error: Optional[Exception] = None

        self._queue: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=32)
        self._next_index: int = 0
        self._worker = threading.Thread(
            target=self._write_loop, name=f"img-{self.output_dir.name}", daemon=True
        )
        self._worker.start()

    def submit_frame(self, rgb_frame: Optional[np.ndarray]) -> None:
        idx = self._next_index
        self._next_index += 1
        if rgb_frame is None:
            self.placeholder_frames += 1
            h = self._observed_height or self.height
            w = self._observed_width or self.width
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            arr = np.asarray(rgb_frame, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            self._observed_height = int(arr.shape[0])
            self._observed_width = int(arr.shape[1])
            frame = np.ascontiguousarray(arr, dtype=np.uint8)
        self._queue.put((idx, frame))

    def _write_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            idx, frame = item
            try:
                if self.image_format == "bmp":
                    blob = encode_rgb_to_bmp(frame)
                else:
                    blob = encode_rgb_to_png(frame, compress_level=1)
                out_file = self.output_dir / f"frame_{idx:06d}.{self.image_format}"
                out_file.write_bytes(blob)
                self.frames_written += 1
                self.total_bytes += len(blob)
            except Exception as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def close(self) -> Dict[str, Any]:
        self._queue.put(None)
        self._worker.join(timeout=60.0)
        return {
            "storage_mode": "image_sequence",
            "backend": self.active_backend,
            "image_format": self.image_format,
            "dir": self.rel_dir,
            "filename_pattern": f"frame_{{index:06d}}.{self.image_format}",
            "width": self._observed_width or self.width,
            "height": self._observed_height or self.height,
            "frames_written": self.frames_written,
            "placeholder_frames": self.placeholder_frames,
            "total_bytes": self.total_bytes,
            "faststart": True,
            "error": str(self._error) if self._error else "",
        }


class AsyncKeyframeSampler:
    """Low-rate native-resolution keyframe extractor for downstream perception labeling (e.g. 1Hz 1080p)."""

    def __init__(
        self,
        keyframes_root: Path,
        interval_s: float = 1.0,
        jpeg_quality: int = 92,
    ) -> None:
        self.keyframes_root = Path(keyframes_root)
        self.interval_s = max(0.0, float(interval_s))
        self.jpeg_quality = max(50, min(98, int(jpeg_quality)))
        self._last_sample_ts: Optional[float] = None
        self.slots_sampled: int = 0
        self.images_written: int = 0
        self.dropped_slots: int = 0
        self.total_bytes: int = 0
        self.image_format: str = "jpg"
        self._entries_by_cam: Dict[str, List[Dict[str, Any]]] = {}
        self._error: Optional[Exception] = None

        self._queue: "queue.Queue[Optional[Tuple[int, float, Dict[str, np.ndarray]]]]" = queue.Queue(
            maxsize=32
        )
        self._worker: Optional[threading.Thread] = None
        if self.interval_s > 0.0:
            self.keyframes_root.mkdir(parents=True, exist_ok=True)
            self._worker = threading.Thread(
                target=self._write_loop, name="kf-sampler", daemon=True
            )
            self._worker.start()

    def maybe_submit_slot(
        self,
        frame_idx: int,
        slot_time: float,
        native_frames: Dict[str, np.ndarray],
    ) -> bool:
        if self.interval_s <= 0.0 or self._worker is None or not native_frames:
            return False
        if self._last_sample_ts is not None and (slot_time - self._last_sample_ts) < (
            self.interval_s - 1e-3
        ):
            return False

        self._last_sample_ts = float(slot_time)
        snapshot = {k: np.asarray(v, dtype=np.uint8) for k, v in native_frames.items() if v is not None}
        if not snapshot:
            return False
        try:
            self._queue.put_nowait((int(frame_idx), float(slot_time), snapshot))
            self.slots_sampled += 1
            return True
        except queue.Full:
            self.dropped_slots += 1
            return False

    def _write_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            frame_idx, slot_time, cam_frames = item
            try:
                for cam_name, rgb in cam_frames.items():
                    cam_dir = self.keyframes_root / cam_name
                    cam_dir.mkdir(parents=True, exist_ok=True)
                    blob = encode_rgb_to_jpeg(rgb, quality=self.jpeg_quality)
                    if blob is not None:
                        ext = "jpg"
                    else:
                        blob = encode_rgb_to_png(rgb, compress_level=1)
                        ext = "png"
                    self.image_format = ext
                    fname = f"frame_{frame_idx:06d}.{ext}"
                    out_file = cam_dir / fname
                    out_file.write_bytes(blob)
                    self.images_written += 1
                    self.total_bytes += len(blob)
                    self._entries_by_cam.setdefault(cam_name, []).append(
                        {
                            "frame_idx": frame_idx,
                            "timestamp": round(slot_time, 6),
                            "file": f"keyframes/{cam_name}/{fname}",
                            "width": int(rgb.shape[1]),
                            "height": int(rgb.shape[0]),
                        }
                    )
            except Exception as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def close(self) -> Dict[str, Any]:
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=30.0)
            self._worker = None

        per_cam_counts = {k: len(v) for k, v in self._entries_by_cam.items()}
        if self.images_written > 0:
            index_payload = {
                "interval_s": self.interval_s,
                "image_format": self.image_format,
                "slots_sampled": self.slots_sampled,
                "images_written": self.images_written,
                "cameras": self._entries_by_cam,
            }
            (self.keyframes_root / "index.json").write_text(
                json.dumps(index_payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        elif self.keyframes_root.exists():
            shutil.rmtree(self.keyframes_root, ignore_errors=True)

        return {
            "enabled": self.interval_s > 0.0,
            "interval_s": self.interval_s,
            "dir": "keyframes" if self.images_written > 0 else "",
            "image_format": self.image_format if self.images_written > 0 else "",
            "slots_sampled": self.slots_sampled,
            "images_written": self.images_written,
            "dropped_slots": self.dropped_slots,
            "total_bytes": self.total_bytes,
            "camera_counts": per_cam_counts,
            "error": str(self._error) if self._error else "",
        }
