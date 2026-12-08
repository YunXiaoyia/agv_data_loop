"""Micro-batched Zarr v2 episode writer & reader with zero-pip-dependency fallback.

Writes genuine Zarr v2 DirectoryStore layouts (.zgroup, .zattrs, .zarray, zlib chunks)
that are 100% readable by `zarr.open()` in training pipelines AND readable offline
even when the `zarr` Python package is not installed on the target machine.
"""

from __future__ import annotations

import json
import queue
import threading
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _numpy_dtype_to_zarr_str(dt: np.dtype) -> str:
    dt = np.dtype(dt)
    if dt.itemsize == 1:
        return f"|{dt.kind}{dt.itemsize}"
    endian = "<" if dt.byteorder in ("<", "=") else ">"
    return f"{endian}{dt.kind}{dt.itemsize}"


def _ensure_zgroup(dir_path: Path, attrs: Optional[Dict[str, Any]] = None) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    zgroup = dir_path / ".zgroup"
    if not zgroup.exists():
        zgroup.write_text(json.dumps({"zarr_format": 2}, indent=2), encoding="utf-8")
    if attrs is not None:
        (dir_path / ".zattrs").write_text(
            json.dumps(attrs, ensure_ascii=False, indent=2), encoding="utf-8"
        )


class _ChunkedZarrV2ArrayWriter:
    """Streaming Zarr v2 array writer flushing full chunks once and updating tail chunk on flush/close."""

    def __init__(
        self,
        array_dir: Path,
        dtype: Any,
        row_width: Optional[int],
        chunk_rows: int = 1024,
        zlib_level: int = 1,
    ) -> None:
        self.array_dir = array_dir
        self.array_dir.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype).newbyteorder("<") if np.dtype(dtype).itemsize > 1 else np.dtype(dtype)
        self.row_width = row_width  # None for 1D (T,), int D for 2D (T, D)
        self.chunk_rows = max(1, int(chunk_rows))
        self.zlib_level = int(zlib_level)

        self.flushed_full_chunks: int = 0
        self.total_rows: int = 0
        self._tail_blocks: List[np.ndarray] = []
        self._tail_rows: int = 0

    def append_rows(self, arr: np.ndarray) -> None:
        a = np.asarray(arr, dtype=self.dtype)
        if self.row_width is None:
            a = a.reshape(-1)
        else:
            if a.size == 0:
                a = a.reshape(0, self.row_width)
            else:
                a = a.reshape(-1, self.row_width)
        n = int(a.shape[0])
        if n == 0:
            return

        self._tail_blocks.append(np.ascontiguousarray(a))
        self._tail_rows += n
        self.total_rows += n

        if self._tail_rows >= self.chunk_rows:
            self._flush_completed_chunks()

    def _concat_tail(self) -> np.ndarray:
        if not self._tail_blocks:
            if self.row_width is None:
                return np.empty((0,), dtype=self.dtype)
            return np.empty((0, self.row_width), dtype=self.dtype)
        if len(self._tail_blocks) == 1:
            return self._tail_blocks[0]
        merged = np.concatenate(self._tail_blocks, axis=0)
        self._tail_blocks = [merged]
        return merged

    def _write_chunk_file(self, chunk_index: int, chunk_data: np.ndarray) -> None:
        if self.row_width is None:
            padded = np.zeros((self.chunk_rows,), dtype=self.dtype)
            padded[: chunk_data.shape[0]] = chunk_data
            chunk_name = f"{chunk_index}"
        else:
            padded = np.zeros((self.chunk_rows, self.row_width), dtype=self.dtype)
            padded[: chunk_data.shape[0], :] = chunk_data
            chunk_name = f"{chunk_index}.0"

        compressed = zlib.compress(padded.tobytes("C"), level=self.zlib_level)
        target = self.array_dir / chunk_name
        tmp = self.array_dir / f".{chunk_name}.tmp"
        tmp.write_bytes(compressed)
        tmp.replace(target)

    def _write_zarray_metadata(self) -> None:
        if self.row_width is None:
            shape = [int(self.total_rows)]
            chunks = [int(self.chunk_rows)]
        else:
            shape = [int(self.total_rows), int(self.row_width)]
            chunks = [int(self.chunk_rows), int(self.row_width)]

        meta = {
            "chunks": chunks,
            "compressor": {"id": "zlib", "level": self.zlib_level},
            "dtype": _numpy_dtype_to_zarr_str(self.dtype),
            "fill_value": 0,
            "filters": None,
            "order": "C",
            "shape": shape,
            "zarr_format": 2,
        }
        tmp = self.array_dir / ".zarray.tmp"
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tmp.replace(self.array_dir / ".zarray")

    def _flush_completed_chunks(self) -> None:
        tail = self._concat_tail()
        offset = 0
        while (tail.shape[0] - offset) >= self.chunk_rows:
            block = tail[offset : offset + self.chunk_rows]
            self._write_chunk_file(self.flushed_full_chunks, block)
            self.flushed_full_chunks += 1
            offset += self.chunk_rows

        rem = tail[offset:]
        self._tail_blocks = [rem] if rem.shape[0] > 0 else []
        self._tail_rows = int(rem.shape[0])

    def flush(self) -> None:
        if self._tail_rows >= self.chunk_rows:
            self._flush_completed_chunks()
        if self._tail_rows > 0:
            tail = self._concat_tail()
            self._write_chunk_file(self.flushed_full_chunks, tail)
        self._write_zarray_metadata()


def write_static_zarr_v2_array(
    array_dir: Path,
    data: np.ndarray,
    chunk_rows: int = 1024,
    zlib_level: int = 1,
) -> None:
    arr = np.asarray(data)
    row_width = None if arr.ndim == 1 else int(arr.shape[1])
    writer = _ChunkedZarrV2ArrayWriter(
        array_dir=array_dir,
        dtype=arr.dtype,
        row_width=row_width,
        chunk_rows=chunk_rows,
        zlib_level=zlib_level,
    )
    writer.append_rows(arr)
    writer.flush()


def read_zarr_array(array_dir: Path) -> np.ndarray:
    """Read a Zarr v2 array directory using `zarr` if installed, else pure-Python Zarr v2 reader."""
    try:
        import zarr  # type: ignore

        return np.asarray(zarr.open(str(array_dir), mode="r")[:])
    except Exception:
        pass

    zarray_file = array_dir / ".zarray"
    if not zarray_file.exists():
        raise FileNotFoundError(f"Missing .zarray in {array_dir}")

    meta = json.loads(zarray_file.read_text(encoding="utf-8"))
    shape: List[int] = [int(x) for x in meta["shape"]]
    chunks: List[int] = [int(x) for x in meta["chunks"]]
    dtype = np.dtype(meta["dtype"])
    compressor = meta.get("compressor")
    sep = meta.get("dimension_separator", ".")

    if len(shape) == 1:
        total = shape[0]
        if total == 0:
            return np.empty((0,), dtype=dtype)
        c0 = chunks[0]
        n_chunks = (total + c0 - 1) // c0
        out = np.zeros((n_chunks * c0,), dtype=dtype)
        for idx in range(n_chunks):
            cfile = array_dir / f"{idx}"
            if cfile.exists():
                raw = cfile.read_bytes()
                if compressor and compressor.get("id") == "zlib":
                    raw = zlib.decompress(raw)
                arr_chunk = np.frombuffer(raw, dtype=dtype)
                out[idx * c0 : idx * c0 + len(arr_chunk)] = arr_chunk
        return out[:total]

    if len(shape) == 2:
        t_len, d_len = shape
        if t_len == 0:
            return np.empty((0, d_len), dtype=dtype)
        c0, c1 = chunks
        if c1 != d_len:
            raise ValueError(f"Unsupported 2D column chunking {chunks} for shape {shape}")
        n_chunks = (t_len + c0 - 1) // c0
        out = np.zeros((n_chunks * c0, d_len), dtype=dtype)
        for idx in range(n_chunks):
            cfile = array_dir / f"{idx}{sep}0"
            if cfile.exists():
                raw = cfile.read_bytes()
                if compressor and compressor.get("id") == "zlib":
                    raw = zlib.decompress(raw)
                arr_chunk = np.frombuffer(raw, dtype=dtype).reshape(-1, d_len)
                out[idx * c0 : idx * c0 + arr_chunk.shape[0], :] = arr_chunk
        return out[:t_len, :]

    raise ValueError(f"Unsupported Zarr array ndim={len(shape)} in {array_dir}")


class EpisodeZarrWriter:
    """Micro-batched Zarr v2 writer for synchronized AGV multimodal telemetry & LiDAR point clouds."""

    STATE_DIMS = {
        "chassis": 5,       # [steering_deg, speed_mps(signed), throttle_pct, brake_mpa, gear(0=P,1=R,2=N,3=D)]
        "arm": 6,           # [height_m, pitch_raw, clamp_m, lateral_m, left_travel_m, right_travel_m]
        "action_cmd": 13,   # [steer_deg, speed_mps(signed), brake_mpa, gear, fork_mode, height_m, tilt_mode, tilt_raw, clamp_mode, clamp_m, lat_mode, lat_m, wire_enable]
        "imu": 10,          # [wx, wy, wz (rad/s), ax, ay, az (m/s^2), roll, pitch, heading (deg), status]
        "rtk": 10,          # [lat, lon, alt, vel_e, vel_n, vel_u, std_e, std_n, sats, status]
        "localization": 5,  # [map_x, map_y, map_z (m), yaw_deg, speed_mps]
    }

    def __init__(
        self,
        zarr_path: Path,
        enabled_states: Sequence[str],
        lidar_names: Sequence[str],
        flush_every_frames: int = 25,
        attrs: Optional[Dict[str, Any]] = None,
        enable_raw_streams: bool = True,
        lidar_dtype: str = "float16",
        raw_can_channels: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        self.zarr_path = Path(zarr_path)
        self.enabled_states = list(enabled_states)
        self.lidar_names = list(lidar_names)
        self.flush_every_frames = max(1, int(flush_every_frames))
        self.enable_raw_streams = bool(enable_raw_streams)
        norm_ld = str(lidar_dtype or "float16").strip().lower()
        if norm_ld not in ("float16", "float32"):
            raise ValueError(f"Unsupported lidar_dtype: {lidar_dtype!r}")
        self.lidar_dtype_name: str = norm_ld
        self._lidar_np_dtype = np.dtype(np.float16 if norm_ld == "float16" else np.float32)
        self.num_frames: int = 0
        self._unflushed_frames: int = 0
        self._closed: bool = False

        _ensure_zgroup(self.zarr_path, attrs=attrs or {"schema_version": "agv_data_loop_v1"})
        _ensure_zgroup(self.zarr_path / "context")
        if self.lidar_names:
            _ensure_zgroup(self.zarr_path / "lidars")

        self._ts_writer = _ChunkedZarrV2ArrayWriter(
            self.zarr_path / "timestamps", dtype=np.float64, row_width=None, chunk_rows=1024
        )
        self._state_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        for sname in self.enabled_states:
            dim = self.STATE_DIMS[sname]
            self._state_writers[sname] = _ChunkedZarrV2ArrayWriter(
                self.zarr_path / sname, dtype=np.float32, row_width=dim, chunk_rows=1024
            )

        self._lidar_data_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._lidar_len_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        lidar_zlib_level = 3 if self._lidar_np_dtype == np.float16 else 1
        for lname in self.lidar_names:
            ldir = self.zarr_path / "lidars" / lname
            _ensure_zgroup(ldir)
            self._lidar_data_writers[lname] = _ChunkedZarrV2ArrayWriter(
                ldir / "lidar_data",
                dtype=self._lidar_np_dtype,
                row_width=4,
                chunk_rows=65536,
                zlib_level=lidar_zlib_level,
            )
            self._lidar_len_writers[lname] = _ChunkedZarrV2ArrayWriter(
                ldir / "lidar_len", dtype=np.int32, row_width=None, chunk_rows=1024
            )

        self._raw_ts_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._raw_data_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._raw_chassis_ctx_writer: Optional[_ChunkedZarrV2ArrayWriter] = None
        self.raw_stream_counts: Dict[str, int] = {}
        self._raw_batch_ts: Dict[str, List[float]] = {}
        self._raw_batch_data: Dict[str, List[np.ndarray]] = {}
        self._raw_batch_chassis_ctx: List[List[int]] = []

        if self.enable_raw_streams and self.enabled_states:
            raw_root = self.zarr_path / "raw_streams"
            _ensure_zgroup(raw_root)
            for sname in self.enabled_states:
                sdir = raw_root / sname
                _ensure_zgroup(sdir)
                dim = self.STATE_DIMS[sname]
                self._raw_ts_writers[sname] = _ChunkedZarrV2ArrayWriter(
                    sdir / "timestamps", dtype=np.float64, row_width=None, chunk_rows=4096
                )
                self._raw_data_writers[sname] = _ChunkedZarrV2ArrayWriter(
                    sdir / "data", dtype=np.float32, row_width=dim, chunk_rows=4096
                )
                if sname == "chassis":
                    self._raw_chassis_ctx_writer = _ChunkedZarrV2ArrayWriter(
                        sdir / "context", dtype=np.int8, row_width=3, chunk_rows=4096
                    )
                self.raw_stream_counts[sname] = 0
                self._raw_batch_ts[sname] = []
                self._raw_batch_data[sname] = []

        # Optional lossless unfiltered SocketCAN sidecar (`data.zarr/raw_can/<channel>`)
        self._raw_can_specs: Dict[str, Dict[str, Any]] = {}
        self._raw_can_ts_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._raw_can_id_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._raw_can_dlc_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self._raw_can_data_writers: Dict[str, _ChunkedZarrV2ArrayWriter] = {}
        self.raw_can_counts: Dict[str, int] = {}
        self._raw_can_unique_ids: Dict[str, set] = {}
        self._raw_can_batch_ts: Dict[str, List[float]] = {}
        self._raw_can_batch_id: Dict[str, List[int]] = {}
        self._raw_can_batch_dlc: Dict[str, List[int]] = {}
        self._raw_can_batch_data: Dict[str, List[bytes]] = {}

        if raw_can_channels:
            raw_can_root = self.zarr_path / "raw_can"
            _ensure_zgroup(raw_can_root, attrs={"format": "socketcan_raw_v1", "unfiltered": True})
            for spec in raw_can_channels:
                ch = str(spec.get("channel") or "").strip()
                if not ch or ch in self._raw_can_specs:
                    continue
                self._raw_can_specs[ch] = dict(spec)
                cdir = raw_can_root / ch
                _ensure_zgroup(
                    cdir,
                    attrs={
                        "channel": ch,
                        "roles": list(spec.get("roles", [])),
                        "bitrate": int(spec.get("bitrate", 0)),
                        "protocol": str(spec.get("protocol", "")),
                        "unfiltered": True,
                    },
                )
                self._raw_can_ts_writers[ch] = _ChunkedZarrV2ArrayWriter(
                    cdir / "timestamps", dtype=np.float64, row_width=None, chunk_rows=4096
                )
                self._raw_can_id_writers[ch] = _ChunkedZarrV2ArrayWriter(
                    cdir / "can_id", dtype=np.uint32, row_width=None, chunk_rows=4096
                )
                self._raw_can_dlc_writers[ch] = _ChunkedZarrV2ArrayWriter(
                    cdir / "dlc", dtype=np.uint8, row_width=None, chunk_rows=4096
                )
                self._raw_can_data_writers[ch] = _ChunkedZarrV2ArrayWriter(
                    cdir / "data", dtype=np.uint8, row_width=8, chunk_rows=4096
                )
                self.raw_can_counts[ch] = 0
                self._raw_can_unique_ids[ch] = set()
                self._raw_can_batch_ts[ch] = []
                self._raw_can_batch_id[ch] = []
                self._raw_can_batch_dlc[ch] = []
                self._raw_can_batch_data[ch] = []

        self._batch_ts: List[float] = []
        self._batch_states: Dict[str, List[np.ndarray]] = {s: [] for s in self.enabled_states}
        self._batch_lidar_pts: Dict[str, List[np.ndarray]] = {l: [] for l in self.lidar_names}
        self._batch_lidar_lens: Dict[str, List[int]] = {l: [] for l in self.lidar_names}

        # Asynchronous background compression & disk-flush worker so zlib never stalls the alignment loop
        self._io_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=4)
        self._io_error: Optional[Exception] = None
        self._io_thread = threading.Thread(
            target=self._io_worker_loop,
            name=f"zarr-io-{self.zarr_path.parent.name[:16]}",
            daemon=True,
        )
        self._io_thread.start()

    def _io_worker_loop(self) -> None:
        while True:
            payload = self._io_queue.get()
            if payload is None:
                self._io_queue.task_done()
                break
            try:
                self._write_batch_payload(payload)
            except Exception as exc:
                self._io_error = exc
            finally:
                self._io_queue.task_done()

    def _write_batch_payload(self, payload: Dict[str, Any]) -> None:
        batch_ts: List[float] = payload["ts"]
        batch_states: Dict[str, List[np.ndarray]] = payload["states"]
        batch_lidar_lens: Dict[str, List[int]] = payload["lidar_lens"]
        batch_lidar_pts: Dict[str, List[np.ndarray]] = payload["lidar_pts"]
        raw_ts: Dict[str, List[float]] = payload["raw_ts"]
        raw_data: Dict[str, List[np.ndarray]] = payload["raw_data"]
        raw_ctx: List[List[int]] = payload["raw_ctx"]
        raw_can_ts: Dict[str, List[float]] = payload.get("raw_can_ts") or {}
        raw_can_id: Dict[str, List[int]] = payload.get("raw_can_id") or {}
        raw_can_dlc: Dict[str, List[int]] = payload.get("raw_can_dlc") or {}
        raw_can_data: Dict[str, List[bytes]] = payload.get("raw_can_data") or {}

        if batch_ts:
            self._ts_writer.append_rows(np.asarray(batch_ts, dtype=np.float64))
            self._ts_writer.flush()

            for sname, writer in self._state_writers.items():
                rows = np.stack(batch_states[sname], axis=0)
                writer.append_rows(rows)
                writer.flush()

            for lname in self.lidar_names:
                lens = np.asarray(batch_lidar_lens[lname], dtype=np.int32)
                self._lidar_len_writers[lname].append_rows(lens)
                self._lidar_len_writers[lname].flush()

                pts_list = batch_lidar_pts[lname]
                if pts_list:
                    cat_pts = np.concatenate(pts_list, axis=0)
                    self._lidar_data_writers[lname].append_rows(cat_pts)
                self._lidar_data_writers[lname].flush()

        if self.enable_raw_streams:
            for sname, ts_writer in self._raw_ts_writers.items():
                ts_list = raw_ts.get(sname)
                data_list = raw_data.get(sname)
                if ts_list and data_list:
                    ts_writer.append_rows(np.asarray(ts_list, dtype=np.float64))
                    ts_writer.flush()

                    self._raw_data_writers[sname].append_rows(np.stack(data_list, axis=0))
                    self._raw_data_writers[sname].flush()

                    if sname == "chassis" and self._raw_chassis_ctx_writer is not None and raw_ctx:
                        self._raw_chassis_ctx_writer.append_rows(
                            np.asarray(raw_ctx, dtype=np.int8)
                        )
                        self._raw_chassis_ctx_writer.flush()

        for ch, ts_writer in self._raw_can_ts_writers.items():
            ts_list = raw_can_ts.get(ch)
            if ts_list:
                ts_writer.append_rows(np.asarray(ts_list, dtype=np.float64))
                ts_writer.flush()
                self._raw_can_id_writers[ch].append_rows(
                    np.asarray(raw_can_id[ch], dtype=np.uint32)
                )
                self._raw_can_id_writers[ch].flush()
                self._raw_can_dlc_writers[ch].append_rows(
                    np.asarray(raw_can_dlc[ch], dtype=np.uint8)
                )
                self._raw_can_dlc_writers[ch].flush()
                buf_bytes = b"".join(raw_can_data[ch])
                arr_u8 = np.frombuffer(buf_bytes, dtype=np.uint8).reshape(-1, 8)
                self._raw_can_data_writers[ch].append_rows(arr_u8)
                self._raw_can_data_writers[ch].flush()

    def _enqueue_current_batches(self) -> None:
        has_aligned = self._unflushed_frames > 0
        has_raw = self.enable_raw_streams and any(self._raw_batch_ts[s] for s in self._raw_batch_ts)
        has_raw_can = any(self._raw_can_batch_ts[ch] for ch in self._raw_can_batch_ts)
        if not has_aligned and not has_raw and not has_raw_can:
            return

        payload = {
            "ts": self._batch_ts,
            "states": self._batch_states,
            "lidar_lens": self._batch_lidar_lens,
            "lidar_pts": self._batch_lidar_pts,
            "raw_ts": self._raw_batch_ts,
            "raw_data": self._raw_batch_data,
            "raw_ctx": self._raw_batch_chassis_ctx,
            "raw_can_ts": self._raw_can_batch_ts,
            "raw_can_id": self._raw_can_batch_id,
            "raw_can_dlc": self._raw_can_batch_dlc,
            "raw_can_data": self._raw_can_batch_data,
        }
        self._batch_ts = []
        self._batch_states = {s: [] for s in self.enabled_states}
        self._batch_lidar_pts = {l: [] for l in self.lidar_names}
        self._batch_lidar_lens = {l: [] for l in self.lidar_names}
        self._raw_batch_ts = {s: [] for s in self._raw_ts_writers}
        self._raw_batch_data = {s: [] for s in self._raw_data_writers}
        self._raw_batch_chassis_ctx = []
        self._raw_can_batch_ts = {ch: [] for ch in self._raw_can_ts_writers}
        self._raw_can_batch_id = {ch: [] for ch in self._raw_can_id_writers}
        self._raw_can_batch_dlc = {ch: [] for ch in self._raw_can_dlc_writers}
        self._raw_can_batch_data = {ch: [] for ch in self._raw_can_data_writers}
        self._unflushed_frames = 0

        self._io_queue.put(payload)

    def append_raw_samples(self, sname: str, samples: Sequence[Tuple[float, Any]]) -> None:
        """Buffer high-rate unaligned samples for `data.zarr/raw_streams/<sname>`."""
        if not self.enable_raw_streams or self._closed or sname not in self._raw_data_writers or not samples:
            return
        dim = self.STATE_DIMS[sname]
        for ts, payload in samples:
            if sname == "chassis" and isinstance(payload, dict):
                vec = payload.get("vector")
                ctx = payload.get("context") or {}
                dm = int(ctx.get("drive_mode", -1))
                es = 1 if int(ctx.get("e_stop", 0)) != 0 else 0
                ft = 1 if int(ctx.get("fault", 0)) != 0 else 0
                self._raw_batch_chassis_ctx.append([dm, es, ft])
            else:
                vec = payload
                if sname == "chassis":
                    self._raw_batch_chassis_ctx.append([-1, 0, 0])

            arr = (
                np.full((dim,), np.nan, dtype=np.float32)
                if vec is None
                else np.asarray(vec, dtype=np.float32).reshape(dim)
            )
            self._raw_batch_ts[sname].append(float(ts))
            self._raw_batch_data[sname].append(arr)
            self.raw_stream_counts[sname] += 1

    def flush_raw_streams(self, force_empty_headers: bool = False) -> None:
        if not self.enable_raw_streams:
            return
        for sname, ts_writer in self._raw_ts_writers.items():
            ts_list = self._raw_batch_ts[sname]
            data_list = self._raw_batch_data[sname]
            if ts_list:
                ts_writer.append_rows(np.asarray(ts_list, dtype=np.float64))
                ts_writer.flush()
                ts_list.clear()

                self._raw_data_writers[sname].append_rows(np.stack(data_list, axis=0))
                self._raw_data_writers[sname].flush()
                data_list.clear()

                if sname == "chassis" and self._raw_chassis_ctx_writer is not None and self._raw_batch_chassis_ctx:
                    self._raw_chassis_ctx_writer.append_rows(
                        np.asarray(self._raw_batch_chassis_ctx, dtype=np.int8)
                    )
                    self._raw_chassis_ctx_writer.flush()
                    self._raw_batch_chassis_ctx.clear()
            elif force_empty_headers and ts_writer.total_rows == 0:
                ts_writer.flush()
                self._raw_data_writers[sname].flush()
                if sname == "chassis" and self._raw_chassis_ctx_writer is not None:
                    self._raw_chassis_ctx_writer.flush()

    def append_raw_can_frames(
        self, channel: str, frames: Sequence[Tuple[float, int, int, bytes]]
    ) -> None:
        """Buffer lossless unfiltered SocketCAN frames for `data.zarr/raw_can/<channel>`."""
        if self._closed or channel not in self._raw_can_ts_writers or not frames:
            return
        b_ts = self._raw_can_batch_ts[channel]
        b_id = self._raw_can_batch_id[channel]
        b_dlc = self._raw_can_batch_dlc[channel]
        b_data = self._raw_can_batch_data[channel]
        uniq = self._raw_can_unique_ids[channel]
        for ts, cid, dlc, data8 in frames:
            b_ts.append(float(ts))
            cid_u32 = int(cid) & 0xFFFFFFFF
            b_id.append(cid_u32)
            b_dlc.append(min(8, max(0, int(dlc))))
            b_data.append(data8 if len(data8) == 8 else bytes(data8[:8]).ljust(8, b"\x00"))
            uniq.add(cid_u32)
        self.raw_can_counts[channel] += len(frames)

    def flush_raw_can(self, force_empty_headers: bool = False) -> None:
        for ch, ts_writer in self._raw_can_ts_writers.items():
            ts_list = self._raw_can_batch_ts[ch]
            if ts_list:
                ts_writer.append_rows(np.asarray(ts_list, dtype=np.float64))
                ts_writer.flush()
                ts_list.clear()

                self._raw_can_id_writers[ch].append_rows(
                    np.asarray(self._raw_can_batch_id[ch], dtype=np.uint32)
                )
                self._raw_can_id_writers[ch].flush()
                self._raw_can_batch_id[ch].clear()

                self._raw_can_dlc_writers[ch].append_rows(
                    np.asarray(self._raw_can_batch_dlc[ch], dtype=np.uint8)
                )
                self._raw_can_dlc_writers[ch].flush()
                self._raw_can_batch_dlc[ch].clear()

                buf_bytes = b"".join(self._raw_can_batch_data[ch])
                arr_u8 = np.frombuffer(buf_bytes, dtype=np.uint8).reshape(-1, 8)
                self._raw_can_data_writers[ch].append_rows(arr_u8)
                self._raw_can_data_writers[ch].flush()
                self._raw_can_batch_data[ch].clear()
            elif force_empty_headers and ts_writer.total_rows == 0:
                ts_writer.flush()
                self._raw_can_id_writers[ch].flush()
                self._raw_can_dlc_writers[ch].flush()
                self._raw_can_data_writers[ch].flush()

    def raw_can_summary(self) -> Dict[str, Any]:
        if not self._raw_can_specs:
            return {"enabled": False, "channels": {}, "total_frames": 0}
        channels_info: Dict[str, Any] = {}
        total = 0
        for ch, spec in self._raw_can_specs.items():
            cnt = int(self.raw_can_counts.get(ch, 0))
            total += cnt
            uids = sorted(self._raw_can_unique_ids.get(ch, set()))
            channels_info[ch] = {
                "roles": list(spec.get("roles", [])),
                "bitrate": int(spec.get("bitrate", 0)),
                "protocol": str(spec.get("protocol", "")),
                "frames": cnt,
                "unique_ids": [f"0x{cid:03X}" for cid in uids],
            }
        return {"enabled": True, "unfiltered": True, "channels": channels_info, "total_frames": total}

    def append_frame(
        self,
        timestamp: float,
        state_vectors: Dict[str, Optional[np.ndarray]],
        lidar_clouds: Dict[str, Optional[np.ndarray]],
    ) -> None:
        if self._closed:
            raise RuntimeError("Cannot append to closed EpisodeZarrWriter")

        self._batch_ts.append(float(timestamp))

        for sname in self.enabled_states:
            dim = self.STATE_DIMS[sname]
            vec = state_vectors.get(sname)
            if vec is None:
                arr = np.full((dim,), np.nan, dtype=np.float32)
            else:
                arr = np.asarray(vec, dtype=np.float32).reshape(dim)
            self._batch_states[sname].append(arr)

        for lname in self.lidar_names:
            pts = lidar_clouds.get(lname)
            if pts is None or len(pts) == 0:
                self._batch_lidar_lens[lname].append(0)
            else:
                pts_f32 = np.asarray(pts, dtype=np.float32).reshape(-1, 4)
                if self._lidar_np_dtype == np.float16:
                    # Guard against extreme sensor glitch outliers (>65504) turning into Inf in float16
                    pts_arr = np.clip(pts_f32, -65500.0, 65500.0).astype(np.float16)
                else:
                    pts_arr = pts_f32
                self._batch_lidar_pts[lname].append(pts_arr)
                self._batch_lidar_lens[lname].append(int(pts_arr.shape[0]))

        self.num_frames += 1
        self._unflushed_frames += 1

        if self._unflushed_frames >= self.flush_every_frames:
            self.flush_microbatch()

    def flush_microbatch(self) -> None:
        if self._unflushed_frames == 0:
            return
        self._enqueue_current_batches()

    def write_context_arrays(self, context_arrays: Dict[str, np.ndarray]) -> None:
        ctx_dir = self.zarr_path / "context"
        _ensure_zgroup(ctx_dir)
        for name, arr in context_arrays.items():
            write_static_zarr_v2_array(ctx_dir / name, np.asarray(arr, dtype=np.int8), chunk_rows=1024)

    def close(self, context_arrays: Optional[Dict[str, np.ndarray]] = None) -> None:
        if self._closed:
            return
        self._enqueue_current_batches()
        self._io_queue.put(None)
        if self._io_thread.is_alive():
            self._io_thread.join(timeout=60.0)
        if self._io_error is not None:
            err = self._io_error
            self._io_error = None
            raise err

        if self.num_frames == 0:
            self._ts_writer.flush()
            for w in self._state_writers.values():
                w.flush()
            for lname in self.lidar_names:
                self._lidar_len_writers[lname].flush()
                self._lidar_data_writers[lname].flush()
        self.flush_raw_streams(force_empty_headers=True)
        self.flush_raw_can(force_empty_headers=True)
        if context_arrays is not None:
            self.write_context_arrays(context_arrays)
        self._closed = True
