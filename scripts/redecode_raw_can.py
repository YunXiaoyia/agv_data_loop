"""Offline lossless raw CAN inspector, candump exporter, and episode re-decoder.

Reads unfiltered SocketCAN frames stored in `<episode>/data.zarr/raw_can/<channel>/`
and allows:
  1. `--inspect-only`: inspect channels, frame counts, Hz, and every captured CAN ID + sample hex.
  2. `--export-candump <out.log>`: export standard Linux `candump -l` ASCII log for `canplayer`/Wireshark.
  3. Re-decoding CAN protocols (e.g., fixing `huace_ins` -> `huace_ins_le`, switching `jiabao_old` <->
     `jiabao_new`, updating `fork_wheel_offset_mm`/`clamp_base_mm`/`world_origin_utm`, or using a custom
     DBC) and rebuilding `data.zarr/{chassis,arm,action_cmd,imu,rtk,localization}`, `raw_streams/`,
     and `context/` while preserving videos, LiDARs, keyframes, calibration, and lossless `raw_can/`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agv_data_loop.collectors.can_chassis import ChassisCanCollector
from agv_data_loop.collectors.can_ins_rtk import InsRtkCanCollector
from agv_data_loop.collectors.can_utils import CAN_EFF_FLAG, CAN_EFF_MASK
from agv_data_loop.config import CanChassisConfig, CanInsConfig, load_config
from agv_data_loop.core.context_tracker import DrivingContextTracker
from agv_data_loop.core.ring_buffer import SensorRingBuffer
from agv_data_loop.core.validator import validate_episode
from agv_data_loop.core.zarr_writer import (
    EpisodeZarrWriter,
    _ensure_zgroup,
    read_zarr_array,
    write_static_zarr_v2_array,
)


def load_raw_can_channels(episode_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all raw CAN channel arrays and `.zattrs` from `<episode>/data.zarr/raw_can/`."""
    raw_can_root = Path(episode_dir) / "data.zarr" / "raw_can"
    if not raw_can_root.is_dir():
        raise FileNotFoundError(f"Episode has no lossless raw CAN directory: {raw_can_root}")

    channels: Dict[str, Dict[str, Any]] = {}
    for cdir in sorted(raw_can_root.iterdir()):
        if not cdir.is_dir() or cdir.name.startswith("."):
            continue
        attrs_file = cdir / ".zattrs"
        attrs = json.loads(attrs_file.read_text(encoding="utf-8")) if attrs_file.is_file() else {}
        ts = read_zarr_array(cdir / "timestamps").astype(np.float64, copy=False)
        cids = read_zarr_array(cdir / "can_id").astype(np.uint32, copy=False)
        dlc = read_zarr_array(cdir / "dlc").astype(np.uint8, copy=False)
        data = read_zarr_array(cdir / "data").astype(np.uint8, copy=False)
        channels[cdir.name] = {
            "attrs": attrs,
            "timestamps": ts,
            "can_id": cids,
            "dlc": dlc,
            "data": data,
        }
    return channels


def inspect_raw_can(episode_dir: Path) -> Dict[str, Any]:
    """Build a human- and JSON-friendly summary of every raw CAN channel and CAN ID."""
    channels = load_raw_can_channels(episode_dir)
    out: Dict[str, Any] = {"episode_dir": str(episode_dir), "channels": {}}
    for ch, blk in channels.items():
        ts = blk["timestamps"]
        cids = blk["can_id"]
        dlc = blk["dlc"]
        data = blk["data"]
        n = int(len(ts))
        dur = float(ts[-1] - ts[0]) if n >= 2 else 0.0
        id_stats: Dict[str, Any] = {}
        if n > 0:
            uniq_ids, first_idx, counts = np.unique(cids, return_index=True, return_counts=True)
            for cid, fidx, cnt in zip(uniq_ids.tolist(), first_idx.tolist(), counts.tolist()):
                is_eff = bool(cid & CAN_EFF_FLAG)
                key = f"0x{(cid & CAN_EFF_MASK):08X}" if is_eff else f"0x{cid:03X}"
                dlen = int(min(8, dlc[fidx]))
                sample_hex = bytes(data[fidx, :dlen].tolist()).hex()
                id_stats[key] = {
                    "count": int(cnt),
                    "hz": round(cnt / dur, 2) if dur > 1e-6 else 0.0,
                    "dlc": dlen,
                    "sample_hex": sample_hex,
                }
        out["channels"][ch] = {
            "attrs": blk["attrs"],
            "frames": n,
            "duration_s": round(dur, 4),
            "total_hz": round(n / dur, 2) if dur > 1e-6 else 0.0,
            "ids": id_stats,
        }
    return out


def export_candump_log(episode_dir: Path, out_log_path: Path) -> int:
    """Export all channels in `<episode>/data.zarr/raw_can/` as standard `candump -l` ASCII log."""
    channels = load_raw_can_channels(episode_dir)
    merged: List[Tuple[float, str, int, int, bytes]] = []
    for ch, blk in channels.items():
        ts = blk["timestamps"]
        cids = blk["can_id"]
        dlc = blk["dlc"]
        data = blk["data"]
        for i in range(len(ts)):
            dlen = int(min(8, dlc[i]))
            merged.append(
                (
                    float(ts[i]),
                    ch,
                    int(cids[i]),
                    dlen,
                    bytes(data[i, :dlen].tolist()),
                )
            )
    merged.sort(key=lambda x: x[0])

    out_log_path = Path(out_log_path)
    out_log_path.parent.mkdir(parents=True, exist_ok=True)
    with out_log_path.open("w", encoding="utf-8", newline="\n") as fp:
        for ts, ch, cid, dlen, raw in merged:
            if cid & CAN_EFF_FLAG:
                id_str = f"{(cid & CAN_EFF_MASK):08X}"
            else:
                id_str = f"{cid:03X}"
            fp.write(f"({ts:.6f}) {ch} {id_str}#{raw.hex().upper()}\n")
    return len(merged)


def _align_series_to_slots(
    slot_ts: np.ndarray,
    sample_ts: Sequence[float],
    sample_vals: Sequence[Any],
    tolerance_s: float,
    allow_hold: bool = True,
    max_hold_s: Optional[float] = None,
) -> Tuple[List[Any], Dict[str, int]]:
    """Offline equivalent of `MultiSensorAligner` matching samples to master timestamps."""
    t_len = len(slot_ts)
    if t_len == 0:
        return [], {"new": 0, "hold": 0, "skip": 0}
    if not sample_ts:
        return [None] * t_len, {"new": 0, "hold": 0, "skip": t_len}

    s_ts = np.asarray(sample_ts, dtype=np.float64)
    n_s = len(s_ts)
    out: List[Any] = []
    stats = {"new": 0, "hold": 0, "skip": 0}
    last_consumed_idx = -1
    last_val: Any = None
    last_val_ts: Optional[float] = None

    for t in range(t_len):
        st = float(slot_ts[t])
        # Find nearest sample around st within tolerance_s
        pos = int(np.searchsorted(s_ts, st, side="left"))
        best_idx = -1
        best_dt = float("inf")
        for cand in (pos - 1, pos):
            if 0 <= cand < n_s:
                dt = abs(float(s_ts[cand]) - st)
                if dt <= tolerance_s and dt < best_dt:
                    best_dt = dt
                    best_idx = cand

        if best_idx >= 0 and best_idx > last_consumed_idx:
            last_consumed_idx = best_idx
            last_val = sample_vals[best_idx]
            last_val_ts = float(s_ts[best_idx])
            out.append(last_val)
            stats["new"] += 1
        elif allow_hold and last_val is not None:
            if max_hold_s is not None and last_val_ts is not None and (st - last_val_ts) > max_hold_s:
                out.append(None)
                stats["skip"] += 1
            else:
                out.append(last_val)
                stats["hold"] += 1
        else:
            out.append(None)
            stats["skip"] += 1

    return out, stats


def _rewrite_zarr_array(array_dir: Path, data: np.ndarray, chunk_rows: int = 1024) -> None:
    if array_dir.exists():
        shutil.rmtree(array_dir)
    write_static_zarr_v2_array(array_dir, data, chunk_rows=chunk_rows)


def _infer_channel_by_role(channels: Dict[str, Dict[str, Any]], role: str) -> Optional[str]:
    for ch, blk in channels.items():
        roles = blk.get("attrs", {}).get("roles") or []
        if role in roles:
            return ch
    return None


def redecode_episode(
    episode_dir: Path,
    output_dir: Optional[Path] = None,
    in_place: bool = False,
    profile: Optional[str] = None,
    chassis_channel: Optional[str] = None,
    chassis_protocol: Optional[str] = None,
    chassis_dbc: str = "",
    fork_wheel_offset_mm: Optional[float] = None,
    clamp_base_mm: Optional[float] = None,
    ins_channel: Optional[str] = None,
    ins_protocol: Optional[str] = None,
    ins_dbc: str = "",
    world_origin_utm: Optional[Tuple[float, float, float]] = None,
    lever_arm_offset_m: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Re-decode an episode's CAN states/raw_streams/context offline from lossless `raw_can/`."""
    src_ep = Path(episode_dir).resolve()
    if not (src_ep / "metadata.json").is_file():
        raise FileNotFoundError(f"Missing metadata.json in {src_ep}")

    if in_place:
        dst_ep = src_ep
    else:
        dst_ep = Path(output_dir).resolve() if output_dir else src_ep.parent / f"{src_ep.name}_redecoded"
        if dst_ep == src_ep:
            raise ValueError("output_dir equals episode_dir; pass --in-place to overwrite in place")
        if dst_ep.exists():
            shutil.rmtree(dst_ep)
        shutil.copytree(src_ep, dst_ep)

    meta_path = dst_ep / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    zarr_dir = dst_ep / "data.zarr"
    channels = load_raw_can_channels(dst_ep)

    # Build baseline CanChassisConfig / CanInsConfig from profile (if available) + metadata + overrides
    prof_name = profile or str(meta.get("profile_name") or "").strip()
    base_chassis = CanChassisConfig()
    base_ins = CanInsConfig()
    if prof_name:
        try:
            loaded_cfg = load_config(prof_name, apply_runtime_overrides=False)
            base_chassis = loaded_cfg.can_chassis
            base_ins = loaded_cfg.can_ins
        except Exception:
            pass

    ch_chassis = chassis_channel or _infer_channel_by_role(channels, "chassis") or base_chassis.channel
    ch_ins = ins_channel or _infer_channel_by_role(channels, "ins") or base_ins.channel

    chassis_cfg = CanChassisConfig(
        enabled=(ch_chassis in channels),
        channel=ch_chassis,
        bitrate=int(channels[ch_chassis]["attrs"].get("bitrate", base_chassis.bitrate))
        if ch_chassis in channels
        else base_chassis.bitrate,
        protocol=chassis_protocol or base_chassis.protocol,
        dbc_path=chassis_dbc or base_chassis.dbc_path,
        fork_wheel_offset_mm=float(
            fork_wheel_offset_mm if fork_wheel_offset_mm is not None else base_chassis.fork_wheel_offset_mm
        ),
        clamp_base_mm=float(clamp_base_mm if clamp_base_mm is not None else base_chassis.clamp_base_mm),
        tolerance_ms=base_chassis.tolerance_ms,
    )
    ins_cfg = CanInsConfig(
        enabled=(ch_ins in channels),
        channel=ch_ins,
        bitrate=int(channels[ch_ins]["attrs"].get("bitrate", base_ins.bitrate))
        if ch_ins in channels
        else base_ins.bitrate,
        protocol=ins_protocol or base_ins.protocol,
        dbc_path=ins_dbc or base_ins.dbc_path,
        leap_seconds=base_ins.leap_seconds,
        compute_localization=base_ins.compute_localization,
        world_origin_utm=world_origin_utm if world_origin_utm is not None else base_ins.world_origin_utm,
        lever_arm_offset_m=lever_arm_offset_m if lever_arm_offset_m is not None else base_ins.lever_arm_offset_m,
        tolerance_ms=base_ins.tolerance_ms,
    )

    slot_ts = read_zarr_array(zarr_dir / "timestamps").astype(np.float64, copy=False)
    t_len = int(len(slot_ts))
    rate_hz = float(meta.get("rate_hz", 10.0) or 10.0)
    enabled_states: List[str] = list(meta.get("enabled_states") or [])

    # Replay raw CAN frames through offline collectors (infinite-capacity buffers for this episode)
    decoded_series: Dict[str, Tuple[List[float], List[Any]]] = {}

    if chassis_cfg.enabled and ch_chassis in channels:
        c_blk = channels[ch_chassis]
        n_c = max(64, len(c_blk["timestamps"]) + 16)
        buf_chassis = SensorRingBuffer("chassis", "can_chassis", maxlen=n_c)
        buf_arm = SensorRingBuffer("arm", "can_arm", maxlen=n_c)
        buf_cmd = SensorRingBuffer("action_cmd", "can_action_cmd", maxlen=n_c)
        c_col = ChassisCanCollector(
            chassis_cfg, buf_chassis, buf_arm, enable_socket=False, action_cmd_buffer=buf_cmd
        )
        c_col.set_recording_active(True)
        cts, cids, cdlc, cdata = c_blk["timestamps"], c_blk["can_id"], c_blk["dlc"], c_blk["data"]
        for i in range(len(cts)):
            dlen = int(min(8, cdlc[i]))
            c_col.process_can_frame(int(cids[i]), bytes(cdata[i, :dlen].tolist()), float(cts[i]))
        for sname, buf in (("chassis", buf_chassis), ("arm", buf_arm), ("action_cmd", buf_cmd)):
            samps, _ = buf.drain_since(0)
            decoded_series[sname] = ([s.timestamp for s in samps], [s.decode() for s in samps])

    if ins_cfg.enabled and ch_ins in channels:
        i_blk = channels[ch_ins]
        n_i = max(64, len(i_blk["timestamps"]) + 16)
        buf_imu = SensorRingBuffer("imu", "can_imu", maxlen=n_i)
        buf_rtk = SensorRingBuffer("rtk", "can_rtk", maxlen=n_i)
        buf_loc = SensorRingBuffer("localization", "can_localization", maxlen=n_i)
        i_col = InsRtkCanCollector(ins_cfg, buf_imu, buf_rtk, buf_loc, enable_socket=False)
        i_col.set_recording_active(True)
        its, iids, idlc, idata = i_blk["timestamps"], i_blk["can_id"], i_blk["dlc"], i_blk["data"]
        for i in range(len(its)):
            dlen = int(min(8, idlc[i]))
            i_col.process_can_frame(int(iids[i]), bytes(idata[i, :dlen].tolist()), float(its[i]))
        for sname, buf in (("imu", buf_imu), ("rtk", buf_rtk), ("localization", buf_loc)):
            samps, _ = buf.drain_since(0)
            decoded_series[sname] = ([s.timestamp for s in samps], [s.decode() for s in samps])

    # Rewrite aligned state arrays + raw_streams + driving context
    align_stats = dict(meta.get("alignment_stats") or {})
    raw_counts = dict(meta.get("raw_stream_counts") or {})
    has_raw_streams = (zarr_dir / "raw_streams").is_dir()

    aligned_chassis_payloads: Optional[List[Any]] = None

    for sname in enabled_states:
        if sname not in decoded_series:
            continue
        dim = EpisodeZarrWriter.STATE_DIMS[sname]
        s_ts, s_vals = decoded_series[sname]
        tol_s = (
            chassis_cfg.tolerance_ms * 0.001
            if sname in ("chassis", "arm", "action_cmd")
            else ins_cfg.tolerance_ms * 0.001
        )
        max_hold = 0.35 if sname == "action_cmd" else None
        aligned_vals, st_counts = _align_series_to_slots(
            slot_ts, s_ts, s_vals, tolerance_s=tol_s, allow_hold=True, max_hold_s=max_hold
        )
        align_stats[sname] = st_counts

        if sname == "chassis":
            aligned_chassis_payloads = aligned_vals

        rows = np.full((t_len, dim), np.nan, dtype=np.float32)
        for t, val in enumerate(aligned_vals):
            if val is None:
                if sname == "action_cmd":
                    rows[t, :] = 0.0
                continue
            if sname == "chassis" and isinstance(val, dict):
                vec = val.get("vector")
            else:
                vec = val
            if vec is not None:
                rows[t, :] = np.asarray(vec, dtype=np.float32).reshape(dim)
        _rewrite_zarr_array(zarr_dir / sname, rows, chunk_rows=1024)

        if has_raw_streams:
            s_dir = zarr_dir / "raw_streams" / sname
            _ensure_zgroup(s_dir)
            r_ts = np.asarray(s_ts, dtype=np.float64)
            r_data = np.empty((len(s_vals), dim), dtype=np.float32)
            r_ctx = np.empty((len(s_vals), 3), dtype=np.int8) if sname == "chassis" else None
            for i, val in enumerate(s_vals):
                if sname == "chassis" and isinstance(val, dict):
                    vec = val.get("vector")
                    ctx = val.get("context") or {}
                    assert r_ctx is not None
                    r_ctx[i, 0] = int(ctx.get("drive_mode", -1))
                    r_ctx[i, 1] = 1 if int(ctx.get("e_stop", 0)) != 0 else 0
                    r_ctx[i, 2] = 1 if int(ctx.get("fault", 0)) != 0 else 0
                else:
                    vec = val
                    if r_ctx is not None:
                        r_ctx[i, :] = (-1, 0, 0)
                if vec is None:
                    r_data[i, :] = np.nan
                else:
                    r_data[i, :] = np.asarray(vec, dtype=np.float32).reshape(dim)
            _rewrite_zarr_array(s_dir / "timestamps", r_ts, chunk_rows=4096)
            _rewrite_zarr_array(s_dir / "data", r_data, chunk_rows=4096)
            if r_ctx is not None:
                _rewrite_zarr_array(s_dir / "context", r_ctx, chunk_rows=4096)
            raw_counts[sname] = int(len(r_ts))

    # Recompute driving context from re-decoded chassis while preserving manual_mark bookmarks
    if aligned_chassis_payloads is not None:
        orig_manual = None
        mm_dir = zarr_dir / "context" / "manual_mark"
        if mm_dir.is_dir():
            orig_manual = read_zarr_array(mm_dir).astype(np.int8, copy=True)

        tracker = DrivingContextTracker(rate_hz=rate_hz)
        for t in range(t_len):
            val = aligned_chassis_payloads[t]
            dm, es, ft = -1, 0, 0
            if isinstance(val, dict):
                ctx = val.get("context") or {}
                dm = int(ctx.get("drive_mode", -1))
                es = int(ctx.get("e_stop", 0))
                ft = int(ctx.get("fault", 0))
            tracker.step(timestamp=float(slot_ts[t]), drive_mode=dm, e_stop=es, fault=ft)

        ctx_arrays = tracker.export_arrays()
        if orig_manual is not None and len(orig_manual) == t_len:
            ctx_arrays["manual_mark"] = orig_manual
        ctx_dir = zarr_dir / "context"
        _ensure_zgroup(ctx_dir)
        for cname, carr in ctx_arrays.items():
            _rewrite_zarr_array(ctx_dir / cname, np.asarray(carr, dtype=np.int8), chunk_rows=1024)
        meta["context"] = tracker.summary()

    meta["alignment_stats"] = align_stats
    if has_raw_streams:
        meta["raw_stream_counts"] = raw_counts
    history = list(meta.get("redecoded_history") or [])
    history.append(
        {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "chassis": {
                "channel": chassis_cfg.channel,
                "protocol": chassis_cfg.protocol,
                "fork_wheel_offset_mm": chassis_cfg.fork_wheel_offset_mm,
                "clamp_base_mm": chassis_cfg.clamp_base_mm,
            },
            "ins": {
                "channel": ins_cfg.channel,
                "protocol": ins_cfg.protocol,
                "world_origin_utm": list(ins_cfg.world_origin_utm),
                "lever_arm_offset_m": list(ins_cfg.lever_arm_offset_m),
            },
        }
    )
    meta["redecoded_history"] = history
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    val_report = validate_episode(dst_ep)
    return {
        "output_dir": str(dst_ep),
        "valid": val_report.valid,
        "errors": val_report.errors,
        "warnings": val_report.warnings,
        "raw_stream_counts": raw_counts,
        "chassis_protocol": chassis_cfg.protocol,
        "ins_protocol": ins_cfg.protocol,
    }


def _parse_floats(spec: str, expected_len: int, name: str) -> Tuple[float, ...]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if len(vals) != expected_len:
        raise ValueError(f"--{name} expects {expected_len} comma-separated numbers, got {spec!r}")
    return tuple(vals)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="检查、导出或离线重解 agv_data_loop Episode 中的无损原始 CAN 帧 (data.zarr/raw_can)"
    )
    ap.add_argument("episode_dir", type=Path, help="Episode 目录路径 (包含 metadata.json 和 data.zarr)")
    ap.add_argument("--inspect-only", action="store_true", help="仅查看原始 CAN 通道与各 ID 帧率/样例字节")
    ap.add_argument("--export-candump", type=Path, default=None, help="导出为标准 candump -l ASCII 日志文件")
    ap.add_argument("--output-dir", type=Path, default=None, help="重解输出目录 (默认新建 <episode>_redecoded)")
    ap.add_argument("--in-place", action="store_true", help="直接原地覆盖重解结果 (慎用)")
    ap.add_argument("--profile", type=str, default=None, help="基线配置名 (默认沿用 metadata.json 的 profile_name)")
    ap.add_argument("--chassis-channel", type=str, default=None, help="覆盖底盘 CAN 通道 (如 can0/can1)")
    ap.add_argument("--chassis-protocol", type=str, default=None, help="覆盖底盘协议 (jiabao_new|jiabao_old|dbc)")
    ap.add_argument("--chassis-dbc", type=str, default="", help="自定义底盘 DBC 路径")
    ap.add_argument("--fork-wheel-offset-mm", type=float, default=None, help="覆盖货叉轮轴高度偏置 (mm)")
    ap.add_argument("--clamp-base-mm", type=float, default=None, help="覆盖夹臂基础开度 (mm)")
    ap.add_argument("--ins-channel", type=str, default=None, help="覆盖惯导 CAN 通道 (如 can1/can2)")
    ap.add_argument("--ins-protocol", type=str, default=None, help="覆盖惯导协议 (huace_ins|huace_ins_le|dbc)")
    ap.add_argument("--ins-dbc", type=str, default="", help="自定义惯导 DBC 路径")
    ap.add_argument("--world-origin-utm", type=str, default="", help="覆盖 UTM 原点 (x,y,z)")
    ap.add_argument("--lever-arm-offset-m", type=str, default="", help="覆盖天线杆臂偏移 (x,y)")
    args = ap.parse_args()

    if args.inspect_only:
        print(json.dumps(inspect_raw_can(args.episode_dir), ensure_ascii=False, indent=2))
        return 0

    if args.export_candump is not None:
        count = export_candump_log(args.episode_dir, args.export_candump)
        print(
            json.dumps(
                {"exported_frames": count, "output_log": str(args.export_candump.resolve())},
                ensure_ascii=False,
                indent=2,
            )
        )
        if not args.in_place and args.output_dir is None and not any(
            [args.chassis_protocol, args.ins_protocol, args.chassis_channel, args.ins_channel, args.profile]
        ):
            return 0

    utm = _parse_floats(args.world_origin_utm, 3, "world-origin-utm") if args.world_origin_utm else None
    lever = _parse_floats(args.lever_arm_offset_m, 2, "lever-arm-offset-m") if args.lever_arm_offset_m else None

    result = redecode_episode(
        episode_dir=args.episode_dir,
        output_dir=args.output_dir,
        in_place=args.in_place,
        profile=args.profile,
        chassis_channel=args.chassis_channel,
        chassis_protocol=args.chassis_protocol,
        chassis_dbc=args.chassis_dbc,
        fork_wheel_offset_mm=args.fork_wheel_offset_mm,
        clamp_base_mm=args.clamp_base_mm,
        ins_channel=args.ins_channel,
        ins_protocol=args.ins_protocol,
        ins_dbc=args.ins_dbc,
        world_origin_utm=utm,
        lever_arm_offset_m=lever,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
