"""读取单个 Episode 离线数据并打印同步帧摘要与 LiDAR/MP4 校验示例。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np


SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agv_data_loop.core.validator import validate_episode
from agv_data_loop.core.video_writer import inspect_image_sequence, inspect_mp4_container
from agv_data_loop.core.zarr_writer import read_zarr_array


def read_episode_summary(episode_dir: Path, sample_frame: int = 0) -> Dict[str, Any]:
    ep_dir = Path(episode_dir)
    report = validate_episode(ep_dir)
    meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
    zarr_dir = ep_dir / "data.zarr"

    timestamps = read_zarr_array(zarr_dir / "timestamps")
    out: Dict[str, Any] = {
        "episode_id": meta["episode_id"],
        "vehicle_id": meta["vehicle_id"],
        "valid": report.valid,
        "errors": report.errors,
        "num_frames": int(len(timestamps)),
        "duration_s": round(float(timestamps[-1] - timestamps[0]), 3) if len(timestamps) >= 2 else 0.0,
        "language_instruction": meta.get("language_instruction", ""),
        "has_calibration": (ep_dir / str(meta.get("calibration_file") or "calibration.json")).is_file(),
        "keyframes": meta.get("keyframes", {}),
        "states": {},
        "context": {},
        "lidars": {},
        "videos": {},
    }

    idx = max(0, min(sample_frame, max(0, len(timestamps) - 1)))
    for sname in meta.get("enabled_states", []):
        arr = read_zarr_array(zarr_dir / sname)
        out["states"][sname] = {
            "shape": list(arr.shape),
            "sample_row": [round(float(x), 4) if np.isfinite(x) else None for x in arr[idx]]
            if len(arr)
            else [],
        }

    for cname in ("drive_mode", "takeover_flag", "manual_mark", "e_stop", "fault"):
        carr = read_zarr_array(zarr_dir / "context" / cname)
        out["context"][cname] = {"sum_nonzero": int(np.sum(carr != 0))}

    for lname in meta.get("enabled_lidars", []):
        llen = read_zarr_array(zarr_dir / "lidars" / lname / "lidar_len")
        ldata = read_zarr_array(zarr_dir / "lidars" / lname / "lidar_data")
        start = int(np.sum(llen[:idx])) if len(llen) else 0
        end = start + (int(llen[idx]) if len(llen) else 0)
        frame_pts = ldata[start:end]
        out["lidars"][lname] = {
            "dtype": str(ldata.dtype),
            "total_points": int(ldata.shape[0]),
            "sample_frame_points": int(frame_pts.shape[0]),
        }

    enc_reports = meta.get("video_encoding", {}) or {}
    for cam in meta.get("enabled_cameras", []):
        cam_enc = enc_reports.get(cam) or {}
        img_dir = ep_dir / str(cam_enc.get("dir") or f"images/{cam}")
        mp4_path = ep_dir / "videos" / f"{cam}.mp4"
        if cam_enc.get("storage_mode") == "image_sequence" or (img_dir.is_dir() and not mp4_path.exists()):
            out["videos"][cam] = inspect_image_sequence(
                img_dir, image_format=str(cam_enc.get("image_format") or "") or None
            )
        else:
            out["videos"][cam] = inspect_mp4_container(mp4_path)

    raw_root = zarr_dir / "raw_streams"
    if raw_root.exists():
        raw_info: Dict[str, Any] = {}
        for sname in meta.get("enabled_states", []):
            sdir = raw_root / sname
            if not sdir.exists():
                continue
            rts = read_zarr_array(sdir / "timestamps")
            rdata = read_zarr_array(sdir / "data")
            raw_info[sname] = {
                "count": int(len(rts)),
                "shape": list(rdata.shape),
                "duration_s": round(float(rts[-1] - rts[0]), 3) if len(rts) >= 2 else 0.0,
            }
        out["raw_streams"] = raw_info

    raw_can_root = zarr_dir / "raw_can"
    if raw_can_root.is_dir():
        rc_info: Dict[str, Any] = {}
        for cdir in sorted(raw_can_root.iterdir()):
            if not cdir.is_dir() or cdir.name.startswith("."):
                continue
            cts = read_zarr_array(cdir / "timestamps")
            cids = read_zarr_array(cdir / "can_id")
            uniq = sorted({int(x) for x in cids.tolist()}) if len(cids) else []
            rc_info[cdir.name] = {
                "count": int(len(cts)),
                "duration_s": round(float(cts[-1] - cts[0]), 3) if len(cts) >= 2 else 0.0,
                "unique_ids": [f"0x{cid:03X}" for cid in uniq],
            }
        out["raw_can"] = rc_info

    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="读取并检查一个 agv_data_loop Episode 目录")
    parser.add_argument("episode_dir", help="Episode 路径 (包含 metadata.json 和 data.zarr)")
    parser.add_argument("--frame", type=int, default=0, help="抽样查看的帧下标")
    args = parser.parse_args()

    summary = read_episode_summary(Path(args.episode_dir), sample_frame=args.frame)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
