"""将 Episode data.zarr 中的变长激光雷达帧按需导出为标准 .pcd 文件 (Binary / ASCII)。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agv_data_loop.core.zarr_writer import read_zarr_array


def write_pcd(pts_xyzi: np.ndarray, out_path: Path, fmt: str = "binary") -> None:
    """将 (N, 4) float32 点云 [x, y, z, intensity] 写入标准 PCD v0.7 文件。"""
    pts = np.asarray(pts_xyzi, dtype=np.float32).reshape(-1, 4)
    n = int(pts.shape[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        f"DATA {fmt}\n"
    ).encode("ascii")

    if fmt == "binary":
        body = np.ascontiguousarray(pts, dtype="<f4").tobytes()
        out_path.write_bytes(header + body)
    elif fmt == "ascii":
        lines = "\n".join(f"{x:.6f} {y:.6f} {z:.6f} {i:.4f}" for x, y, z, i in pts)
        out_path.write_bytes(header + (lines + ("\n" if n > 0 else "")).encode("ascii"))
    else:
        raise ValueError(f"Unsupported PCD format: {fmt}")


def _parse_frame_indices(spec: str, total_frames: int) -> List[int]:
    if spec == "all":
        return list(range(total_frames))
    if ":" in spec:
        parts = spec.split(":", 1)
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if parts[1] else total_frames
        return [i for i in range(max(0, start), min(total_frames, end))]
    idx = int(spec)
    if idx < 0 or idx >= total_frames:
        raise IndexError(f"Frame index {idx} out of range [0, {total_frames - 1}]")
    return [idx]


def export_episode_to_pcd(
    episode_dir: Path,
    out_dir: Optional[Path] = None,
    lidar_name: str = "all",
    frames_spec: str = "0",
    fmt: str = "binary",
) -> List[Tuple[str, int, Path, int]]:
    ep_dir = Path(episode_dir)
    zarr_dir = ep_dir / "data.zarr"
    meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8"))
    total_frames = int(meta["num_frames"])
    enabled_lidars: List[str] = list(meta.get("enabled_lidars", []))

    target_lidars = enabled_lidars if lidar_name == "all" else [lidar_name]
    target_frames = _parse_frame_indices(frames_spec, total_frames)
    dest_root = Path(out_dir) if out_dir else (ep_dir / "pcd_export")

    exported: List[Tuple[str, int, Path, int]] = []
    for lname in target_lidars:
        ldir = zarr_dir / "lidars" / lname
        if not ldir.exists():
            raise FileNotFoundError(f"Lidar {lname} not found in {zarr_dir}")
        llen = read_zarr_array(ldir / "lidar_len")
        ldata = read_zarr_array(ldir / "lidar_data")
        offsets = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(llen, dtype=np.int64)])

        for fidx in target_frames:
            pts = ldata[offsets[fidx] : offsets[fidx + 1]]
            out_file = dest_root / lname / f"frame_{fidx:06d}.pcd"
            write_pcd(pts, out_file, fmt=fmt)
            exported.append((lname, fidx, out_file, int(pts.shape[0])))

    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description="将 Zarr Episode 中的激光雷达点云导出为标准 .pcd 文件")
    parser.add_argument("episode_dir", help="Episode 目录路径")
    parser.add_argument("--lidar", default="all", help="雷达名称 (如 front_lidar) 或 all")
    parser.add_argument("--frames", default="0", help="帧范围: 单帧 '0'、切片 '0:10' 或 'all'")
    parser.add_argument("--out-dir", default=None, help="输出目录 (默认 <episode_dir>/pcd_export)")
    parser.add_argument("--format", choices=["binary", "ascii"], default="binary", help="PCD 数据格式")
    args = parser.parse_args()

    results = export_episode_to_pcd(
        episode_dir=Path(args.episode_dir),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        lidar_name=args.lidar,
        frames_spec=args.frames,
        fmt=args.format,
    )
    for lname, fidx, path, npts in results:
        print(f"[OK] {lname} frame={fidx} points={npts} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
