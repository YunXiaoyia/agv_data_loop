"""Local / USB SSD / NAS directory sync upload driver (`file://...` or filesystem path)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from .base import (
    BandwidthLimiter,
    CancelCheck,
    ProgressCallback,
    UploadCancelledError,
    UploadDriver,
)


def parse_local_target_path(target_url: str, base_dir: Optional[Path] = None) -> Path:
    raw = target_url.strip()
    if raw.lower().startswith("file://"):
        body = raw[7:]
        # Handle Windows drive URLs like file:///D:/path or file://D:/path
        if re.match(r"^/[A-Za-z]:[/\\]", body):
            body = body[1:]
        p = Path(body)
    else:
        p = Path(raw)

    if not p.is_absolute() and base_dir is not None:
        p = (base_dir / p).resolve()
    return p


class LocalSyncDriver(UploadDriver):
    """Atomically copies episode directories to external USB drives, NAS mounts, or local paths."""

    def __init__(
        self,
        target_url: str,
        base_dir: Optional[Path] = None,
        bandwidth_limit_mbps: float = 0.0,
    ) -> None:
        self.target_url = target_url
        self.dest_root = parse_local_target_path(target_url, base_dir=base_dir)
        self.bandwidth_limit_mbps = float(bandwidth_limit_mbps)

    def test_connection(self) -> Dict[str, Any]:
        try:
            self.dest_root.mkdir(parents=True, exist_ok=True)
            probe = self.dest_root / ".agv_write_probe.tmp"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            usage = shutil.disk_usage(str(self.dest_root))
            return {
                "ok": True,
                "driver": "local_sync",
                "resolved_path": str(self.dest_root),
                "free_gb": round(usage.free / (1024**3), 2),
                "message": f"本地/挂载目录可写 (剩余空间 {usage.free / (1024**3):.1f} GB)",
            }
        except Exception as exc:
            return {
                "ok": False,
                "driver": "local_sync",
                "resolved_path": str(self.dest_root),
                "message": f"目录不可写或未挂载: {exc}",
            }

    def upload_episode(
        self,
        episode_id: str,
        episode_dir: Path,
        vehicle_id: str,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Dict[str, Any]:
        def _check_cancel(partial_path: Optional[Path] = None) -> None:
            if cancel_check is not None and cancel_check():
                if partial_path is not None and partial_path.exists():
                    shutil.rmtree(partial_path, ignore_errors=True)
                raise UploadCancelledError(f"Upload cancelled for {episode_id}")

        _check_cancel()
        episode_dir = Path(episode_dir)
        if not episode_dir.exists():
            raise FileNotFoundError(f"Source episode directory does not exist: {episode_dir}")

        vehicle_dir = self.dest_root / vehicle_id
        vehicle_dir.mkdir(parents=True, exist_ok=True)

        final_dest = vehicle_dir / episode_id
        partial_dest = vehicle_dir / f".{episode_id}.partial"

        if partial_dest.exists():
            shutil.rmtree(partial_dest, ignore_errors=True)
        partial_dest.mkdir(parents=True, exist_ok=True)

        src_files = sorted(
            p for p in episode_dir.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
        )
        total_bytes = sum(p.stat().st_size for p in src_files)
        copied_bytes = 0
        limiter = BandwidthLimiter(self.bandwidth_limit_mbps)
        manifest_lines = []

        if progress_cb is not None:
            progress_cb(0, max(1, total_bytes))

        copy_chunk = 1024 * 1024  # 1 MiB
        try:
            for src_file in src_files:
                _check_cancel(partial_dest)
                rel = src_file.relative_to(episode_dir)
                dst_file = partial_dest / rel
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                file_hash = hashlib.sha256()

                with open(src_file, "rb") as sfp, open(dst_file, "wb") as dfp:
                    while True:
                        _check_cancel(partial_dest)
                        buf = sfp.read(copy_chunk)
                        if not buf:
                            break
                        dfp.write(buf)
                        file_hash.update(buf)
                        copied_bytes += len(buf)
                        limiter.consume(len(buf))
                        if progress_cb is not None:
                            progress_cb(copied_bytes, max(1, total_bytes))

                manifest_lines.append(f"{file_hash.hexdigest()}  {rel.as_posix()}")

            _check_cancel(partial_dest)
            (partial_dest / "SHA256SUMS.txt").write_text(
                "\n".join(manifest_lines) + "\n", encoding="utf-8"
            )

            _check_cancel(partial_dest)
            if final_dest.exists():
                shutil.rmtree(final_dest, ignore_errors=True)
            os.replace(partial_dest, final_dest)
        except UploadCancelledError:
            shutil.rmtree(partial_dest, ignore_errors=True)
            raise
        except Exception:
            shutil.rmtree(partial_dest, ignore_errors=True)
            raise

        return {
            "driver": "local_sync",
            "destination": str(final_dest),
            "uploaded_bytes": copied_bytes,
            "files_copied": len(src_files),
        }
