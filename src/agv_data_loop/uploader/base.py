"""Common upload driver abstractions, deterministic tar packager, SHA256, and bandwidth limiter."""

from __future__ import annotations

import hashlib
import os
import tarfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, Optional


ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]


class UploadCancelledError(RuntimeError):
    """Raised when an active upload is cancelled (e.g. episode deleted or service stopping)."""


def compute_dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def sha256_file(path: Path, chunk_size: int = 2 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            blk = fp.read(chunk_size)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def create_episode_tar(
    episode_dir: Path, tar_path: Path, cancel_check: Optional[CancelCheck] = None
) -> str:
    """Create a deterministic uncompressed `.tar` archive (Zarr + MP4 are already compressed!) and return SHA256."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(".tar.tmp")
    ep_name = episode_dir.name

    all_files = sorted(
        p for p in episode_dir.rglob("*") if p.is_file() and not p.name.endswith(".tmp")
    )
    try:
        with tarfile.open(tmp_tar, "w") as tf:
            for fpath in all_files:
                if cancel_check is not None and cancel_check():
                    raise UploadCancelledError(f"Upload cancelled for {ep_name}")
                rel = fpath.relative_to(episode_dir).as_posix()
                tf.add(str(fpath), arcname=f"{ep_name}/{rel}", recursive=False)

        if cancel_check is not None and cancel_check():
            raise UploadCancelledError(f"Upload cancelled for {ep_name}")
        tmp_tar.replace(tar_path)
        return sha256_file(tar_path)
    except UploadCancelledError:
        tmp_tar.unlink(missing_ok=True)
        tar_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise


class BandwidthLimiter:
    """Simple token-rate throttle to prevent saturating factory Wi-Fi / 4G links."""

    def __init__(self, limit_mbps: float = 0.0) -> None:
        self.bytes_per_sec = max(0.0, float(limit_mbps)) * 1024.0 * 1024.0
        self._window_start = time.monotonic()
        self._bytes_in_window = 0

    def consume(self, num_bytes: int) -> None:
        if self.bytes_per_sec <= 0 or num_bytes <= 0:
            return
        self._bytes_in_window += num_bytes
        expected_dt = self._bytes_in_window / self.bytes_per_sec
        actual_dt = time.monotonic() - self._window_start
        if expected_dt > actual_dt:
            time.sleep(min(2.0, expected_dt - actual_dt))
        if time.monotonic() - self._window_start >= 1.0:
            self._window_start = time.monotonic()
            self._bytes_in_window = 0


class UploadDriver(ABC):
    """Pluggable upload destination driver."""

    @abstractmethod
    def test_connection(self) -> Dict[str, Any]:
        """Verify destination reachability and write/API readiness."""

    @abstractmethod
    def upload_episode(
        self,
        episode_id: str,
        episode_dir: Path,
        vehicle_id: str,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Dict[str, Any]:
        """Upload an episode directory, invoking `progress_cb(uploaded_bytes, total_bytes)`."""
