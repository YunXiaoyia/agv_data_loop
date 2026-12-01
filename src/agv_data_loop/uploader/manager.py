"""Background upload queue manager bridging `SQLiteEpisodeStore` and pluggable `UploadDriver`s."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ..catalog.sqlite_store import SQLiteEpisodeStore
from ..config import AppConfig
from .base import UploadCancelledError, UploadDriver
from .http_chunk import HttpChunkDriver
from .local_sync import LocalSyncDriver


class UploadManager:
    """Consumes `PENDING` episodes from SQLite, streams progress, and triggers disk watermark GC."""

    def __init__(self, cfg: AppConfig, store: SQLiteEpisodeStore, base_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.store = store
        self.base_dir = base_dir or Path.cwd()

        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._manual_queue: List[str] = []
        self._cancelled_ids: Set[str] = set()

        self.paused: bool = False
        self.active_episode_id: Optional[str] = None
        self.current_speed_mbps: float = 0.0
        self.last_message: str = ""

    def build_driver(self, target_url: Optional[str] = None) -> UploadDriver:
        url = (target_url if target_url is not None else self.cfg.upload.target_url).strip()
        lower = url.lower()
        if lower.startswith("http://") or lower.startswith("https://"):
            cache_dir = self.cfg.storage.resolved_root(self.base_dir) / ".upload_cache"
            return HttpChunkDriver(
                base_url=url,
                cache_dir=cache_dir,
                chunk_size_mb=self.cfg.upload.chunk_size_mb,
                timeout_sec=self.cfg.upload.timeout_sec,
                bandwidth_limit_mbps=self.cfg.upload.bandwidth_limit_mbps,
                rsa_private_key_path=self.cfg.upload.rsa_private_key_path,
                delete_archive_after_upload=self.cfg.upload.delete_archive_after_upload,
            )
        return LocalSyncDriver(
            target_url=url,
            base_dir=self.base_dir,
            bandwidth_limit_mbps=self.cfg.upload.bandwidth_limit_mbps,
        )

    def test_target(self, target_url: Optional[str] = None) -> Dict[str, Any]:
        driver = self.build_driver(target_url)
        return driver.test_connection()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="upload-mgr", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def notify_new_episode(self) -> None:
        self._wake_evt.set()

    def enqueue_episode_now(self, episode_id: str) -> bool:
        with self._lock:
            self._cancelled_ids.discard(episode_id)
        ok = self.store.reset_upload_for_retry(episode_id)
        with self._lock:
            if episode_id not in self._manual_queue:
                self._manual_queue.append(episode_id)
        self._wake_evt.set()
        return ok

    def is_cancelled(self, episode_id: str) -> bool:
        with self._lock:
            return episode_id in self._cancelled_ids

    def cancel_episode(self, episode_id: str) -> None:
        """Cancel queued or active upload for `episode_id` so deletion/re-label never resurrects it."""
        with self._lock:
            self._manual_queue = [eid for eid in self._manual_queue if eid != episode_id]
            self._cancelled_ids.add(episode_id)
        if self.active_episode_id == episode_id:
            self.last_message = f"已取消上传 {episode_id}"
        self._wake_evt.set()

    def finish_relabel(self, episode_id: str) -> None:
        """Allow a re-labeled episode to re-enter the upload queue once any old worker unwinds."""
        with self._lock:
            if self.active_episode_id != episode_id:
                self._cancelled_ids.discard(episode_id)
        self._wake_evt.set()

    def _purge_episode_cache(self, episode_id: str) -> None:
        cache_dir = self.cfg.storage.resolved_root(self.base_dir) / ".upload_cache"
        for ext in (".tar", ".sha256", ".tar.tmp"):
            try:
                (cache_dir / f"{episode_id}{ext}").unlink(missing_ok=True)
            except OSError:
                pass

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self._wake_evt.set()

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self.paused:
                self._wake_evt.wait(timeout=1.0)
                self._wake_evt.clear()
                continue

            specific_id: Optional[str] = None
            with self._lock:
                if self._manual_queue:
                    specific_id = self._manual_queue.pop(0)

            if specific_id is None and not self.cfg.upload.auto_upload:
                self._wake_evt.wait(timeout=1.0)
                self._wake_evt.clear()
                continue

            candidate = self.store.claim_next_upload_candidate(
                max_retries=self.cfg.upload.max_retries,
                specific_episode_id=specific_id,
            )
            if candidate is None:
                self._wake_evt.wait(timeout=1.5)
                self._wake_evt.clear()
                continue

            ep_id = str(candidate["episode_id"])
            ep_dir = Path(str(candidate["local_dir"]))
            target_url = self.cfg.upload.target_url

            self.active_episode_id = ep_id
            self.current_speed_mbps = 0.0
            t_start = time.monotonic()
            last_db_report = 0.0

            def _on_progress(done_b: int, total_b: int) -> None:
                nonlocal last_db_report
                if self.is_cancelled(ep_id):
                    return
                now_m = time.monotonic()
                dt = max(1e-3, now_m - t_start)
                self.current_speed_mbps = round((done_b / (1024 * 1024)) / dt, 2)
                pct = (done_b / max(1, total_b)) * 100.0
                if (now_m - last_db_report) >= 0.25 or done_b >= total_b:
                    last_db_report = now_m
                    self.store.update_upload_progress(ep_id, pct, done_b, target_url)

            try:
                if self.is_cancelled(ep_id) or self.store.get_episode(ep_id) is None:
                    raise UploadCancelledError(f"Upload cancelled for {ep_id}")

                driver = self.build_driver(target_url)
                res = driver.upload_episode(
                    episode_id=ep_id,
                    episode_dir=ep_dir,
                    vehicle_id=str(candidate.get("vehicle_id", self.cfg.vehicle_id)),
                    progress_cb=_on_progress,
                    cancel_check=lambda: self._stop_evt.is_set() or self.is_cancelled(ep_id),
                )
                if self.is_cancelled(ep_id) or self.store.get_episode(ep_id) is None:
                    self._purge_episode_cache(ep_id)
                    self.last_message = f"已取消上传 {ep_id}"
                else:
                    uploaded_bytes = int(res.get("uploaded_bytes", candidate.get("size_bytes", 0)))
                    self.store.mark_upload_completed(ep_id, target_url, uploaded_bytes)
                    self.last_message = f"已上传 {ep_id}"

                    # Run disk watermark GC after successful upload
                    self.store.run_disk_gc(
                        storage_root=self.cfg.storage.resolved_root(self.base_dir),
                        max_disk_usage_pct=self.cfg.storage.max_disk_usage_pct,
                        max_local_gb=self.cfg.storage.max_local_gb,
                        protect_important=self.cfg.storage.protect_important_on_gc,
                    )
            except Exception as exc:
                if (
                    isinstance(exc, UploadCancelledError)
                    or self.is_cancelled(ep_id)
                    or self.store.get_episode(ep_id) is None
                ):
                    self._purge_episode_cache(ep_id)
                    self.last_message = f"已取消上传 {ep_id}"
                else:
                    self.store.mark_upload_failed(ep_id, str(exc))
                    self.last_message = f"上传失败 {ep_id}: {exc}"
            finally:
                with self._lock:
                    self._cancelled_ids.discard(ep_id)
                self.active_episode_id = None
                self.current_speed_mbps = 0.0

    def status(self) -> Dict[str, Any]:
        active_id = self.active_episode_id
        if active_id is not None and self.is_cancelled(active_id):
            active_id = None
        return {
            "auto_upload": self.cfg.upload.auto_upload,
            "paused": self.paused,
            "target_url": self.cfg.upload.target_url,
            "active_episode_id": active_id,
            "speed_mbps": self.current_speed_mbps if active_id else 0.0,
            "last_message": self.last_message,
        }
