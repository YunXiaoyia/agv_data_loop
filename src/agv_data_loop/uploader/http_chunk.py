"""HTTP chunked resumable upload driver compatible with `cloud_uploader.yaml` endpoints.

Endpoints contract (`http://60.28.24.166:9089`):
- `GET  {base}/file/upload/status/{file_hash}` -> query already uploaded chunk indices
- `POST {base}/file/upload/chunk`              -> upload single chunk (multipart/form-data)
- `POST {base}/file/upload/merge`              -> merge chunks into final server archive
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

from .base import (
    BandwidthLimiter,
    CancelCheck,
    ProgressCallback,
    UploadCancelledError,
    UploadDriver,
    create_episode_tar,
    sha256_file,
)


def _encode_multipart_formdata(
    fields: Dict[str, str],
    file_field: str,
    filename: str,
    file_bytes: bytes,
) -> Tuple[bytes, str]:
    boundary = f"----AgvDataLoopBoundary{uuid.uuid4().hex}"
    parts = bytearray()
    for k, v in fields.items():
        parts.extend(f"--{boundary}\r\n".encode("utf-8"))
        parts.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        parts.extend(f"{v}\r\n".encode("utf-8"))

    parts.extend(f"--{boundary}\r\n".encode("utf-8"))
    parts.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode("utf-8")
    )
    parts.extend(b"Content-Type: application/octet-stream\r\n\r\n")
    parts.extend(file_bytes)
    parts.extend(b"\r\n")
    parts.extend(f"--{boundary}--\r\n".encode("utf-8"))
    return bytes(parts), f"multipart/form-data; boundary={boundary}"


class HttpChunkDriver(UploadDriver):
    """Zero-`requests`-dependency HTTP chunked resumable uploader with SHA256 status resume."""

    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        chunk_size_mb: int = 10,
        timeout_sec: float = 30.0,
        bandwidth_limit_mbps: float = 0.0,
        rsa_private_key_path: str = "",
        delete_archive_after_upload: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.chunk_size_bytes = max(64 * 1024, int(float(chunk_size_mb) * 1024 * 1024))
        self.timeout_sec = float(timeout_sec)
        self.upload_timeout_sec = max(180.0, float(timeout_sec) * 6.0)
        self.bandwidth_limit_mbps = float(bandwidth_limit_mbps)
        self.rsa_private_key_path = rsa_private_key_path
        self.delete_archive_after_upload = bool(delete_archive_after_upload)

    def _auth_headers(self, payload_digest: str = "") -> Dict[str, str]:
        ts_str = str(int(time.time()))
        headers = {"X-Timestamp": ts_str, "User-Agent": "agv-data-loop/1.0"}
        if self.rsa_private_key_path and Path(self.rsa_private_key_path).exists():
            try:
                from cryptography.hazmat.primitives import hashes, serialization
                from cryptography.hazmat.primitives.asymmetric import padding

                pem = Path(self.rsa_private_key_path).read_bytes()
                priv_key = serialization.load_pem_private_key(pem, password=None)
                sig = priv_key.sign(
                    f"{ts_str}:{payload_digest}".encode("utf-8"),
                    padding.PKCS1v15(),
                    hashes.SHA256(),
                )
                headers["X-Signature"] = base64.b64encode(sig).decode("ascii")
            except Exception:
                pass
        return headers

    def test_connection(self) -> Dict[str, Any]:
        probe_url = f"{self.base_url}/file/upload/status/health_probe_0000"
        req = urllib.request.Request(probe_url, method="GET", headers=self._auth_headers("probe"))
        try:
            with urllib.request.urlopen(req, timeout=min(8.0, self.timeout_sec)) as resp:
                code = resp.getcode()
                return {
                    "ok": True,
                    "driver": "http_chunk",
                    "url": self.base_url,
                    "http_status": code,
                    "message": f"HTTP 断点续传服务在线 (HTTP {code})",
                }
        except urllib.error.HTTPError as he:
            # 404 or 400 on dummy hash still proves the HTTP server & route are reachable!
            if he.code in (200, 204, 400, 401, 404):
                return {
                    "ok": True,
                    "driver": "http_chunk",
                    "url": self.base_url,
                    "http_status": he.code,
                    "message": f"HTTP 服务可达 (HTTP {he.code})",
                }
            return {
                "ok": False,
                "driver": "http_chunk",
                "url": self.base_url,
                "http_status": he.code,
                "message": f"服务端返回异常状态 HTTP {he.code}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "driver": "http_chunk",
                "url": self.base_url,
                "message": f"无法连接上传服务器: {exc}",
            }

    def _query_remote_status(self, file_hash: str) -> Tuple[bool, Set[int]]:
        """Return `(already_merged, uploaded_chunk_indices)`; propagates network errors for fast failure."""
        url = f"{self.base_url}/file/upload/status/{file_hash}"
        req = urllib.request.Request(url, method="GET", headers=self._auth_headers(file_hash))
        probe_timeout = min(5.0, self.timeout_sec)
        try:
            with urllib.request.urlopen(req, timeout=probe_timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as he:
            if he.code == 404:
                return False, set()
            raise

        try:
            body = json.loads(raw or "{}")
        except json.JSONDecodeError:
            body = {}

        # Unwrap optional `data` envelope
        node = body.get("data") if isinstance(body.get("data"), dict) else body
        if bool(node.get("uploaded") or node.get("merged") or node.get("completed")):
            return True, set()

        raw_chunks = (
            node.get("uploaded_chunks")
            or node.get("uploadedChunks")
            or node.get("chunks")
            or []
        )
        return False, {int(x) for x in raw_chunks}

    def _prepare_archive(
        self,
        episode_id: str,
        episode_dir: Path,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Tuple[Path, str]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tar_path = self.cache_dir / f"{episode_id}.tar"
        hash_path = self.cache_dir / f"{episode_id}.sha256"

        if tar_path.exists() and hash_path.exists() and tar_path.stat().st_size > 0:
            saved_hash = hash_path.read_text(encoding="utf-8").strip()
            if len(saved_hash) == 64:
                return tar_path, saved_hash

        digest = create_episode_tar(episode_dir, tar_path, cancel_check=cancel_check)
        if cancel_check is not None and cancel_check():
            self._purge_cache_files(episode_id)
            raise UploadCancelledError(f"Upload cancelled for {episode_id}")
        hash_path.write_text(digest, encoding="utf-8")
        return tar_path, digest

    def _purge_cache_files(self, episode_id: str) -> None:
        for ext in (".tar", ".sha256", ".tar.tmp"):
            p = self.cache_dir / f"{episode_id}{ext}"
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _cleanup_archive(self, episode_id: str) -> None:
        if not self.delete_archive_after_upload:
            return
        for ext in (".tar", ".sha256"):
            p = self.cache_dir / f"{episode_id}{ext}"
            p.unlink(missing_ok=True)

    def upload_episode(
        self,
        episode_id: str,
        episode_dir: Path,
        vehicle_id: str,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> Dict[str, Any]:
        def _check_cancel() -> None:
            if cancel_check is not None and cancel_check():
                self._purge_cache_files(episode_id)
                raise UploadCancelledError(f"Upload cancelled for {episode_id}")

        _check_cancel()
        tar_path, file_hash = self._prepare_archive(
            episode_id, Path(episode_dir), cancel_check=cancel_check
        )
        _check_cancel()

        total_size = tar_path.stat().st_size
        total_chunks = max(1, (total_size + self.chunk_size_bytes - 1) // self.chunk_size_bytes)
        file_name = f"{episode_id}.tar"

        already_merged, done_chunks = self._query_remote_status(file_hash)
        _check_cancel()
        if already_merged:
            if progress_cb:
                progress_cb(total_size, max(1, total_size))
            self._cleanup_archive(episode_id)
            return {
                "driver": "http_chunk",
                "file_hash": file_hash,
                "uploaded_bytes": total_size,
                "resumed_chunks": total_chunks,
                "already_merged": True,
            }

        limiter = BandwidthLimiter(self.bandwidth_limit_mbps)
        resumed_count = len(done_chunks)

        # Calculate initial resumed byte count
        completed_bytes = 0
        for c_idx in done_chunks:
            if 0 <= c_idx < total_chunks:
                c_start = c_idx * self.chunk_size_bytes
                completed_bytes += min(self.chunk_size_bytes, total_size - c_start)

        if progress_cb:
            progress_cb(completed_bytes, max(1, total_size))

        chunk_url = f"{self.base_url}/file/upload/chunk"
        try:
            with open(tar_path, "rb") as fp:
                for idx in range(total_chunks):
                    _check_cancel()
                    if idx in done_chunks:
                        continue
                    fp.seek(idx * self.chunk_size_bytes)
                    chunk_bytes = fp.read(self.chunk_size_bytes)

                    chunk_hash = hashlib.sha256(chunk_bytes).hexdigest()
                    fields = {
                        "file_hash": file_hash,
                        "chunk_hash": chunk_hash,
                        "chunk_index": str(idx),
                        "total_chunks": str(total_chunks),
                        "total_size": str(total_size),
                        "file_name": file_name,
                        "vehicle_id": vehicle_id,
                        "vin": vehicle_id,
                    }
                    body, content_type = _encode_multipart_formdata(
                        fields=fields,
                        file_field="file",
                        filename=f"{file_name}.part{idx}",
                        file_bytes=chunk_bytes,
                    )

                    last_err: Optional[Exception] = None
                    for attempt in range(3):
                        _check_cancel()
                        headers = self._auth_headers(f"{file_hash}:{idx}")
                        headers["Content-Type"] = content_type
                        req = urllib.request.Request(chunk_url, data=body, method="POST", headers=headers)
                        try:
                            with urllib.request.urlopen(req, timeout=self.upload_timeout_sec) as resp:
                                if resp.getcode() not in (200, 201, 204):
                                    raise RuntimeError(f"Chunk {idx} unexpected HTTP {resp.getcode()}")
                            last_err = None
                            break
                        except Exception as exc:
                            _check_cancel()
                            last_err = exc
                            time.sleep(0.3 * (attempt + 1))

                    if last_err is not None:
                        raise RuntimeError(f"Failed uploading chunk {idx}/{total_chunks}: {last_err}")

                    _check_cancel()
                    limiter.consume(len(chunk_bytes))
                    completed_bytes += len(chunk_bytes)
                    if progress_cb:
                        progress_cb(completed_bytes, max(1, total_size))
        except UploadCancelledError:
            self._purge_cache_files(episode_id)
            raise

        # Request server-side chunk merge
        _check_cancel()
        merge_url = f"{self.base_url}/file/upload/merge"
        merge_payload = json.dumps(
            {
                "file_hash": file_hash,
                "file_name": file_name,
                "total_chunks": total_chunks,
                "total_size": total_size,
                "vehicle_id": vehicle_id,
                "vin": vehicle_id,
            }
        ).encode("utf-8")
        m_headers = self._auth_headers(file_hash)
        m_headers["Content-Type"] = "application/json"
        m_req = urllib.request.Request(merge_url, data=merge_payload, method="POST", headers=m_headers)
        with urllib.request.urlopen(m_req, timeout=self.upload_timeout_sec) as m_resp:
            if m_resp.getcode() not in (200, 201, 204):
                raise RuntimeError(f"Merge failed with HTTP {m_resp.getcode()}")

        _check_cancel()
        self._cleanup_archive(episode_id)
        return {
            "driver": "http_chunk",
            "file_hash": file_hash,
            "uploaded_bytes": total_size,
            "total_chunks": total_chunks,
            "resumed_chunks": resumed_count,
            "already_merged": False,
        }
