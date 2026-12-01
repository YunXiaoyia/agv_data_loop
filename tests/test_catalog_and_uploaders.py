from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agv_data_loop.catalog.sqlite_store import SQLiteEpisodeStore
from agv_data_loop.uploader.base import sha256_file
from agv_data_loop.uploader.http_chunk import HttpChunkDriver
from agv_data_loop.uploader.local_sync import LocalSyncDriver


def _parse_multipart(content_type: str, body: bytes) -> tuple[Dict[str, str], bytes]:
    boundary_token = content_type.split("boundary=")[-1].strip().strip('"').encode("utf-8")
    delim = b"--" + boundary_token
    fields: Dict[str, str] = {}
    file_bytes = b""

    for part in body.split(delim):
        if not part or part.strip() in (b"", b"--"):
            continue
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if b"\r\n\r\n" not in part:
            continue
        hdr_raw, payload = part.split(b"\r\n\r\n", 1)
        hdr_txt = hdr_raw.decode("utf-8", errors="ignore")
        name = ""
        is_file = False
        for token in hdr_txt.split(";"):
            tok = token.strip()
            if tok.startswith("name="):
                name = tok.split("=", 1)[1].strip('"')
            elif tok.startswith("filename="):
                is_file = True
        if is_file:
            file_bytes = payload
        elif name:
            fields[name] = payload.decode("utf-8")

    return fields, file_bytes


class MockChunkServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, upload_root: Path, preseed_chunk0_for_resume: bool = False) -> None:
        self.upload_root = upload_root
        self.chunks_dir = upload_root / "_chunks"
        self.merged_dir = upload_root / "_merged"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.merged_dir.mkdir(parents=True, exist_ok=True)
        self.preseed_chunk0_for_resume = preseed_chunk0_for_resume
        self.received_chunks: Dict[str, List[int]] = {}
        self.merged_hashes: Dict[str, Path] = {}
        super().__init__(("127.0.0.1", 0), _MockUploadHandler)


class _MockUploadHandler(BaseHTTPRequestHandler):
    server: MockChunkServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, obj: Any, code: int = HTTPStatus.OK) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.startswith("/file/upload/status/"):
            fhash = self.path.split("/")[-1]
            cdir = self.server.chunks_dir / fhash
            done = []
            if cdir.exists():
                done = sorted(int(p.stem) for p in cdir.glob("*.part"))
            merged = fhash in self.server.merged_hashes
            self._json({"uploaded": merged, "uploaded_chunks": done})
            return
        self._json({"error": "not found"}, code=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length)

        if self.path == "/file/upload/chunk":
            ctype = self.headers.get("Content-Type", "")
            fields, file_bytes = _parse_multipart(ctype, raw)
            fhash = fields["file_hash"]
            idx = int(fields["chunk_index"])
            cdir = self.server.chunks_dir / fhash
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / f"{idx}.part").write_bytes(file_bytes)
            self.server.received_chunks.setdefault(fhash, []).append(idx)
            self._json({"ok": True, "chunk_index": idx})
            return

        if self.path == "/file/upload/merge":
            req = json.loads(raw.decode("utf-8"))
            fhash = req["file_hash"]
            fname = req["file_name"]
            total_chunks = int(req["total_chunks"])
            cdir = self.server.chunks_dir / fhash
            out_path = self.server.merged_dir / fname
            with open(out_path, "wb") as out_fp:
                for i in range(total_chunks):
                    out_fp.write((cdir / f"{i}.part").read_bytes())
            self.server.merged_hashes[fhash] = out_path
            self._json({"ok": True, "merged_path": str(out_path)})
            return

        self._json({"error": "not found"}, code=HTTPStatus.NOT_FOUND)


def _create_dummy_episode(ep_dir: Path, payload_kb: int = 120) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "metadata.json").write_text('{"episode_id": "ep_test"}', encoding="utf-8")
    (ep_dir / "videos").mkdir(exist_ok=True)
    (ep_dir / "videos" / "front_cam.mp4").write_bytes(b"MP4DATA" * (payload_kb * 150))


class TestCatalogAndUploaders(unittest.TestCase):
    def test_sqlite_recovery_priority_and_disk_gc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "store"
            ep_dir_normal = root / "episodes" / "ep_normal"
            ep_dir_takeover = root / "episodes" / "ep_takeover"
            ep_dir_normal.mkdir(parents=True)
            ep_dir_takeover.mkdir(parents=True)
            (ep_dir_normal / "blob.bin").write_bytes(b"x" * 1024 * 600)
            (ep_dir_takeover / "blob.bin").write_bytes(b"y" * 1024 * 600)

            store = SQLiteEpisodeStore(root / "catalog.db")
            try:
                store.register_episode(
                    {
                        "episode_id": "ep_normal",
                        "start_time": 100.0,
                        "end_time": 110.0,
                        "duration_s": 10.0,
                        "num_frames": 50,
                        "local_dir": str(ep_dir_normal),
                        "size_bytes": 1024 * 600,
                        "has_takeover": False,
                        "upload_status": "UPLOADED",
                    }
                )
                store.register_episode(
                    {
                        "episode_id": "ep_takeover",
                        "start_time": 120.0,
                        "end_time": 130.0,
                        "duration_s": 10.0,
                        "num_frames": 50,
                        "local_dir": str(ep_dir_takeover),
                        "size_bytes": 1024 * 600,
                        "has_takeover": True,
                        "takeover_count": 1,
                        "upload_status": "UPLOADING",  # Simulate crash mid-upload
                    }
                )

                # Simulate process restart -> stale UPLOADING resets to PENDING
                recovered = store.recover_interrupted_uploads()
                self.assertEqual(recovered, 1)

                nxt = store.claim_next_upload_candidate()
                self.assertIsNotNone(nxt)
                self.assertEqual(nxt["episode_id"], "ep_takeover")
                store.mark_upload_completed("ep_takeover", "file://dst", 1024 * 600)

                # Trigger GC with low max_local_gb -> normal evicted, takeover protected!
                evicted = store.run_disk_gc(
                    storage_root=root, max_disk_usage_pct=99.0, max_local_gb=0.0001, protect_important=True
                )
                self.assertEqual(evicted, ["ep_normal"])
                self.assertFalse(ep_dir_normal.exists())
                self.assertTrue(ep_dir_takeover.exists())
            finally:
                store.close()

    def test_local_sync_driver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_ep = Path(tmp) / "src" / "ep_001"
            _create_dummy_episode(src_ep, payload_kb=10)
            dest_root = Path(tmp) / "usb_drive"

            driver = LocalSyncDriver(target_url=dest_root.as_uri())
            probe = driver.test_connection()
            self.assertTrue(probe["ok"])

            progress_calls = []
            res = driver.upload_episode(
                "ep_001", src_ep, vehicle_id="car01", progress_cb=lambda d, t: progress_calls.append((d, t))
            )
            self.assertGreater(res["uploaded_bytes"], 0)
            self.assertGreater(len(progress_calls), 0)
            self.assertTrue((dest_root / "car01" / "ep_001" / "SHA256SUMS.txt").exists())

    def test_http_chunk_resumable_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_ep = tmp_path / "src" / "ep_http_01"
            _create_dummy_episode(src_ep, payload_kb=100)

            srv = MockChunkServer(tmp_path / "server_store")
            srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_thread.start()
            base_url = f"http://127.0.0.1:{srv.server_address[1]}"

            try:
                driver = HttpChunkDriver(
                    base_url=base_url,
                    cache_dir=tmp_path / "cache",
                    chunk_size_mb=1,
                    delete_archive_after_upload=True,
                )
                # Force 64KB chunk size so the ~300KB tar splits into multiple chunks
                driver.chunk_size_bytes = 64 * 1024

                conn = driver.test_connection()
                self.assertTrue(conn["ok"])

                # Pre-prepare archive and pre-populate chunk 0 on mock server to test resume skip!
                tar_path, digest = driver._prepare_archive("ep_http_01", src_ep)
                cdir = srv.chunks_dir / digest
                cdir.mkdir(parents=True, exist_ok=True)
                with open(tar_path, "rb") as fp:
                    cdir_part0 = fp.read(driver.chunk_size_bytes)
                (cdir / "0.part").write_bytes(cdir_part0)

                res = driver.upload_episode("ep_http_01", src_ep, vehicle_id="car01")
                self.assertEqual(res["resumed_chunks"], 1)
                self.assertFalse(res["already_merged"])
                # Chunk 0 was skipped and NOT re-uploaded!
                self.assertNotIn(0, srv.received_chunks[digest])
                self.assertIn(1, srv.received_chunks[digest])

                merged_file = srv.merged_hashes[digest]
                self.assertTrue(merged_file.exists())
                self.assertEqual(sha256_file(merged_file), digest)
                # Local cache archive cleaned up after upload
                self.assertFalse(tar_path.exists())
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
