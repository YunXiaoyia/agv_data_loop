"""Thread-safe SQLite episode database (`catalog.db`) with upload state machine & disk watermark GC."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def normalize_tags(raw: Any) -> List[str]:
    """Normalize episode tags from a comma-separated string or iterable."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in re.split(r"[,，;；]+", raw)]
    elif isinstance(raw, (list, tuple, set)):
        items = []
        for entry in raw:
            if isinstance(entry, str):
                items.extend(part.strip() for part in re.split(r"[,，;；]+", entry))
            elif entry is not None:
                items.append(str(entry).strip())
    else:
        items = [str(raw).strip()]
    out: List[str] = []
    seen = set()
    for tag in items:
        clean = tag[:32]
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
            if len(out) >= 12:
                break
    return out


class SQLiteEpisodeStore:
    """Persistent local database indexing every recorded episode, driving events, and upload state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.recover_interrupted_uploads()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    vehicle_id TEXT NOT NULL,
                    profile_name TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    num_frames INTEGER NOT NULL,
                    rate_hz REAL NOT NULL,
                    local_dir TEXT NOT NULL,
                    local_deleted INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    has_takeover INTEGER NOT NULL DEFAULT 0,
                    takeover_count INTEGER NOT NULL DEFAULT 0,
                    e_stop_count INTEGER NOT NULL DEFAULT 0,
                    manual_mark_count INTEGER NOT NULL DEFAULT 0,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    operator_note TEXT NOT NULL DEFAULT '',
                    valid_status TEXT NOT NULL DEFAULT 'PENDING',
                    valid_errors_json TEXT NOT NULL DEFAULT '[]',
                    upload_status TEXT NOT NULL DEFAULT 'PENDING',
                    upload_target TEXT NOT NULL DEFAULT '',
                    upload_progress REAL NOT NULL DEFAULT 0.0,
                    uploaded_bytes INTEGER NOT NULL DEFAULT 0,
                    upload_retries INTEGER NOT NULL DEFAULT 0,
                    upload_error TEXT NOT NULL DEFAULT '',
                    uploaded_at REAL,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_episodes_start_time ON episodes(start_time DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_upload_status ON episodes(upload_status);
                CREATE INDEX IF NOT EXISTS idx_episodes_takeover ON episodes(has_takeover);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_id TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY(episode_id) REFERENCES episodes(episode_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_events_episode ON events(episode_id);
                """
            )
            existing_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(episodes)").fetchall()
            }
            if "tags_json" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE episodes ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "operator_note" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE episodes ADD COLUMN operator_note TEXT NOT NULL DEFAULT ''"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def recover_interrupted_uploads(self) -> int:
        """Reset episodes left in `UPLOADING` state after power loss back to `PENDING`."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE episodes
                SET upload_status = 'PENDING', updated_at = ?
                WHERE upload_status = 'UPLOADING'
                """,
                (now,),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def register_episode(
        self,
        record: Dict[str, Any],
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            clean_tags = normalize_tags(record.get("tags"))
            clean_note = str(record.get("operator_note", "") or "").strip()[:120]
            self._conn.execute(
                """
                INSERT OR REPLACE INTO episodes (
                    episode_id, vehicle_id, profile_name,
                    start_time, end_time, duration_s, num_frames, rate_hz,
                    local_dir, local_deleted, size_bytes,
                    has_takeover, takeover_count, e_stop_count, manual_mark_count,
                    tags_json, operator_note,
                    valid_status, valid_errors_json,
                    upload_status, upload_target, upload_progress, uploaded_bytes,
                    upload_retries, upload_error, uploaded_at,
                    summary_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                """,
                (
                    str(record["episode_id"]),
                    str(record.get("vehicle_id", "unknown")),
                    str(record.get("profile_name", "default")),
                    float(record.get("start_time", now)),
                    float(record.get("end_time", now)),
                    float(record.get("duration_s", 0.0)),
                    int(record.get("num_frames", 0)),
                    float(record.get("rate_hz", 10.0)),
                    str(record.get("local_dir", "")),
                    int(record.get("local_deleted", 0)),
                    int(record.get("size_bytes", 0)),
                    1 if record.get("has_takeover") else 0,
                    int(record.get("takeover_count", 0)),
                    int(record.get("e_stop_count", 0)),
                    int(record.get("manual_mark_count", 0)),
                    json.dumps(clean_tags, ensure_ascii=False),
                    clean_note,
                    str(record.get("valid_status", "VALID")),
                    json.dumps(record.get("valid_errors", []), ensure_ascii=False),
                    str(record.get("upload_status", "PENDING")),
                    str(record.get("upload_target", "")),
                    float(record.get("upload_progress", 0.0)),
                    int(record.get("uploaded_bytes", 0)),
                    int(record.get("upload_retries", 0)),
                    str(record.get("upload_error", "")),
                    record.get("uploaded_at"),
                    json.dumps(record.get("summary", {}), ensure_ascii=False),
                    float(record.get("created_at", now)),
                    now,
                ),
            )
            self._conn.execute("DELETE FROM events WHERE episode_id = ?", (str(record["episode_id"]),))
            for ev in events or []:
                self._conn.execute(
                    """
                    INSERT INTO events (episode_id, frame_idx, timestamp, event_type, note)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(record["episode_id"]),
                        int(ev.get("frame_idx", 0)),
                        float(ev.get("timestamp", 0.0)),
                        str(ev.get("event_type", "info")),
                        str(ev.get("note", "")),
                    ),
                )
            self._conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["has_takeover"] = bool(d.get("has_takeover", 0))
        d["local_deleted"] = bool(d.get("local_deleted", 0))
        try:
            d["tags"] = normalize_tags(json.loads(d.pop("tags_json", "[]")))
        except Exception:
            d["tags"] = []
        d["operator_note"] = str(d.get("operator_note", "") or "")
        try:
            d["valid_errors"] = json.loads(d.pop("valid_errors_json", "[]"))
        except Exception:
            d["valid_errors"] = []
        try:
            d["summary"] = json.loads(d.pop("summary_json", "{}"))
        except Exception:
            d["summary"] = {}
        return d

    def get_episode(self, episode_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?", (episode_id,)
            ).fetchone()
            if row is None:
                return None
            ep = self._row_to_dict(row)
            ev_rows = self._conn.execute(
                "SELECT frame_idx, timestamp, event_type, note FROM events WHERE episode_id = ? ORDER BY frame_idx ASC",
                (episode_id,),
            ).fetchall()
            ep["events"] = [dict(r) for r in ev_rows]
            return ep

    def list_episodes(
        self,
        upload_status: Optional[str] = None,
        only_takeover: bool = False,
        only_important: bool = False,
        valid_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if upload_status:
            clauses.append("upload_status = ?")
            params.append(upload_status)
        if valid_status:
            clauses.append("valid_status = ?")
            params.append(valid_status)
        if only_takeover:
            clauses.append("has_takeover = 1")
        if only_important:
            clauses.append(
                "(has_takeover = 1 OR e_stop_count > 0 OR manual_mark_count > 0 OR tags_json != '[]')"
            )

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM episodes {where_sql} ORDER BY start_time DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def claim_next_upload_candidate(
        self, max_retries: int = 5, specific_episode_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Atomically select and transition the next uploadable episode into `UPLOADING`."""
        now = time.time()
        with self._lock:
            if specific_episode_id:
                row = self._conn.execute(
                    """
                    SELECT * FROM episodes
                    WHERE episode_id = ? AND local_deleted = 0 AND valid_status = 'VALID'
                    """,
                    (specific_episode_id,),
                ).fetchone()
            else:
                # Prioritize important (takeover / manual mark / tagged) episodes first;
                # apply exponential retry backoff on FAILED episodes so brief network drops don't exhaust retries in 50ms.
                row = self._conn.execute(
                    """
                    SELECT * FROM episodes
                    WHERE local_deleted = 0
                      AND valid_status = 'VALID'
                      AND (
                            upload_status = 'PENDING'
                            OR (
                                 upload_status = 'FAILED'
                                 AND upload_retries < ?
                                 AND (? - updated_at) >= MIN(60.0, (1 << MIN(upload_retries, 6)))
                               )
                          )
                    ORDER BY (
                        has_takeover
                        + manual_mark_count
                        + e_stop_count
                        + (CASE WHEN tags_json != '[]' THEN 1 ELSE 0 END)
                    ) DESC, start_time ASC
                    LIMIT 1
                    """,
                    (int(max_retries), now),
                ).fetchone()

            if row is None:
                return None

            ep_id = str(row["episode_id"])
            self._conn.execute(
                """
                UPDATE episodes
                SET upload_status = 'UPLOADING', upload_error = '', updated_at = ?
                WHERE episode_id = ?
                """,
                (now, ep_id),
            )
            self._conn.commit()
            return self.get_episode(ep_id)

    def update_upload_progress(
        self, episode_id: str, progress_pct: float, uploaded_bytes: int, target_url: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE episodes
                SET upload_progress = ?, uploaded_bytes = ?, upload_target = ?, updated_at = ?
                WHERE episode_id = ?
                """,
                (
                    round(min(100.0, max(0.0, float(progress_pct))), 2),
                    int(uploaded_bytes),
                    str(target_url),
                    time.time(),
                    episode_id,
                ),
            )
            self._conn.commit()

    def mark_upload_completed(self, episode_id: str, target_url: str, uploaded_bytes: int) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE episodes
                SET upload_status = 'UPLOADED',
                    upload_progress = 100.0,
                    uploaded_bytes = ?,
                    upload_target = ?,
                    upload_error = '',
                    uploaded_at = ?,
                    updated_at = ?
                WHERE episode_id = ?
                """,
                (int(uploaded_bytes), str(target_url), now, now, episode_id),
            )
            self._conn.commit()

    def mark_upload_failed(self, episode_id: str, error_msg: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE episodes
                SET upload_status = 'FAILED',
                    upload_retries = upload_retries + 1,
                    upload_error = ?,
                    updated_at = ?
                WHERE episode_id = ?
                """,
                (str(error_msg)[:500], now, episode_id),
            )
            self._conn.commit()

    def reset_upload_for_retry(self, episode_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE episodes
                SET upload_status = 'PENDING',
                    upload_retries = 0,
                    upload_error = '',
                    upload_progress = 0.0,
                    updated_at = ?
                WHERE episode_id = ? AND local_deleted = 0
                """,
                (time.time(), episode_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def _purge_upload_cache(self, episode_id: str) -> None:
        cache_dir = self.db_path.parent / ".upload_cache"
        for ext in (".tar", ".sha256", ".tar.tmp"):
            stale = cache_dir / f"{episode_id}{ext}"
            if stale.is_file():
                try:
                    stale.unlink()
                except OSError:
                    pass

    def delete_episode(
        self, episode_id: str, delete_local_files: bool = True, force: bool = False
    ) -> bool:
        ep = self.get_episode(episode_id)
        if ep is None:
            return False
        if not force and ep.get("upload_status") == "UPLOADING":
            raise RuntimeError(f"Episode {episode_id} is currently uploading; pause upload first")
        if delete_local_files and ep.get("local_dir"):
            p = Path(ep["local_dir"])
            if p.exists() and p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
        if delete_local_files:
            self._purge_upload_cache(episode_id)
        with self._lock:
            self._conn.execute("DELETE FROM events WHERE episode_id = ?", (episode_id,))
            self._conn.execute("DELETE FROM episodes WHERE episode_id = ?", (episode_id,))
            self._conn.commit()
        return True

    def update_episode_labels(
        self,
        episode_id: str,
        tags: Any = None,
        operator_note: Optional[str] = None,
        clear_e_stop: bool = False,
        clear_manual_mark: bool = False,
        clear_takeover: bool = False,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Update custom tags / operator note or clear mis-triggered event flags across DB & metadata.json."""
        ep = self.get_episode(episode_id)
        if ep is None:
            return None
        if not force and ep.get("upload_status") == "UPLOADING":
            raise RuntimeError(f"Episode {episode_id} is currently uploading; pause upload first")

        clean_tags = normalize_tags(tags) if tags is not None else list(ep.get("tags") or [])
        clean_note = (
            str(operator_note).strip()[:120]
            if operator_note is not None
            else str(ep.get("operator_note") or "")
        )

        clear_specs = (
            (clear_e_stop, "e_stop", "e_stop_count", None),
            (clear_manual_mark, "manual_mark", "manual_mark_count", None),
            (clear_takeover, "human_takeover", "takeover_count", "has_takeover"),
        )
        now = time.time()
        cleared_types: List[str] = []
        sql_sets = ["tags_json = ?", "operator_note = ?", "updated_at = ?"]
        sql_params: List[Any] = [json.dumps(clean_tags, ensure_ascii=False), clean_note, now]
        if force and ep.get("upload_status") == "UPLOADING":
            sql_sets.extend(
                ["upload_status = 'PENDING'", "upload_progress = 0.0", "upload_error = ''"]
            )
        for should_clear, ev_type, cnt_col, flag_col in clear_specs:
            if should_clear:
                cleared_types.append(ev_type)
                sql_sets.append(f"{cnt_col} = 0")
                if flag_col:
                    sql_sets.append(f"{flag_col} = 0")

        with self._lock:
            self._conn.execute(
                f"UPDATE episodes SET {', '.join(sql_sets)} WHERE episode_id = ?",
                (*sql_params, episode_id),
            )
            if cleared_types:
                placeholders = ",".join("?" for _ in cleared_types)
                self._conn.execute(
                    f"DELETE FROM events WHERE episode_id = ? AND event_type IN ({placeholders})",
                    (episode_id, *cleared_types),
                )

            if not ep.get("local_deleted") and ep.get("local_dir"):
                ep_dir = Path(str(ep["local_dir"]))
                meta_path = ep_dir / "metadata.json"
                if meta_path.is_file():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    meta["tags"] = clean_tags
                    meta["operator_note"] = clean_note
                    ctx = meta.setdefault("context", {})
                    if clear_e_stop:
                        ctx["e_stop_count"] = 0
                    if clear_manual_mark:
                        ctx["manual_mark_count"] = 0
                    if clear_takeover:
                        ctx["has_takeover"] = False
                        ctx["takeover_count"] = 0
                    if cleared_types and isinstance(ctx.get("events"), list):
                        cleared_set = set(cleared_types)
                        ctx["events"] = [
                            ev
                            for ev in ctx["events"]
                            if str(ev.get("event_type", "")) not in cleared_set
                        ]
                    tmp_meta = ep_dir / ".metadata.json.tmp"
                    tmp_meta.write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    os.replace(tmp_meta, meta_path)
                    new_size = sum(
                        f.stat().st_size for f in ep_dir.rglob("*") if f.is_file()
                    )
                    self._conn.execute(
                        "UPDATE episodes SET size_bytes = ? WHERE episode_id = ?",
                        (int(new_size), episode_id),
                    )

            self._purge_upload_cache(episode_id)
            self._conn.commit()
        return self.get_episode(episode_id)

    def get_stats(self, storage_root: Optional[Path] = None) -> Dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            by_status_rows = self._conn.execute(
                "SELECT upload_status, COUNT(*) AS cnt FROM episodes GROUP BY upload_status"
            ).fetchall()
            by_status = {str(r["upload_status"]): int(r["cnt"]) for r in by_status_rows}
            takeovers = self._conn.execute(
                "SELECT COUNT(*) FROM episodes WHERE has_takeover = 1"
            ).fetchone()[0]
            local_bytes = self._conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM episodes WHERE local_deleted = 0"
            ).fetchone()[0]

        disk_info: Dict[str, Any] = {}
        check_dir = storage_root if (storage_root and storage_root.exists()) else self.db_path.parent
        try:
            usage = shutil.disk_usage(str(check_dir))
            used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 0.0
            disk_info = {
                "total_gb": round(usage.total / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "free_gb": round(usage.free / (1024**3), 2),
                "used_pct": round(used_pct, 1),
            }
        except Exception:
            pass

        return {
            "total_episodes": int(total),
            "takeover_episodes": int(takeovers),
            "local_bytes": int(local_bytes),
            "local_mb": round(int(local_bytes) / (1024**2), 2),
            "upload_counts": {
                "PENDING": by_status.get("PENDING", 0),
                "UPLOADING": by_status.get("UPLOADING", 0),
                "UPLOADED": by_status.get("UPLOADED", 0),
                "FAILED": by_status.get("FAILED", 0),
            },
            "disk": disk_info,
        }

    def run_disk_gc(
        self,
        storage_root: Path,
        max_disk_usage_pct: float = 85.0,
        max_local_gb: float = 0.0,
        protect_important: bool = True,
    ) -> List[str]:
        """Evict oldest `UPLOADED` local episode directories when disk usage exceeds watermark."""
        storage_root = Path(storage_root)
        if not storage_root.exists():
            return []

        def _over_limit() -> bool:
            if max_local_gb > 0:
                with self._lock:
                    cur_bytes = self._conn.execute(
                        "SELECT COALESCE(SUM(size_bytes), 0) FROM episodes WHERE local_deleted = 0"
                    ).fetchone()[0]
                if (cur_bytes / (1024**3)) > max_local_gb:
                    return True
            try:
                u = shutil.disk_usage(str(storage_root))
                if u.total > 0 and (u.used / u.total * 100.0) > max_disk_usage_pct:
                    return True
            except Exception:
                pass
            return False

        if not _over_limit():
            return []

        with self._lock:
            cond = (
                "AND has_takeover = 0 AND manual_mark_count = 0 AND e_stop_count = 0 AND tags_json = '[]'"
                if protect_important
                else ""
            )
            candidates = self._conn.execute(
                f"""
                SELECT episode_id, local_dir FROM episodes
                WHERE upload_status = 'UPLOADED' AND local_deleted = 0 {cond}
                ORDER BY start_time ASC
                """
            ).fetchall()

        evicted: List[str] = []
        for row in candidates:
            if not _over_limit():
                break
            ep_id = str(row["episode_id"])
            ep_dir = Path(str(row["local_dir"]))
            if ep_dir.exists() and ep_dir.is_dir():
                shutil.rmtree(ep_dir, ignore_errors=True)
            with self._lock:
                self._conn.execute(
                    "UPDATE episodes SET local_deleted = 1, updated_at = ? WHERE episode_id = ?",
                    (time.time(), ep_id),
                )
                self._conn.commit()
            evicted.append(ep_id)

        return evicted
