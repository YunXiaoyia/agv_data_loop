"""Stdlib `ThreadingHTTPServer` REST API & static UI server for `agv_data_loop`."""

from __future__ import annotations

import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..core.engine import DataLoopEngine


STATIC_DIR = Path(__file__).resolve().parent / "static"


class AgvLoopHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], engine: DataLoopEngine) -> None:
        self.engine = engine
        super().__init__(server_address, _AgvRequestHandler)


MAX_JSON_BODY_BYTES = 1024 * 1024  # 1 MiB


def _validate_safe_id(val: str) -> str:
    if not val or "/" in val or "\\" in val or ".." in val:
        raise ValueError(f"Invalid identifier: {val!r}")
    return val


class _AgvRequestHandler(BaseHTTPRequestHandler):
    server: AgvLoopHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > MAX_JSON_BODY_BYTES:
            raise ValueError(f"Payload exceeds {MAX_JSON_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        eng = self.server.engine

        try:
            if path in ("/", "/index.html"):
                html_path = STATIC_DIR / "index.html"
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/status":
                self._send_json(eng.get_dashboard_status())
                return

            if path == "/api/settings":
                self._send_json(eng.get_settings())
                return

            if path == "/api/can/status":
                self._send_json(eng.can_status())
                return

            if path == "/api/cameras/config":
                self._send_json(
                    {
                        "ok": True,
                        "master_sensor": eng.aligner.master_sensor,
                        "cameras": eng.get_camera_configs(),
                    }
                )
                return

            if path == "/api/episodes":
                upload_status = qs.get("upload_status", [None])[0]
                valid_status = qs.get("valid_status", [None])[0]
                only_takeover = qs.get("only_takeover", ["0"])[0] in ("1", "true", "True")
                only_important = qs.get("only_important", ["0"])[0] in ("1", "true", "True")
                limit = int(qs.get("limit", ["100"])[0])
                items = eng.store.list_episodes(
                    upload_status=upload_status or None,
                    valid_status=valid_status or None,
                    only_takeover=only_takeover,
                    only_important=only_important,
                    limit=limit,
                )
                self._send_json({"episodes": items})
                return

            if path.startswith("/api/episodes/"):
                ep_id = _validate_safe_id(urllib.parse.unquote(path[len("/api/episodes/") :].strip("/")))
                ep = eng.store.get_episode(ep_id)
                if ep is None:
                    self._send_json({"error": "episode_not_found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(ep)
                return

            if path.startswith("/api/cameras/") and path.endswith("/preview.png"):
                cam_name = urllib.parse.unquote(
                    path[len("/api/cameras/") : -len("/preview.png")].strip("/")
                )
                png = eng.get_camera_preview_png(cam_name)
                if png is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                else:
                    self._send_bytes(png, "image/png")
                return

            if path.startswith("/api/cameras/") and path.endswith("/preview.jpg"):
                cam_name = urllib.parse.unquote(
                    path[len("/api/cameras/") : -len("/preview.jpg")].strip("/")
                )
                res = eng.get_camera_preview_jpeg(cam_name)
                if res is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                else:
                    self._send_bytes(res[0], res[1])
                return

            self._send_json({"error": f"Unknown endpoint {path}"}, status=HTTPStatus.NOT_FOUND)
        except ValueError as bad_req:
            self._send_json({"ok": False, "error": str(bad_req)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        eng = self.server.engine

        try:
            body = self._read_json_body()

            if path == "/api/record/start":
                res = eng.start_recording(
                    note=str(body.get("note", "")),
                    tags=body.get("tags"),
                )
                self._send_json(res)
                return

            if path == "/api/record/stop":
                res = eng.stop_recording(wait=True)
                self._send_json(res)
                return

            if path == "/api/record/mark":
                res = eng.mark_event(note=str(body.get("note", "operator_bookmark")))
                self._send_json(res)
                return

            if path == "/api/sim/takeover":
                if eng.sim_collector is not None:
                    eng.sim_collector.trigger_simulated_takeover(
                        duration_s=float(body.get("duration_s", 2.0))
                    )
                    self._send_json({"ok": True, "message": "已触发模拟人工接管 (Auto -> Manual)"})
                else:
                    self._send_json({"ok": False, "message": "非仿真模式"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/settings":
                updated = eng.update_settings(body)
                self._send_json({"ok": True, "settings": updated})
                return

            if path == "/api/upload/test":
                target_url: Optional[str] = body.get("target_url")
                res = eng.upload_manager.test_target(target_url)
                self._send_json(res)
                return

            if path == "/api/upload/pause":
                eng.upload_manager.set_paused(bool(body.get("paused", True)))
                self._send_json({"ok": True, "paused": eng.upload_manager.paused})
                return

            if path == "/api/perception/start":
                ws_dir: Optional[str] = body.get("workspace_dir")
                res = eng.start_perception(workspace_dir=ws_dir)
                self._send_json(res)
                return

            if path == "/api/perception/stop":
                res = eng.stop_perception()
                self._send_json(res)
                return

            if path == "/api/can/up":
                res = eng.bring_up_can()
                self._send_json(res)
                return

            if path == "/api/system/ensure_ready":
                ws_dir = body.get("workspace_dir")
                res = eng.ensure_sensors_ready(workspace_dir=ws_dir)
                self._send_json(res)
                return

            if path == "/api/system/lidar_dtype":
                if "mapping_mode" in body and "lidar_dtype" not in body:
                    target_dt = "float32" if bool(body["mapping_mode"]) else "float16"
                else:
                    target_dt = str(body.get("lidar_dtype", "float16"))
                res = eng.set_lidar_dtype(target_dt)
                status_code = HTTPStatus.CONFLICT if res.get("recording") else HTTPStatus.OK
                self._send_json(res, status=status_code)
                return

            if path == "/api/system/record_mode":
                if "record_mode" in body:
                    target_mode = str(body.get("record_mode", "full"))
                elif "vla_only" in body:
                    target_mode = "vla_only" if bool(body["vla_only"]) else "full"
                else:
                    target_mode = "full"
                res = eng.set_record_mode(target_mode)
                status_code = HTTPStatus.CONFLICT if res.get("recording") else HTTPStatus.OK
                self._send_json(res, status=status_code)
                return

            if path == "/api/cameras/config":
                cam_updates = body.get("cameras", body)
                persist = bool(body.get("persist", True)) if "cameras" in body else True
                res = eng.update_camera_configs(cam_updates, persist=persist)
                status_code = HTTPStatus.CONFLICT if res.get("recording") else HTTPStatus.OK
                self._send_json(res, status=status_code)
                return

            if path == "/api/cameras/probe":
                auto_apply = bool(body.get("auto_apply", False))
                fallback_mode = str(body.get("fallback_mode", "mock_black"))
                max_devices = int(body.get("max_devices", 8))
                res = eng.probe_cameras(
                    auto_apply=auto_apply,
                    fallback_mode=fallback_mode,
                    max_devices=max_devices,
                )
                status_code = HTTPStatus.CONFLICT if res.get("recording") else HTTPStatus.OK
                self._send_json(res, status=status_code)
                return

            if path.startswith("/api/episodes/") and path.endswith("/upload"):
                ep_id = _validate_safe_id(
                    urllib.parse.unquote(path[len("/api/episodes/") : -len("/upload")].strip("/"))
                )
                ok = eng.upload_manager.enqueue_episode_now(ep_id)
                self._send_json({"ok": ok, "episode_id": ep_id})
                return

            if path.startswith("/api/episodes/") and path.endswith("/labels"):
                ep_id = _validate_safe_id(
                    urllib.parse.unquote(path[len("/api/episodes/") : -len("/labels")].strip("/"))
                )
                updated = eng.update_episode_labels(
                    ep_id,
                    tags=body.get("tags") if "tags" in body else None,
                    operator_note=str(body["operator_note"]) if "operator_note" in body else None,
                    clear_e_stop=bool(body.get("clear_e_stop", False)),
                    clear_manual_mark=bool(body.get("clear_manual_mark", False)),
                    clear_takeover=bool(body.get("clear_takeover", False)),
                )
                if updated is None:
                    self._send_json({"ok": False, "error": "episode_not_found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"ok": True, "episode": updated})
                return

            self._send_json({"error": f"Unknown POST endpoint {path}"}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError) as bad_req:
            self._send_json({"ok": False, "error": str(bad_req)}, status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as conflict:
            self._send_json({"ok": False, "error": str(conflict)}, status=HTTPStatus.CONFLICT)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        eng = self.server.engine

        try:
            if path.startswith("/api/episodes/"):
                ep_id = _validate_safe_id(urllib.parse.unquote(path[len("/api/episodes/") :].strip("/")))
                force = qs.get("force", ["0"])[0] in ("1", "true", "True")
                ok = eng.delete_episode(ep_id, force=force)
                if not ok:
                    self._send_json({"ok": False, "error": "episode_not_found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"ok": True, "episode_id": ep_id})
                return
            self._send_json({"error": f"Unknown DELETE endpoint {path}"}, status=HTTPStatus.NOT_FOUND)
        except ValueError as bad_req:
            self._send_json({"ok": False, "error": str(bad_req)}, status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as conflict:
            self._send_json({"ok": False, "error": str(conflict)}, status=HTTPStatus.CONFLICT)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
