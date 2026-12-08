"""CLI entry points for launching the standalone AGV Data Loop Console and Episode Validator."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path
from typing import List, Optional

from ..config import list_available_profiles, load_config
from ..core.engine import DataLoopEngine
from ..core.validator import validate_episode
from .server import AgvLoopHttpServer


def _has_gui_display() -> bool:
    """Avoid spawning terminal browsers (w3m/lynx) when invoked over headless SSH on Linux."""
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_ui_window(url: str, app_mode: bool = False) -> None:
    """Open UI in chromeless standalone desktop app window when available, else standard browser."""
    if not _has_gui_display():
        return
    if app_mode:
        candidates: List[str] = []
        if sys.platform.startswith("win"):
            candidates.extend(
                [
                    "msedge",
                    "chrome",
                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                ]
            )
        else:
            candidates.extend(
                ["chromium-browser", "chromium", "google-chrome", "google-chrome-stable", "microsoft-edge"]
            )
        for exe in candidates:
            resolved = exe if Path(exe).is_file() else shutil.which(exe)
            if resolved:
                try:
                    subprocess.Popen(
                        [resolved, f"--app={url}"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    continue
    try:
        webbrowser.open(url)
    except Exception:
        pass


def _probe_existing_instance(port: int) -> Optional[dict]:
    if port <= 0:
        return None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and "profile_name" in data and "sensors" in data:
                return data
    except Exception:
        pass
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agv-data-loop",
        description="AGV 独立数据闭环工具 (免主工程编译 | SocketCAN + ROS2/V4L2 + Zarr/MP4 + SQLite + 断点续传)",
    )
    parser.add_argument(
        "--profile",
        default="clamp_newcar",
        help=f"车型配置名称或 YAML 路径 (可用: {', '.join(list_available_profiles()) or 'clamp_newcar'})",
    )
    parser.add_argument("--sim", action="store_true", help="强制启用全链路仿真模式 (无硬件PC直接测试)")
    parser.add_argument("--host", default=None, help="Web 控制台监听地址 (默认读取 YAML)")
    parser.add_argument("--port", type=int, default=None, help="Web 控制台端口 (默认 8088)")
    parser.add_argument("--storage-dir", default=None, help="覆盖本地数据存储根目录")
    parser.add_argument("--target-url", default=None, help="覆盖默认上传目标地址 (file:// 或 http://)")
    parser.add_argument("--auto-record", action="store_true", help="启动后立即开始采集")
    parser.add_argument("--vla-only", action="store_true", help="仅采 VLA 数据 (相机 + CAN 状态，跳过激光雷达点云)")
    parser.add_argument("--auto-bringup", action="store_true", help="启动时自动检查并拉起未运行的 CAN 与感知驱动")
    parser.add_argument("--no-auto-bringup", action="store_true", help="禁用自动拉起传感器驱动（仅只读监听）")
    parser.add_argument("--open-browser", action="store_true", help="启动后自动弹出浏览器控制台")
    parser.add_argument("--open-app", action="store_true", help="以无地址栏独立桌面应用窗口打开界面")

    args = parser.parse_args(argv)
    cfg = load_config(args.profile)

    if args.sim:
        cfg.simulation_mode = True
    if args.vla_only:
        cfg.alignment.record_mode = "vla_only"
    if args.auto_bringup:
        cfg.auto_bringup_sensors = True
    if args.no_auto_bringup:
        cfg.auto_bringup_sensors = False
    if args.host:
        cfg.web.host = args.host
    if args.port is not None:
        cfg.web.port = args.port
    if args.storage_dir:
        cfg.storage.root_dir = args.storage_dir
    if args.target_url:
        cfg.upload.target_url = args.target_url

    # Deduplication guard: if an instance is already running on this port, reuse cleanly
    existing = _probe_existing_instance(cfg.web.port)
    if existing is not None:
        url = f"http://127.0.0.1:{cfg.web.port}"
        print("=" * 68)
        print(
            f"  ✅ AGV 数据闭环服务已在运行 (配置: {existing.get('profile_name')}, 车辆: {existing.get('vehicle_id')})"
        )
        print(f"  控制台   : {url} (跳过重复启动)")
        print("=" * 68)
        if args.open_app or args.open_browser:
            _open_ui_window(url, app_mode=bool(args.open_app))
        return 0

    engine = DataLoopEngine(cfg)
    try:
        server = AgvLoopHttpServer((cfg.web.host, cfg.web.port), engine)
    except OSError as exc:
        engine.stop()
        if exc.errno in (errno.EADDRINUSE, 10048):
            print(f"❌ 端口 {cfg.web.port} 已被其他进程占用，请使用 --port 指定其他端口。", file=sys.stderr)
            return 1
        raise

    engine.start()
    if args.auto_record:
        engine.start_recording(note="cli_auto_record")

    actual_host, actual_port = server.server_address
    browse_host = "127.0.0.1" if actual_host in ("0.0.0.0", "::") else actual_host
    url = f"http://{browse_host}:{actual_port}"

    print("=" * 68)
    print("  AGV 独立数据闭环采集工作台已启动 (Zero Main-Project Dependency)")
    print(f"  车型配置 : {cfg.profile_name} ({'仿真模式' if cfg.simulation_mode else '实车硬件模式'})")
    print(f"  采集模式 : {'仅采 VLA (相机+CAN, 跳过雷达)' if cfg.alignment.record_mode == 'vla_only' else f'全传感器 (雷达 {cfg.alignment.lidar_dtype})'}")
    print(f"  车辆编号 : {cfg.vehicle_id}")
    print(f"  本地数据库: {cfg.storage.resolved_db_path(engine.base_dir)}")
    print(f"  上传地址 : {cfg.upload.target_url} (自动上传: {'开启' if cfg.upload.auto_upload else '关闭'})")
    print(f"  控制台   : {url}")
    print("=" * 68)

    if args.open_app or args.open_browser:
        _open_ui_window(url, app_mode=bool(args.open_app))

    def _handle_sig(*_: object) -> None:
        print("\n正在安全落盘并关闭服务...")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.stop()
        print("已安全退出。")
    return 0


def validate_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agv-loop-validate",
        description="校验采集落盘的 Episode 目录完整性 (Zarr + MP4 faststart + 时间戳单调性)",
    )
    parser.add_argument("episode_dir", help="Episode 目录路径")
    args = parser.parse_args(argv)

    report = validate_episode(Path(args.episode_dir))
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
