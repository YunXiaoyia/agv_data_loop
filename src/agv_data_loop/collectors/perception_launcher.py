"""Managed ROS2 perception driver launcher for Web UI & CLI one-click start/stop.

Design guarantees:
1. Never runs automatically at startup unless explicitly requested by user action / CLI flag.
2. Prioritizes bundled standalone `driver_ws/install/setup.bash` inside this package, while falling
   back to existing vehicle ROS2 workspaces (`Zcm_High_Lift_Agv`, `Cotton_Agv`, `ros2_ws`) or custom override.
3. Uses bundled `configs/dds/lidar_dds_config.xml` and auto-compiles `configs/dds/socket_hook.c` -> `.so`
   on Linux when needed, eliminating external `/home/nvidia` or `ConfigFile/` dependencies.
4. Only launches drivers required by enabled `source: "ros2"` sensors (never steals `/dev/video*` from `v4l2`).
5. Skips drivers already running externally; tracks only its own spawned process groups (`os.setsid`)
   and terminates them cleanly on Stop or Engine shutdown (zero background ghost processes).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, IO, List, Optional, Sequence, Tuple, Union

from ..config import AppConfig, find_project_root


KNOWN_PERCEPTION_PKGS = (
    "rslidar_sdk",
    "livox_ros_driver2",
    "lslidar_ch_driver",
    "camera_dev",
)


def discover_perception_workspaces(base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan bundled `driver_ws` first, then common vehicle ROS2 workspaces (`install/setup.bash`)."""
    candidates: List[Path] = []
    if base_dir is not None:
        resolved_base = base_dir.resolve()
        # 1. Bundled standalone sensor driver workspace inside agv_data_loop
        candidates.append(resolved_base / "driver_ws")
        # 2. Sibling vehicle workspaces next to agv_data_loop (e.g. /media/.../Zcm_Flip_Agv)
        for sib in ("Zcm_Flip_Agv", "Zcm_High_Lift_Agv", "Cotton_Agv", "ros2_ws"):
            candidates.append(resolved_base.parent / sib)
        # 3. Legacy parent workspace fallback (e.g. <ws>/tools/agv_data_loop -> <ws>)
        candidates.append(resolved_base.parent.parent)

    proj_root = find_project_root()
    candidates.append(proj_root / "driver_ws")

    home = Path.home()
    for root_dir in (home / "Desktop" / "work", home / "work", home, Path("/opt")):
        if not root_dir.exists() or not root_dir.is_dir():
            continue
        for preferred in (
            "agv_data_loop/driver_ws",
            "Zcm_Flip_Agv",
            "Zcm_High_Lift_Agv",
            "Cotton_Agv",
            "ros2_ws",
        ):
            try:
                p = root_dir / preferred
                if p.exists():
                    candidates.append(p)
            except OSError:
                pass
        try:
            for child in sorted(root_dir.iterdir()):
                try:
                    if child.is_dir() and not child.name.startswith("."):
                        candidates.append(child)
                        if (child / "driver_ws").is_dir():
                            candidates.append(child / "driver_ws")
                except OSError:
                    continue
        except OSError:
            pass

    seen: set[str] = set()
    results: List[Dict[str, Any]] = []
    for cand in candidates:
        try:
            resolved = str(cand.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)

            install_dir = Path(resolved) / "install"
            setup_bash = install_dir / "setup.bash"
            if not setup_bash.is_file():
                continue

            pkgs = [pkg for pkg in KNOWN_PERCEPTION_PKGS if (install_dir / pkg).is_dir()]
            if pkgs:
                is_bundled = (
                    base_dir is not None
                    and Path(resolved) == (base_dir.resolve() / "driver_ws")
                ) or Path(resolved) == (proj_root.resolve() / "driver_ws")
                results.append(
                    {
                        "path": resolved,
                        "packages": pkgs,
                        "bundled": is_bundled,
                    }
                )
        except OSError:
            continue

    return results


def _is_external_process_running(patterns: Union[str, Sequence[str]]) -> bool:
    if os.name == "nt":
        return False
    targets = {patterns} if isinstance(patterns, str) else set(patterns)
    if not targets:
        return False
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, stderr=subprocess.DEVNULL)
        my_pid = os.getpid()
        for line in out.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                pid, args = int(parts[0]), parts[1]
                if pid == my_pid:
                    continue
                tokens = args.split()
                if not tokens:
                    continue
                exe_base = os.path.basename(tokens[0])
                if exe_base in targets:
                    return True
    except Exception:
        pass
    return False


def _ensure_compiled_socket_hook(dds_dir: Path, so_name: str = "socket_hook.so") -> Optional[Path]:
    """Compile `socket_hook.c` -> `socket_hook.so` on Linux if missing."""
    target_so = dds_dir / so_name
    if target_so.is_file():
        return target_so
    if os.name == "nt":
        return None
    src_name = "socket_hook_rtk.c" if "rtk" in so_name else "socket_hook.c"
    src_c = dds_dir / src_name
    if not src_c.is_file() or not shutil.which("gcc"):
        return None

    out_candidates = [target_so, Path(tempfile.gettempdir()) / f"agv_loop_{so_name}"]
    for out_so in out_candidates:
        if out_so.is_file():
            return out_so
        try:
            rc = subprocess.call(
                ["gcc", "-O2", "-shared", "-fPIC", "-o", str(out_so), str(src_c), "-ldl"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if rc == 0 and out_so.is_file():
                return out_so
        except Exception:
            continue
    return None


def _find_dds_asset(ws: Path, filename: str, base_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate a DDS config or LD_PRELOAD helper library from bundled `configs/dds/` or workspace fallbacks."""
    search_dirs: List[Path] = []
    if base_dir is not None:
        search_dirs.append(base_dir.resolve() / "configs" / "dds")
    # If `ws` is `<root>/driver_ws`, check `<root>/configs/dds`
    search_dirs.append(ws.resolve().parent / "configs" / "dds")
    search_dirs.append(ws / "ConfigFile")
    proj_dds = find_project_root() / "configs" / "dds"
    if proj_dds not in search_dirs:
        search_dirs.append(proj_dds)
    search_dirs.extend([Path.home(), Path("/home/nvidia")])

    for d in search_dirs:
        cand = d / filename
        if cand.is_file():
            return cand

    if filename in ("socket_hook.so", "socket_hook_rtk.so"):
        for d in search_dirs:
            if (d / "socket_hook.c").is_file():
                built = _ensure_compiled_socket_hook(d, so_name=filename)
                if built is not None:
                    return built
    return None


def _select_camera_launch_cmd(
    cfg: AppConfig, install_dir: Path, base_dir: Optional[Path] = None
) -> str:
    """Build `camera_dev` launch command, ensuring 10Hz 3-cam YAML for both oldcar and newcar."""
    base_cmd = "ros2 launch camera_dev camera_node.launch.py"
    uses_oldcar_topics = cfg.profile_name == "clamp_oldcar" or any(
        c.source == "ros2" and c.topic.startswith(("/front_camera/", "/left_camera/", "/right_camera/"))
        for c in cfg.enabled_cameras()
    )
    if uses_oldcar_topics:
        candidates = [
            install_dir
            / "camera_dev"
            / "share"
            / "camera_dev"
            / "config"
            / "camera_dev_params_oldcar_3cam.yaml"
        ]
        if base_dir is not None:
            candidates.append(
                base_dir.resolve()
                / "driver_ws"
                / "src"
                / "camera_dev"
                / "config"
                / "camera_dev_params_oldcar_3cam.yaml"
            )
        for cand in candidates:
            if cand.is_file():
                return f"{base_cmd} config_file:='{cand}'"
        return base_cmd

    # When launching camera_dev from an external vehicle workspace (e.g. Zcm_High_Lift_Agv where
    # camera_dev_params_3cam.yaml is 5Hz), override with our bundled 10Hz config if present.
    is_bundled_ws = install_dir.resolve().parent.name == "driver_ws"
    if not is_bundled_ws and base_dir is not None:
        bundled_newcar_cfg = (
            base_dir.resolve()
            / "driver_ws"
            / "src"
            / "camera_dev"
            / "config"
            / "camera_dev_params_3cam.yaml"
        )
        if bundled_newcar_cfg.is_file():
            return f"{base_cmd} config_file:='{bundled_newcar_cfg}'"
    return base_cmd


def _tail_file(path: Path, max_lines: int = 8) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


class PerceptionLauncher:
    """Lifecycle-bound ROS2 perception process manager controlled from the Web Console or CLI."""

    def __init__(self, cfg: AppConfig, base_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.base_dir = (base_dir or find_project_root()).resolve()
        self._lock = threading.Lock()
        self._procs: Dict[str, subprocess.Popen] = {}
        self._log_files: Dict[str, IO[bytes]] = {}
        self._log_paths: Dict[str, Path] = {}
        self._state_file = Path(tempfile.gettempdir()) / "agv_loop_managed_perception.json"
        self._discovered_cache: List[Dict[str, Any]] = []
        self._discovered_at: float = 0.0
        self.last_message: str = ""
        atexit.register(self._atexit_cleanup)

    def _atexit_cleanup(self) -> None:
        try:
            if self._procs:
                self.stop_drivers()
        except Exception:
            pass

    def _persist_managed_state_locked(self) -> None:
        if os.name == "nt":
            return
        try:
            active = {
                name: {
                    "pgid": int(proc.pid),
                    "owner_pid": os.getpid(),
                    "log_path": str(self._log_paths.get(name, "")),
                }
                for name, proc in self._procs.items()
                if proc.poll() is None
            }
            if active:
                tmp = self._state_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(active, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(self._state_file)
            elif self._state_file.exists():
                self._state_file.unlink()
        except OSError:
            pass

    def _get_discovered(self) -> List[Dict[str, Any]]:
        now = time.monotonic()
        if not self._discovered_cache or (now - self._discovered_at) > 15.0:
            self._discovered_cache = discover_perception_workspaces(self.base_dir)
            self._discovered_at = now
        return self._discovered_cache

    def _resolve_workspace_path(self, raw_path: str) -> Path:
        p = Path(raw_path.strip()).expanduser()
        if not p.is_absolute():
            p = (self.base_dir / p).resolve()
        return p

    def _effective_workspace(self, override_ws: Optional[str] = None) -> Optional[Path]:
        if override_ws and override_ws.strip():
            p = self._resolve_workspace_path(override_ws)
            if (p / "install" / "setup.bash").is_file():
                return p
            raise ValueError(f"指定路径下未找到 install/setup.bash: {p}")

        if self.cfg.perception_workspace_dir:
            p = self._resolve_workspace_path(self.cfg.perception_workspace_dir)
            if (p / "install" / "setup.bash").is_file():
                return p

        discovered = self._get_discovered()
        if discovered:
            return Path(discovered[0]["path"])
        return None

    def _cleanup_dead_locked(self) -> None:
        dead = [name for name, proc in self._procs.items() if proc.poll() is not None]
        for name in dead:
            f = self._log_files.pop(name, None)
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass

    def start_drivers(self, workspace_dir: Optional[str] = None) -> Dict[str, Any]:
        if self.cfg.simulation_mode:
            return {"ok": False, "message": "当前处于仿真模式 (--sim)，无需启动实车 ROS2 感知驱动。"}
        if os.name == "nt":
            return {"ok": False, "message": "Windows 环境不支持启动 Linux ROS2 感知驱动。"}

        ws = self._effective_workspace(workspace_dir)
        if ws is None:
            bundled_src = self.base_dir / "driver_ws" / "src"
            hint = (
                "请先执行 bash deploy/build_drivers.sh 编译内置 driver_ws，或在输入框指定已有工作空间路径。"
                if bundled_src.is_dir()
                else "未自动探测到包含 install/setup.bash 的感知工作空间，请在输入框手动填写路径。"
            )
            return {"ok": False, "message": hint}

        need_ros_lidar = any(l.source == "ros2" for l in self.cfg.active_lidars())
        need_ros_cam = any(c.source == "ros2" for c in self.cfg.enabled_cameras())
        if not need_ros_lidar and not need_ros_cam:
            if self.cfg.alignment.record_mode == "vla_only":
                return {
                    "ok": True,
                    "started": [],
                    "skipped": [],
                    "message": "当前处于【仅采 VLA】模式且未启用 ROS2 相机，无需启动 ROS2 感知节点。",
                }
            return {
                "ok": False,
                "message": "当前配置中没有启用 source: 'ros2' 的相机或雷达，无需启动 ROS2 感知节点。",
            }

        install_dir = ws / "install"
        plan: List[Tuple[str, Union[str, Sequence[str]], str]] = []

        if need_ros_lidar:
            if (install_dir / "rslidar_sdk").is_dir():
                plan.append(("rslidar_sdk", "rslidar_sdk_node", "ros2 launch rslidar_sdk start.py"))
            elif (install_dir / "lslidar_ch_driver").is_dir():
                plan.append(
                    (
                        "lslidar_ch_driver",
                        "lslidar_ch_driver",
                        "ros2 launch lslidar_ch_driver lslidar_ch_launch.py",
                    )
                )
            if (install_dir / "livox_ros_driver2").is_dir():
                plan.append(
                    (
                        "livox_ros_driver2",
                        "livox_ros_driver2_node",
                        "ros2 launch livox_ros_driver2 two_mid_launch.py",
                    )
                )

        if need_ros_cam and (install_dir / "camera_dev").is_dir():
            plan.append(
                (
                    "camera_dev",
                    ("camera_dev_node", "camera_node"),
                    _select_camera_launch_cmd(self.cfg, install_dir, base_dir=self.base_dir),
                )
            )

        if not plan:
            return {
                "ok": False,
                "message": f"工作空间 {ws} 下未找到匹配的相机/雷达驱动包。",
            }

        started: List[str] = []
        skipped_running: List[str] = []

        with self._lock:
            self._cleanup_dead_locked()
            for name, proc_pattern, launch_cmd in plan:
                existing_proc = self._procs.get(name)
                if existing_proc is not None and existing_proc.poll() is None:
                    skipped_running.append(f"{name}(已托管)")
                    continue
                if _is_external_process_running(proc_pattern):
                    skipped_running.append(f"{name}(外部已运行)")
                    continue

                log_path = Path("/tmp") / f"agv_loop_perception_{name}.log"
                log_fp = open(log_path, "wb")

                rmw = self.cfg.ros2_rmw or "rmw_cyclonedds_cpp"
                extra_exports = f"export RMW_IMPLEMENTATION={rmw}; "
                dds_cfg = _find_dds_asset(install_dir.parent, "lidar_dds_config.xml", base_dir=self.base_dir)
                if rmw == "rmw_cyclonedds_cpp" and dds_cfg is not None:
                    extra_exports += f"export CYCLONEDDS_URI='{dds_cfg}'; "
                hook_so = _find_dds_asset(install_dir.parent, "socket_hook.so", base_dir=self.base_dir)
                if name == "rslidar_sdk" and hook_so is not None:
                    extra_exports += f"export LD_PRELOAD='{hook_so}'; "

                ros_distro_setup = (
                    "source /opt/ros/foxy/setup.bash >/dev/null 2>&1 || "
                    "source /opt/ros/humble/setup.bash >/dev/null 2>&1 || true"
                )
                full_bash = (
                    f"cd '{ws}' && {ros_distro_setup} && "
                    f"source '{ws}/install/setup.bash' && "
                    f"{extra_exports}exec {launch_cmd}"
                )

                proc = subprocess.Popen(
                    ["bash", "-c", full_bash],
                    stdin=subprocess.DEVNULL,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self._procs[name] = proc
                self._log_files[name] = log_fp
                self._log_paths[name] = log_path
                started.append(name)
            self._persist_managed_state_locked()

        parts = []
        if started:
            parts.append(f"已拉起: {', '.join(started)}")
        if skipped_running:
            parts.append(f"已在运行跳过: {', '.join(skipped_running)}")
        msg = f"[{ws.name}] " + ("；".join(parts) if parts else "无新增启动节点")
        self.last_message = msg
        return {
            "ok": True,
            "workspace": str(ws),
            "started": started,
            "skipped": skipped_running,
            "message": msg,
        }

    def stop_drivers(self) -> Dict[str, Any]:
        """Stop ONLY perception process groups launched by this PerceptionLauncher."""
        stopped: List[str] = []
        with self._lock:
            active_items = list(self._procs.items())
            for name, proc in active_items:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except Exception:
                        pass
                    stopped.append(name)

            deadline = time.monotonic() + 2.5
            for name, proc in active_items:
                rem = max(0.05, deadline - time.monotonic())
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=rem)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=1.0)
                        except Exception:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except Exception:
                                pass

            for f in self._log_files.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._procs.clear()
            self._log_files.clear()
            self._persist_managed_state_locked()

        msg = f"已停止托管感知节点: {', '.join(stopped)}" if stopped else "当前无托管中的感知节点"
        self.last_message = msg
        return {"ok": True, "stopped": stopped, "message": msg}

    def status(self) -> Dict[str, Any]:
        discovered = self._get_discovered()
        selected_ws = self.cfg.perception_workspace_dir or (
            discovered[0]["path"] if discovered else ""
        )

        managed: List[Dict[str, Any]] = []
        any_running = False
        with self._lock:
            self._cleanup_dead_locked()
            for name, proc in list(self._procs.items()):
                rc = proc.poll()
                running = rc is None
                if running:
                    any_running = True
                log_tail = (
                    _tail_file(self._log_paths[name], max_lines=5)
                    if not running and name in self._log_paths
                    else ""
                )
                managed.append(
                    {
                        "name": name,
                        "pid": proc.pid,
                        "running": running,
                        "exit_code": rc,
                        "log_tail": log_tail,
                    }
                )

        return {
            "supported": os.name != "nt" and not self.cfg.simulation_mode,
            "bundled_driver_src_present": (self.base_dir / "driver_ws" / "src").is_dir(),
            "bundled_driver_built": (self.base_dir / "driver_ws" / "install" / "setup.bash").is_file(),
            "selected_workspace": selected_ws,
            "discovered_workspaces": discovered,
            "any_managed_running": any_running,
            "managed_drivers": managed,
            "last_message": self.last_message,
        }
