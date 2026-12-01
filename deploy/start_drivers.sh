#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 独立相机与激光雷达 ROS2 驱动启停工具
# 优先通过正在运行的 agv_data_loop 服务托管启停；若服务未运行则直接后台拉起并记录 PID。
# 用法:
#   bash deploy/start_drivers.sh start [--profile clamp_newcar] [--workspace ./driver_ws]
#   bash deploy/start_drivers.sh stop
#   bash deploy/start_drivers.sh status
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ACTION="${1:-start}"
if [ $# -gt 0 ]; then
    shift
fi

PROFILE="${AGV_PROFILE:-clamp_newcar}"
WORKSPACE_OVERRIDE=""
PORT="8088"

while [ $# -gt 0 ]; do
    case "$1" in
        --profile)
            PROFILE="${2:?缺少 profile 参数}"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#--profile=}"
            shift
            ;;
        --workspace)
            WORKSPACE_OVERRIDE="${2:?缺少 workspace 参数}"
            shift 2
            ;;
        --workspace=*)
            WORKSPACE_OVERRIDE="${1#--workspace=}"
            shift
            ;;
        --port)
            PORT="${2:?缺少 port 参数}"
            shift 2
            ;;
        -h|--help)
            sed -n '4,10p' "$0"
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 1
            ;;
    esac
done

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
PID_DIR="/tmp/agv_loop_standalone_drivers"
mkdir -p "${PID_DIR}"

# 若本地 agv_data_loop Web 服务在线，直接委托其统一托管进程表
if API_OUT="$(python3 - "${ACTION}" "${PORT}" "${WORKSPACE_OVERRIDE}" <<'PY' 2>/dev/null
import json, sys, urllib.request

action, port, ws = sys.argv[1], sys.argv[2], sys.argv[3]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.8) as r:
    st = json.loads(r.read().decode("utf-8"))
if "perception" not in st:
    raise SystemExit(1)

if action == "status":
    p = st["perception"]
    print(f"[Web托管在线] 工作空间: {p.get('selected_workspace') or '(未探测到)'}")
    for d in p.get("managed_drivers", []):
        print(f"  - {d['name']}: {'RUNNING' if d['running'] else 'EXITED'} (pid={d['pid']})")
    raise SystemExit(0)
elif action == "start":
    body = json.dumps({"workspace_dir": ws}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/perception/start",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as r2:
        res = json.loads(r2.read().decode("utf-8"))
    print(res.get("message") or res)
    raise SystemExit(0 if res.get("ok") else 2)
elif action == "stop":
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/perception/stop",
        data=b"{}",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as r2:
        res = json.loads(r2.read().decode("utf-8"))
    print(res.get("message") or res)
    raise SystemExit(0)
raise SystemExit(1)
PY
)"; then
    echo "${API_OUT}"
    exit 0
fi

# Web 服务未启动时，独立在后台管理驱动进程组
case "${ACTION}" in
    status)
        echo "[独立驱动模式状态]"
        found=0
        for pf in "${PID_DIR}"/*.pid; do
            [ -f "${pf}" ] || continue
            found=1
            name="$(basename "${pf}" .pid)"
            pgid="$(cat "${pf}")"
            if kill -0 "-${pgid}" 2>/dev/null || kill -0 "${pgid}" 2>/dev/null; then
                echo "  - ${name}: RUNNING (pgid=${pgid}, log=/tmp/agv_loop_perception_${name}.log)"
            else
                echo "  - ${name}: STOPPED"
                rm -f "${pf}"
            fi
        done
        [ "${found}" -eq 0 ] && echo "  当前无独立托管中的驱动进程"
        ;;
    stop)
        for pf in "${PID_DIR}"/*.pid; do
            [ -f "${pf}" ] || continue
            name="$(basename "${pf}" .pid)"
            pgid="$(cat "${pf}")"
            kill -INT "-${pgid}" 2>/dev/null || kill -TERM "${pgid}" 2>/dev/null || true
            rm -f "${pf}"
            echo "  已停止: ${name} (pgid=${pgid})"
        done
        ;;
    start)
        python3 - "${PROJECT_DIR}" "${PROFILE}" "${WORKSPACE_OVERRIDE}" "${PID_DIR}" <<'PY'
import os, subprocess, sys
from pathlib import Path
from agv_data_loop.config import load_config
from agv_data_loop.collectors.perception_launcher import (
    PerceptionLauncher,
    _find_dds_asset,
    _is_external_process_running,
    _select_camera_launch_cmd,
)

base_dir = Path(sys.argv[1]).resolve()
profile = sys.argv[2]
ws_override = sys.argv[3]
pid_dir = Path(sys.argv[4])

cfg = load_config(profile)
launcher = PerceptionLauncher(cfg, base_dir=base_dir)
ws = launcher._effective_workspace(ws_override or None)
if ws is None:
    print("错误: 未找到已编译的传感器驱动工作空间。请先运行 bash deploy/build_drivers.sh 或通过 --workspace 指定路径。", file=sys.stderr)
    raise SystemExit(1)

install_dir = ws / "install"
plan = []
if any(l.source == "ros2" for l in cfg.enabled_lidars()):
    if (install_dir / "rslidar_sdk").is_dir():
        plan.append(("rslidar_sdk", "rslidar_sdk_node", "ros2 launch rslidar_sdk start.py"))
    if (install_dir / "livox_ros_driver2").is_dir():
        plan.append(("livox_ros_driver2", "livox_ros_driver2_node", "ros2 launch livox_ros_driver2 two_mid_launch.py"))
if any(c.source == "ros2" for c in cfg.enabled_cameras()) and (install_dir / "camera_dev").is_dir():
    plan.append(("camera_dev", ("camera_dev_node", "camera_node"), _select_camera_launch_cmd(cfg, install_dir)))

if not plan:
    print(f"错误: {ws} 下未找到所需相机/雷达驱动安装产物。", file=sys.stderr)
    raise SystemExit(1)

rmw = cfg.ros2_rmw or "rmw_cyclonedds_cpp"
dds_cfg = _find_dds_asset(ws, "lidar_dds_config.xml", base_dir=base_dir)
hook_so = _find_dds_asset(ws, "socket_hook.so", base_dir=base_dir)

for name, pattern, cmd in plan:
    if _is_external_process_running(pattern):
        print(f"  [跳过] {name} 已在运行")
        continue
    extra = f"export RMW_IMPLEMENTATION={rmw}; "
    if rmw == "rmw_cyclonedds_cpp" and dds_cfg is not None:
        extra += f"export CYCLONEDDS_URI='{dds_cfg}'; "
    if name == "rslidar_sdk" and hook_so is not None:
        extra += f"export LD_PRELOAD='{hook_so}'; "
    ros_setup = "source /opt/ros/foxy/setup.bash >/dev/null 2>&1 || source /opt/ros/humble/setup.bash >/dev/null 2>&1 || true"
    full_cmd = f"cd '{ws}' && {ros_setup} && source '{ws}/install/setup.bash' && {extra}exec {cmd}"
    log_path = Path("/tmp") / f"agv_loop_perception_{name}.log"
    log_fp = open(log_path, "wb")
    proc = subprocess.Popen(
        ["bash", "-c", full_cmd],
        stdin=subprocess.DEVNULL,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (pid_dir / f"{name}.pid").write_text(str(proc.pid), encoding="utf-8")
    print(f"  [OK] 已启动 {name} (pgid={proc.pid}, log={log_path})")
PY
        ;;
    *)
        echo "未知动作: ${ACTION} (可选: start | stop | status)" >&2
        exit 1
        ;;
esac
