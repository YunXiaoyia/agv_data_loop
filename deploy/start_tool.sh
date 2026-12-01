#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AGV 独立数据闭环工作台启动脚本（完全自包含版）
# 用法:
#   bash start.sh                                       # 默认实车模式 (clamp_newcar)
#   bash start.sh --profile clamp_oldcar                # 旧车实车模式
#   bash start.sh --profile clamp_newcar --with-can     # 启动前按配置拉起 CAN 网卡
#   bash start.sh --with-can --with-drivers             # 同时拉起 CAN 与相机/雷达驱动
#   bash start.sh --sim                                 # 无硬件全链路仿真模式
#   bash start.sh --background                          # 后台守护模式启动
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DDS_DIR="${PROJECT_DIR}/configs/dds"

PROFILE="${AGV_PROFILE:-}"
if [ -z "${PROFILE}" ] && [ -f "${PROJECT_DIR}/configs/default_profile.txt" ]; then
    PROFILE="$(head -n1 "${PROJECT_DIR}/configs/default_profile.txt" | tr -d '[:space:]')"
fi
PROFILE="${PROFILE:-clamp_newcar}"
IS_BACKGROUND=0
IS_SIM=0
WITH_CAN=0
WITH_DRIVERS=0
DO_RESTART=0
DO_STOP=0
CHECK_PORT="8088"
CLI_ARGS=()

stop_existing_instance() {
    local _pids
    _pids="$(pgrep -f "agv_data_loop\.app\.cli" || true)"
    if [ -z "${_pids}" ]; then
        return 0
    fi
    echo "[agv_data_loop] 正在停止旧后台进程 (PID: $(echo "${_pids}" | tr '\n' ' '))..."
    kill ${_pids} 2>/dev/null || true
    for _w in $(seq 1 30); do
        if ! pgrep -f "agv_data_loop\.app\.cli" >/dev/null 2>&1; then
            break
        fi
        sleep 0.1
    done
    if pgrep -f "agv_data_loop\.app\.cli" >/dev/null 2>&1; then
        pkill -9 -f "agv_data_loop\.app\.cli" 2>/dev/null || true
        sleep 0.2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --background)
            IS_BACKGROUND=1
            shift
            ;;
        --restart)
            DO_RESTART=1
            shift
            ;;
        --stop)
            DO_STOP=1
            shift
            ;;
        --with-can)
            WITH_CAN=1
            shift
            ;;
        --with-drivers)
            WITH_DRIVERS=1
            shift
            ;;
        --sim)
            IS_SIM=1
            CLI_ARGS+=("$1")
            shift
            ;;
        --profile)
            PROFILE="${2:?缺少 profile 参数}"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#--profile=}"
            shift
            ;;
        --port)
            CHECK_PORT="${2:?缺少 port 参数}"
            CLI_ARGS+=("--port" "${CHECK_PORT}")
            shift 2
            ;;
        --port=*)
            CHECK_PORT="${1#--port=}"
            CLI_ARGS+=("$1")
            shift
            ;;
        *)
            CLI_ARGS+=("$1")
            shift
            ;;
    esac
done

if [ "${DO_STOP}" -eq 1 ]; then
    stop_existing_instance
    echo "[agv_data_loop] 已停止后台服务。"
    exit 0
fi

if [ "${DO_RESTART}" -eq 1 ]; then
    stop_existing_instance
fi

# 0. 可选：启动前按当前 profile 安全拉起所需 CAN 网卡
if [ "${IS_SIM}" -eq 0 ] && [ "${WITH_CAN}" -eq 1 ]; then
    bash "${SCRIPT_DIR}/can_up.sh" --profile "${PROFILE}"
fi

# 1. 自身防重检查：探测同端口是否已有 agv_data_loop 实例在线
if EXISTING_INFO="$(python3 - "${CHECK_PORT}" <<'PY' 2>/dev/null
import json, sys, urllib.request
port = sys.argv[1]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.8) as r:
    st = json.loads(r.read().decode("utf-8"))
if "profile_name" in st and "sensors" in st:
    print(f"配置={st.get('profile_name')}, 车辆={st.get('vehicle_id')}")
    raise SystemExit(0)
raise SystemExit(1)
PY
)"; then
    URL="http://127.0.0.1:${CHECK_PORT}"
    echo "===================================================================="
    echo "  AGV 数据闭环服务已在运行 (${EXISTING_INFO})"
    echo "  控制台地址: ${URL} (无需重复启动)"
    echo "===================================================================="
    if [ "${IS_SIM}" -eq 0 ] && [ "${WITH_DRIVERS}" -eq 1 ]; then
        bash "${SCRIPT_DIR}/start_drivers.sh" start --profile "${PROFILE}" --port "${CHECK_PORT}" || true
    fi
    if [ "${IS_BACKGROUND}" -eq 0 ] && { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; } && command -v xdg-open >/dev/null 2>&1; then
        xdg-open "${URL}" >/dev/null 2>&1 || true
    fi
    exit 0
fi

# 2. 如果存在系统级 ROS2 (Foxy / Humble)，仅加载系统标准消息库
if [ -f "/opt/ros/foxy/setup.bash" ]; then
    set +u
    source "/opt/ros/foxy/setup.bash"
    set -u
elif [ -f "/opt/ros/humble/setup.bash" ]; then
    set +u
    source "/opt/ros/humble/setup.bash"
    set -u
fi

# 3. 设置 DDS 中间件：优先使用本包自带 configs/dds/lidar_dds_config.xml
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
if [ "${RMW_IMPLEMENTATION}" = "rmw_cyclonedds_cpp" ] && [ -z "${CYCLONEDDS_URI:-}" ]; then
    for _dds_cfg in "${DDS_DIR}/lidar_dds_config.xml" "${HOME}/lidar_dds_config.xml" "/home/nvidia/lidar_dds_config.xml"; do
        if [ -f "${_dds_cfg}" ]; then
            export CYCLONEDDS_URI="${_dds_cfg}"
            break
        fi
    done
fi

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"
cd "${PROJECT_DIR}"

# 4. 可选：启动传感器 ROS2 驱动
if [ "${IS_SIM}" -eq 0 ] && [ "${WITH_DRIVERS}" -eq 1 ]; then
    bash "${SCRIPT_DIR}/start_drivers.sh" start --profile "${PROFILE}" --port "${CHECK_PORT}" || true
fi

# 5. 实车模式启动前只读体检提示（不阻塞服务启动）
if [ "${IS_SIM}" -eq 0 ]; then
    echo "---- [启动前传感器环境只读体检] ----"
    if command -v ip >/dev/null 2>&1; then
        UP_CANS=()
        for iface in can0 can1 can2; do
            if [ -f "/sys/class/net/${iface}/operstate" ]; then
                if ip -details link show "${iface}" 2>/dev/null | head -n1 | grep -q "<[^>]*UP[^>]*>"; then
                    UP_CANS+=("${iface}")
                fi
            fi
        done
        if [ "${#UP_CANS[@]}" -gt 0 ]; then
            echo "  [OK] 已就绪 CAN 网卡: ${UP_CANS[*]}"
        else
            echo "  [提示] 当前未检测到处于 UP 状态的 CAN 网卡；可执行 bash deploy/can_up.sh --profile ${PROFILE}"
        fi
    fi

    python3 - "${PROFILE}" <<'PY' || true
import os, sys
from agv_data_loop.config import load_config

try:
    cfg = load_config(sys.argv[1])
except Exception:
    raise SystemExit(0)

if cfg.simulation_mode:
    raise SystemExit(0)

ros_topics = [c.topic for c in cfg.enabled_cameras() if c.source == "ros2"] + [
    l.topic for l in cfg.enabled_lidars() if l.source == "ros2"
]
if not ros_topics:
    raise SystemExit(0)

try:
    import rclpy, time
    rclpy.init()
    node = rclpy.create_node("agv_loop_preflight_probe")
    time.sleep(0.6)
    live = dict(node.get_topic_names_and_types())
    missing = [t for t in ros_topics if t not in live]
    node.destroy_node()
    rclpy.shutdown()
    if missing:
        print(f"  [提示] 暂未检测到 ROS2 话题 ({', '.join(missing[:4])}{'...' if len(missing)>4 else ''})")
        print(f"         -> 可在 Web 控制台点击【启动本车感知】，或执行 bash deploy/start_drivers.sh start --profile {cfg.profile_name} (DDS: {os.environ.get('RMW_IMPLEMENTATION')})")
    else:
        print(f"  [OK] 已检测到全部 {len(ros_topics)} 路 ROS2 感知话题在线")
except Exception:
    pass
PY
    echo "------------------------------------"
fi

# 6. 降低数采进程 CPU / IO 优先级，礼让实车控制与感知进程
NICE_PREFIX=()
if command -v ionice >/dev/null 2>&1; then
    NICE_PREFIX+=(ionice -c 2 -n 7)
fi
if command -v nice >/dev/null 2>&1; then
    NICE_PREFIX+=(nice -n 10)
fi

if [ "${IS_BACKGROUND}" = "1" ]; then
    nohup "${NICE_PREFIX[@]}" python3 -m agv_data_loop.app.cli --profile "${PROFILE}" "${CLI_ARGS[@]}" > /tmp/agv_data_loop.log 2>&1 < /dev/null &
    _bg_pid=$!
    _ready=0
    for _i in $(seq 1 40); do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${CHECK_PORT}/api/status', timeout=1).read()" >/dev/null 2>&1; then
            _ready=1
            break
        fi
        if ! kill -0 "${_bg_pid}" 2>/dev/null; then
            break
        fi
        sleep 0.1
    done
    if [ "${_ready}" = "1" ]; then
        echo "[agv_data_loop] 后台启动成功 (PID=${_bg_pid}, profile=${PROFILE}), 访问 http://127.0.0.1:${CHECK_PORT}"
        exit 0
    fi
    echo "[agv_data_loop] 后台启动未就绪或异常退出 (PID=${_bg_pid})，最近日志：" >&2
    tail -n 30 /tmp/agv_data_loop.log >&2 || true
    exit 1
fi

exec "${NICE_PREFIX[@]}" python3 -m agv_data_loop.app.cli --profile "${PROFILE}" --open-browser "${CLI_ARGS[@]}"
