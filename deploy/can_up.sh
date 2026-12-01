#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 独立 SocketCAN 网卡检查与拉起脚本
# 用法:
#   bash deploy/can_up.sh                           # 按默认 clamp_newcar 配置拉起所需 CAN
#   bash deploy/can_up.sh --profile clamp_oldcar    # 按旧车配置拉起 (can0@500k, can1@250k)
#   bash deploy/can_up.sh --all                     # 拉起全部常用通道 (can0/can1@500k, can2~can4@250k)
#   bash deploy/can_up.sh --status                  # 仅查看当前 CAN 网卡状态（只读，无需 sudo）
#   bash deploy/can_up.sh --force-reset             # 强制先 down 再按配置波特率重新 up
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="${AGV_PROFILE:-clamp_newcar}"
MODE="profile"
FORCE_RESET=0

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
        --all)
            MODE="all"
            shift
            ;;
        --status)
            MODE="status"
            shift
            ;;
        --force-reset)
            FORCE_RESET=1
            shift
            ;;
        -h|--help)
            sed -n '4,11p' "$0"
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 1
            ;;
    esac
done

export PYTHONPATH="${PROJECT_DIR}/src:${PYTHONPATH:-}"

if [ "${MODE}" = "status" ]; then
    python3 - "${PROFILE}" <<'PY'
import json, sys
from agv_data_loop.config import load_config
from agv_data_loop.collectors.can_manager import inspect_can_status

cfg = load_config(sys.argv[1])
st = inspect_can_status(cfg)
print(f"Profile: {cfg.profile_name} (vehicle_id={cfg.vehicle_id})")
for iface in st["interfaces"]:
    state_str = "UP" if iface["up"] else ("DOWN" if iface["exists"] else "MISSING")
    rate_str = f"{iface['bitrate']} bps" if iface["bitrate"] else f"target {iface['target_bitrate']} bps"
    roles = ",".join(iface["roles"])
    print(f"  - {iface['channel']} [{roles}]: {state_str} ({rate_str})")
PY
    exit 0
fi

SUDO=()
if [ "$(id -u)" -ne 0 ]; then
    SUDO=(sudo)
fi

is_iface_up() {
    local ch="$1"
    if [ ! -e "/sys/class/net/${ch}" ]; then
        return 1
    fi
    ip -details link show "${ch}" 2>/dev/null | head -n1 | grep -q "<[^>]*UP[^>]*>"
}

bring_up_one() {
    local ch="$1"
    local rate="$2"
    if [ ! -e "/sys/class/net/${ch}" ]; then
        echo "  [跳过] 未发现物理网卡 ${ch}"
        return 0
    fi
    if [ "${FORCE_RESET}" -eq 0 ] && is_iface_up "${ch}"; then
        echo "  [已就绪] ${ch} 已处于 UP 状态，保持不重置"
        return 0
    fi
    if [ "${FORCE_RESET}" -eq 1 ]; then
        "${SUDO[@]}" ip link set "${ch}" down 2>/dev/null || true
    fi
    "${SUDO[@]}" ip link set "${ch}" up type can bitrate "${rate}"
    echo "  [OK] 已拉起 ${ch} @ ${rate} bps"
}

echo "[CAN] 加载内核模块 (can, can_raw, mttcan)..."
for mod in can can_raw mttcan; do
    "${SUDO[@]}" modprobe "${mod}" 2>/dev/null || true
done

if [ "${MODE}" = "all" ]; then
    echo "[CAN] 按全量实车通道拉起 (can0/can1@500k, can2~can4@250k)..."
    bring_up_one can0 500000
    bring_up_one can1 500000
    bring_up_one can2 250000
    bring_up_one can3 250000
    bring_up_one can4 250000
else
    echo "[CAN] 按配置 (${PROFILE}) 拉起所需通道..."
    mapfile -t REQS < <(python3 - "${PROFILE}" <<'PY'
import sys
from agv_data_loop.config import load_config
from agv_data_loop.collectors.can_manager import required_can_channels

cfg = load_config(sys.argv[1])
for item in required_can_channels(cfg):
    print(f"{item['channel']} {item['bitrate']} {','.join(item['roles'])}")
PY
)
    if [ "${#REQS[@]}" -eq 0 ]; then
        echo "  [提示] 当前配置未启用任何 CAN 通道。"
        exit 0
    fi
    for line in "${REQS[@]}"; do
        read -r ch rate roles <<< "${line}"
        echo "  -> 配置通道 ${ch} (${roles}) 目标波特率 ${rate}"
        bring_up_one "${ch}" "${rate}"
    done
fi
