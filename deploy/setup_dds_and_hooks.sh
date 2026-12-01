#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 编译内置 16MB UDP socket_hook 并检查/应用 CycloneDDS 与内核网络缓冲配置
# 用法:
#   bash deploy/setup_dds_and_hooks.sh                 # 编译 socket_hook.so 并检查 DDS 环境
#   bash deploy/setup_dds_and_hooks.sh --apply-sysctl  # 同时应用 sysctl 16MB UDP 内核缓冲参数
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DDS_DIR="${PROJECT_DIR}/configs/dds"

APPLY_SYSCTL=0
for arg in "$@"; do
    case "${arg}" in
        --apply-sysctl)
            APPLY_SYSCTL=1
            ;;
        -h|--help)
            sed -n '4,8p' "$0"
            exit 0
            ;;
    esac
done

echo "[1/3] 检查 CycloneDDS 配置文件..."
if [ -f "${DDS_DIR}/lidar_dds_config.xml" ]; then
    echo "  [OK] ${DDS_DIR}/lidar_dds_config.xml"
else
    echo "  [错误] 缺失 ${DDS_DIR}/lidar_dds_config.xml" >&2
    exit 1
fi

echo "[2/3] 编译 UDP 缓冲区 LD_PRELOAD Hook 动态库..."
if command -v gcc >/dev/null 2>&1; then
    gcc -O2 -shared -fPIC -o "${DDS_DIR}/socket_hook.so" "${DDS_DIR}/socket_hook.c" -ldl
    gcc -O2 -shared -fPIC -o "${DDS_DIR}/socket_hook_rtk.so" "${DDS_DIR}/socket_hook_rtk.c" -ldl
    echo "  [OK] 已生成 ${DDS_DIR}/socket_hook.so 与 socket_hook_rtk.so"
else
    echo "  [警告] 未检测到 gcc，跳过编译 socket_hook.so (可通过 sudo apt-get install -y build-essential 安装)"
fi

echo "[3/3] 检查系统内核 UDP 缓冲与 RMW 库..."
for distro in foxy humble; do
    if [ -f "/opt/ros/${distro}/lib/librmw_cyclonedds_cpp.so" ]; then
        echo "  [OK] 已检测到 ros-${distro}-rmw-cyclonedds-cpp"
    fi
done

if [ -f "/proc/sys/net/core/rmem_max" ]; then
    RMAX="$(cat /proc/sys/net/core/rmem_max)"
    RDEF="$(cat /proc/sys/net/core/rmem_default)"
    echo "  当前内核缓冲: rmem_default=${RDEF}, rmem_max=${RMAX}"
    if [ "${APPLY_SYSCTL}" -eq 1 ]; then
        SUDO=()
        [ "$(id -u)" -ne 0 ] && SUDO=(sudo)
        "${SUDO[@]}" sysctl -p "${DDS_DIR}/sysctl_udp_16mb.conf"
        echo "  [OK] 已应用 16MB UDP 缓冲参数 (${DDS_DIR}/sysctl_udp_16mb.conf)"
    elif [ "${RMAX}" -lt 33554432 ]; then
        echo "  [提示] 如点云高负载丢包，可执行: bash deploy/setup_dds_and_hooks.sh --apply-sysctl"
    fi
fi
