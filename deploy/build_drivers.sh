#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 一键编译内置独立 ROS2 传感器驱动工作空间 (driver_ws)
# 包含: rslidar_msg, rslidar_sdk, livox_ros_driver2, vision_opencv-foxy, camera_dev
# 注意: agv_data_loop 本体零编译可直接运行；仅当本机无现成驱动且需通过 ROS2 采相机/雷达时执行本脚本。
# 用法:
#   bash deploy/build_drivers.sh
#   bash deploy/build_drivers.sh --packages-select rslidar_msg rslidar_sdk
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVER_WS="${PROJECT_DIR}/driver_ws"

ROS_DISTRO_DETECTED=""
if [ -f "/opt/ros/foxy/setup.bash" ]; then
    ROS_DISTRO_DETECTED="foxy"
elif [ -f "/opt/ros/humble/setup.bash" ]; then
    ROS_DISTRO_DETECTED="humble"
else
    echo "[错误] 未找到 /opt/ros/foxy 或 /opt/ros/humble，请先安装 ROS2 环境。" >&2
    exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO_DETECTED}/setup.bash"
set -u

bash "${SCRIPT_DIR}/setup_dds_and_hooks.sh"

# 同步 livox_ros_driver2 的 ROS2 package.xml 与 launch 目录
LIVOX_DIR="${DRIVER_WS}/src/livox_ros_driver2"
if [ -d "${LIVOX_DIR}" ]; then
    cp -f "${LIVOX_DIR}/package_ROS2.xml" "${LIVOX_DIR}/package.xml"
    rm -rf "${LIVOX_DIR}/launch"
    cp -rf "${LIVOX_DIR}/launch_ROS2" "${LIVOX_DIR}/launch"
fi

HUMBLE_FLAG=""
if [ "${ROS_DISTRO_DETECTED}" = "humble" ]; then
    HUMBLE_FLAG="humble"
fi

echo "[driver_ws] 开始在 ROS2 (${ROS_DISTRO_DETECTED}) 下编译传感器驱动..."
cd "${DRIVER_WS}"
colcon build "$@" \
    --cmake-args \
    -DCMAKE_BUILD_TYPE=Release \
    -DROS_EDITION=ROS2 \
    -DHUMBLE_ROS="${HUMBLE_FLAG}"

echo "[driver_ws] 编译完成: ${DRIVER_WS}/install/setup.bash"
