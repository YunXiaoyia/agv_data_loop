#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 域控 (Jetson / Ubuntu) 一键安装脚本：生成桌面单点应用 + CAN 免密拉起 + 可选开机自启
# 用法:
#   bash deploy/install_jetson.sh --profile clamp_newcar                  # 新车域控安装
#   bash deploy/install_jetson.sh --profile clamp_oldcar                  # 旧车域控安装
#   bash deploy/install_jetson.sh --profile clamp_newcar --enable-service # 同时开启开机后台自启
#   bash deploy/install_jetson.sh --profile clamp_newcar --build-drivers  # 同时编译内置相机/雷达驱动
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="clamp_newcar"
ENABLE_SERVICE=0
BUILD_DRIVERS=0
SETUP_SUDOERS=1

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
        --enable-service)
            ENABLE_SERVICE=1
            shift
            ;;
        --build-drivers)
            BUILD_DRIVERS=1
            shift
            ;;
        --no-sudoers)
            SETUP_SUDOERS=0
            shift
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

echo "[1/6] 检查 Python3 基础依赖并保存本车默认配置 (${PROFILE})..."
python3 - <<'PY'
import importlib
for pkg in ("numpy", "yaml", "sqlite3"):
    importlib.import_module(pkg)
print("  [OK] Python 基础依赖检查通过。")
PY

printf '%s\n' "${PROFILE}" > "${PROJECT_DIR}/configs/default_profile.txt"
chmod +x "${PROJECT_DIR}/start.sh" "${SCRIPT_DIR}"/*.sh

echo "[2/6] 编译 UDP 16MB 缓冲 Hook 动态库..."
bash "${SCRIPT_DIR}/setup_dds_and_hooks.sh"

if [ "${BUILD_DRIVERS}" -eq 1 ]; then
    echo "[3/6] 编译内置相机/激光雷达 ROS2 驱动 (driver_ws)..."
    bash "${SCRIPT_DIR}/build_drivers.sh"
else
    echo "[3/6] 跳过编译 driver_ws (如需编译内置驱动可加 --build-drivers)"
fi

echo "[4/6] 配置采集师傅免输密码自动拉起 CAN 网卡权限..."
TARGET_USER="${SUDO_USER:-$(id -un)}"
if [ "${SETUP_SUDOERS}" -eq 1 ] && command -v sudo >/dev/null 2>&1; then
    IP_BIN="$(command -v ip || echo /sbin/ip)"
    MODPROBE_BIN="$(command -v modprobe || echo /sbin/modprobe)"
    TMP_SUDOERS="$(mktemp)"
    cat > "${TMP_SUDOERS}" <<EOF
# Allow agv_data_loop to bring up SocketCAN interfaces without prompting the operator for a password
${TARGET_USER} ALL=(root) NOPASSWD: ${IP_BIN}, /sbin/ip, /usr/sbin/ip, ${MODPROBE_BIN}, /sbin/modprobe, /usr/sbin/modprobe, ${SCRIPT_DIR}/can_up.sh
EOF
    if sudo visudo -cf "${TMP_SUDOERS}" >/dev/null 2>&1; then
        sudo install -m 0440 "${TMP_SUDOERS}" /etc/sudoers.d/agv-data-loop-can
        echo "  [OK] 已配置 ${TARGET_USER} 免密拉起 CAN (/etc/sudoers.d/agv-data-loop-can)"
    else
        echo "  [警告] sudoers 语法校验未通过，跳过免密配置"
    fi
    rm -f "${TMP_SUDOERS}"
fi

echo "[5/6] 生成桌面单点应用图标【夹抱车数据采集】..."
RENDERED_DESKTOP="/tmp/agv-data-loop.desktop"
sed "s|/opt/agv_data_loop|${PROJECT_DIR}|g" "${SCRIPT_DIR}/agv-data-loop.desktop" > "${RENDERED_DESKTOP}"

APP_DIR="${HOME}/.local/share/applications"
mkdir -p "${APP_DIR}"
cp -f "${RENDERED_DESKTOP}" "${APP_DIR}/agv-data-loop.desktop"
chmod +x "${APP_DIR}/agv-data-loop.desktop"

for DESK in "${HOME}/Desktop" "${HOME}/桌面"; do
    if [ -d "${DESK}" ]; then
        DESK_FILE="${DESK}/夹抱车数据采集.desktop"
        cp -f "${RENDERED_DESKTOP}" "${DESK_FILE}"
        chmod +x "${DESK_FILE}"
        # 标记 Ubuntu GNOME 桌面图标为受信任，双击直接进入应用，不弹“未受信任启动器”拦截框
        if command -v gio >/dev/null 2>&1; then
            gio set "${DESK_FILE}" metadata::trusted true 2>/dev/null || true
        fi
        echo "  [OK] 已在桌面生成一键应用: ${DESK_FILE}"
    fi
done

echo "[6/6] 生成 systemd 服务文件..."
RENDERED_SERVICE="/tmp/agv-data-loop.service"
sed -e "s|/opt/agv_data_loop|${PROJECT_DIR}|g" \
    -e "s|Environment=AGV_PROFILE=.*|Environment=AGV_PROFILE=${PROFILE}|g" \
    "${SCRIPT_DIR}/agv-data-loop.service" > "${RENDERED_SERVICE}"

if [ "${ENABLE_SERVICE}" -eq 1 ] && command -v systemctl >/dev/null 2>&1; then
    sudo cp "${RENDERED_SERVICE}" /etc/systemd/system/agv-data-loop.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now agv-data-loop
    sudo systemctl restart agv-data-loop
    echo "  [OK] 已开启并重启开机后台自启服务 (agv-data-loop.service)"
elif command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet agv-data-loop 2>/dev/null; then
    sudo cp "${RENDERED_SERVICE}" /etc/systemd/system/agv-data-loop.service
    sudo systemctl daemon-reload
    sudo systemctl restart agv-data-loop
    echo "  [OK] 已更新并自动重启后台服务 (agv-data-loop.service)"
elif pgrep -f "agv_data_loop\.app\.cli" >/dev/null 2>&1; then
    echo "  [热更新] 检测到正在运行的旧版后台服务，正在重启以加载最新代码与配置 (${PROFILE})..."
    bash "${SCRIPT_DIR}/start_tool.sh" --profile "${PROFILE}" --auto-bringup --background --restart
else
    echo "  [提示] 如需随域控开机自动后台运行，可执行:"
    echo "         sudo cp ${RENDERED_SERVICE} /etc/systemd/system/agv-data-loop.service && sudo systemctl daemon-reload && sudo systemctl enable --now agv-data-loop"
fi

echo "===================================================================="
echo "  部署完成！采集师傅直接双击桌面【夹抱车数据采集】图标即可进入极简采集界面。"
echo "===================================================================="
