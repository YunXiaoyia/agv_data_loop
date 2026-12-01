#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 域控桌面图标一键启动器 (无终端黑框 · 自动拉起后台与传感器 · 独立应用窗口)
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PORT="${AGV_PORT:-8088}"
URL="http://127.0.0.1:${PORT}"

PROFILE="${AGV_PROFILE:-}"
if [ -z "${PROFILE}" ] && [ -f "${PROJECT_DIR}/configs/default_profile.txt" ]; then
    PROFILE="$(head -n1 "${PROJECT_DIR}/configs/default_profile.txt" | tr -d '[:space:]')"
fi
PROFILE="${PROFILE:-clamp_newcar}"

# 1. 检查本地后台服务是否已启动且配置/版本一致；未启动或配置变更则自动(重)拉起
SERVER_STATE="$(python3 - "${PORT}" "${PROFILE}" <<'PY' 2>/dev/null || echo "down"
import json, sys, urllib.request
port, expected_profile = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=0.8) as r:
    st = json.loads(r.read().decode("utf-8"))
if "profile_name" not in st or "lidar_dtype" not in st:
    print("stale")
elif st.get("profile_name") != expected_profile:
    print("profile_mismatch")
else:
    print("ok")
PY
)"

if [ "${SERVER_STATE}" != "ok" ]; then
    bash "${SCRIPT_DIR}/start_tool.sh" --profile "${PROFILE}" --port "${PORT}" --auto-bringup --background --restart >/tmp/agv_app_launcher.log 2>&1 || true
else
    # 服务已在线时，异步触发一次传感器巡检自愈（若某传感器未启动则自动补拉）
    python3 - "${PORT}" <<'PY' >/dev/null 2>&1 &
import urllib.request, sys
port = sys.argv[1]
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/api/system/ensure_ready",
    data=b"{}",
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    urllib.request.urlopen(req, timeout=8.0).read()
except Exception:
    pass
PY
fi

# 2. 以无地址栏/无标签页的原生桌面应用模式 (App Mode) 打开界面
for browser in chromium-browser chromium google-chrome google-chrome-stable microsoft-edge; do
    if command -v "${browser}" >/dev/null 2>&1; then
        exec "${browser}" --app="${URL}" --start-maximized >/dev/null 2>&1
    fi
done

if command -v firefox >/dev/null 2>&1; then
    exec firefox --new-window "${URL}" >/dev/null 2>&1
fi

if command -v xdg-open >/dev/null 2>&1; then
    exec xdg-open "${URL}" >/dev/null 2>&1
fi
