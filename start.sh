#!/usr/bin/env bash
set -euo pipefail

# 顶层统一启动入口：转发全部参数至 deploy/start_tool.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/deploy/start_tool.sh" "$@"
