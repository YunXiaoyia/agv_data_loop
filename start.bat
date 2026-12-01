@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"

if "%~1"=="" (
    python -m agv_data_loop.app.cli --profile demo_sim --sim --open-app
) else (
    python -m agv_data_loop.app.cli %*
)
