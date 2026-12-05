@echo off
setlocal
cd /d "%~dp0"
set "HF_HOME=%CD%\data\cache\huggingface"
set "HF_HUB_DISABLE_TELEMETRY=1"
if not exist ".venv_5060ti\Scripts\python.exe" (
    echo [MBPP80] Missing .venv_5060ti. Run setup_windows_5060ti.cmd first.
    exit /b 1
)
".venv_5060ti\Scripts\python.exe" -u "code\scripts\run_windows_5060ti_mbpp80.py" %*
exit /b %errorlevel%
