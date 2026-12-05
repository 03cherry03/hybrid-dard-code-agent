@echo off
setlocal
cd /d "%~dp0"
set "HF_HOME=%CD%\data\cache\huggingface"
set "HF_HUB_DISABLE_TELEMETRY=1"
if not exist ".venv_5060ti\Scripts\python.exe" (
    echo Missing .venv_5060ti. Run setup_windows_5060ti.cmd first.
    exit /b 1
)
".venv_5060ti\Scripts\python.exe" -u "code\scripts\run_windows_5060ti_12x5.py" %*
exit /b %errorlevel%
