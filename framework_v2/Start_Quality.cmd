@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
echo Opening offline position review with optional track flags.
echo Leave this window open. Press Ctrl+C to stop.
"%PYTHON%" -X utf8 -B review.py --quality --start hi_cam3_3 --open
if errorlevel 1 pause
