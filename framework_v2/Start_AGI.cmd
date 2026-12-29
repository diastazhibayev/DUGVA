@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
echo Opening the AGI-Coop experiment. Leave this window open.
echo Press Ctrl+C to stop Flight review.
"%PYTHON%" -X utf8 -B agi.py --port 8788 --open
if errorlevel 1 pause
endlocal
