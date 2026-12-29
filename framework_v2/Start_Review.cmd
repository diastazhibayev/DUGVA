@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
echo Opening Flight review without reference annotations.
echo Leave this window open. Press Ctrl+C to stop.
"%PYTHON%" -X utf8 -B review.py --open
if errorlevel 1 pause
endlocal
