@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
echo Opening TU Berlin, Kim and POWDER. Leave this window open.
echo Press Ctrl+C to stop the local viewer.
"%PYTHON%" -X utf8 -B public.py --open
if errorlevel 1 pause
endlocal
