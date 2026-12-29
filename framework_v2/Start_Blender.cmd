@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
echo Opening the Blender flight collection. Select a recording above the video.
echo Keep this window open while using the viewer. Press Ctrl+C to stop.
"%PYTHON%" -X utf8 -B blender.py --port 0 --open
if errorlevel 1 pause
endlocal
