@echo off
setlocal
cd /d "%~dp0.."
echo Opening My flights. Keep this window open and press Ctrl+C to stop.
if exist ".venv-wsl\bin\python" goto wsl
if exist ".venv-wsl\pyvenv.cfg" goto wsl
python -B framework_v2\workspace.py --port 0 --open
if errorlevel 1 pause
exit /b
:wsl
wsl -d Ubuntu-24.04 -- .venv-wsl/bin/python -B framework_v2/workspace.py --port 0 --open
if errorlevel 1 pause
