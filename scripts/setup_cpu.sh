#!/usr/bin/env bash
# Install the local flight workspace and its public checks on Linux or WSL.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
env_dir=.venv-dugva
if [[ ! -f "$env_dir/pyvenv.cfg" ]]; then
    if [[ -e "$env_dir" ]]; then
        echo "$env_dir exists but is not a virtual environment. Move it aside first." >&2
        exit 1
    fi
    python3 -m venv "$env_dir"
fi
py="$env_dir/bin/python"
"$py" -c 'import sys
if sys.prefix == sys.base_prefix or sys.version_info < (3, 11):
    sys.exit("Use a Python 3.11+ virtual environment")'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.5' torchvision
"$py" -m pip install -e ".[dev]" -r framework_v2/edge_requirements.txt
"$py" -m pip check
"$py" -c 'import sys, torch, torchvision
if torch.version.cuda is not None:
    sys.exit("Found CUDA packages in .venv-dugva. Use a fresh CPU environment.")
print("CPU installation:", torch.__version__, torchvision.__version__)'
"$py" scripts/prepare_demo.py
echo "Start the workspace with bash scripts/start_cpu.sh"
