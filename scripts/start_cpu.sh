#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME
py=.venv-dugva/bin/python
if [[ ! -x "$py" ]]; then
    echo "Run bash scripts/setup_cpu.sh first." >&2
    exit 1
fi
"$py" scripts/prepare_demo.py
exec "$py" framework_v2/workspace.py --open --model framework_v2/.work/demo_inputs/yolo11n.pt --classes 2,3,5,7 "$@"
