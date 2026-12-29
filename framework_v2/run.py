"""Run from the repository root or directly from framework_v2 with Python >= 3.11."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uav_events.cli import main

if __name__ == "__main__":
    main()
