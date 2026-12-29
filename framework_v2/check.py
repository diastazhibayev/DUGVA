"""Run v2 checks from any working directory without installing legacy code."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
TESTS = HERE / "tests"
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Require the public study archive and local YOLO replay of flight 707")
    parser.add_argument("--browser", action="store_true", help="Use headless Playwright on isolated sessions")
    args = parser.parse_args()
    if args.full:
        os.environ["UAV_EVENTS_TEST_707"] = "1"
        os.environ["DUGVA_REQUIRE_ARCHIVES"] = "1"
    suite = unittest.defaultTestLoader.discover(str(TESTS))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or args.full and result.skipped:
        raise SystemExit(1)
    if args.browser:
        session = HERE / ".work/flight_707"
        if not session.exists():
            from uav_events.demo import demo
            demo(session)
        for check in ("run_browser.py", "run_browser_edges.py"):
            subprocess.run([sys.executable, "-B", str(TESTS / check)], check=True)


if __name__ == "__main__":
    main()
