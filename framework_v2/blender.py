"""Local viewer for the Blender street recordings."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_events.blender import DEFAULT, prepare
from uav_events.server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--only", nargs="+", help="Select clips, e.g. new_1080 sunset_1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--no-serve", action="store_true")
    args = parser.parse_args()
    sessions = prepare(args.out, args.only)
    if not args.no_serve:
        serve(args.out, args.port, open_browser=args.open, clips={k: v["title"] for k, v in sessions.items()})


if __name__ == "__main__":
    main()
