"""Inspect a saved AGI-Coop experiment using Flight review."""
import argparse
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_events.agi import AGIServer, DEFAULT, existing_viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="0 selects an available port")
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--open", action="store_true", help="Open the system browser")
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"Run the AGI-Coop experiment first. Missing {args.manifest}")
    if not 0 <= args.port <= 65535:
        parser.error("Expected a port between 0 and 65535.")
    if args.port and args.open:
        url = existing_viewer(args.port, args.manifest)
        if url:
            print(url, flush=True)
            webbrowser.open(url)
            return
    try:
        server = AGIServer(args.port, manifest=args.manifest)
    except OSError as exc:
        parser.error(f"{exc}. Check the experiment files and port. Use --port 0 to select a free port.")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/clips/{server.default}/"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
