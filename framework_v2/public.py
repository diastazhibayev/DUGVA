"""Open the three recorded geolocation studies on the local machine."""
import argparse
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_events import public_data
from uav_events.server import StudyServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="0 chooses an available port")
    parser.add_argument("--open", action="store_true", help="Open the system browser")
    args = parser.parse_args()
    if not public_data.available():
        parser.error("The optional studies require the complete docs/results/public_geolocation "
                     "archive. To process your own video, run framework_v2/workspace.py "
                     "with local weights as described in README.md.")
    with StudyServer(args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/public/#berlin"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
