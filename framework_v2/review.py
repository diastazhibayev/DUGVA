"""Review AGI-Coop predictions without matching them to annotations."""
import argparse
import json
from pathlib import Path
import sys
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_events.review import DEFAULT_RUN, ReviewServer
from uav_events.review_replay import DEFAULT_CAMERAS, replay_clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_RUN,
                        help="Folder with projected_960 and/or projected_1280 plus frames")
    parser.add_argument("--port", type=int, default=0, help="0 selects a free local port")
    parser.add_argument("--open", action="store_true", help="Open the browser")
    parser.add_argument("--start", metavar="CLIP", help="Initial recording, e.g. hi_cam3_3 for 1280")
    parser.add_argument("--quality", action="store_true",
                        help="Add offline refined positions and reversible track flags")
    parser.add_argument("--sqlite", action="store_true",
                        help="Use the original temporary SQLite store for --reproject or --check")
    parser.add_argument("--cameras", type=Path, default=DEFAULT_CAMERAS,
                        help="Camera JSON directory for projection replay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reproject", action="store_true",
                      help="Compute projections via Engine from vision_* and camera poses")
    mode.add_argument("--check", action="store_true",
                      help="Compare both replayed planes to projected_* and exit")
    args = parser.parse_args()
    if args.sqlite and not (args.check or args.reproject):
        parser.error("--sqlite needs --check or --reproject")
    if args.quality and args.check:
        parser.error("--check verifies raw projections only. Use --quality with --reproject for review.")
    storage = "sqlite" if args.sqlite else "memory"
    if not 0 <= args.port <= 65535:
        parser.error("Expected a port between 0 and 65535")
    try:
        if args.check:
            report = {}
            for _ in replay_clips(args.root, args.cameras, verification=report, storage=storage):
                pass
            print(json.dumps(report, indent=2))
            return
        clips = replay_clips(args.root, args.cameras, storage=storage) if args.reproject else None
        server = ReviewServer(args.port, root=args.root, clips=clips, quality=args.quality)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    with server:
        if args.start and args.start not in server.clips:
            parser.error("Choose a recording from " + ", ".join(server.clips))
        url = f"http://127.0.0.1:{server.server_port}/clips/{args.start or server.default}/"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
