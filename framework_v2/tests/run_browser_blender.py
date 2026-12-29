"""Read-only browser check of prepared Blender sessions. No notes are changed."""
import argparse
from pathlib import Path
import subprocess
import sys
from threading import Thread

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from uav_events.blender import DEFAULT, prepare
from uav_events.server import LocalServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    results = prepare(args.root)
    with LocalServer(args.root, 0, clips={k: v["title"] for k, v in results.items()}) as server:
        worker = Thread(target=server.serve_forever, args=(.1,))
        worker.start()
        try:
            cmd = ["node", str(Path(__file__).with_name("browser_blender.cjs")),
                   f"http://127.0.0.1:{server.server_port}/"]
            if args.preview:
                cmd.append(str(args.preview))
            subprocess.run(cmd, timeout=180, check=True)
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
