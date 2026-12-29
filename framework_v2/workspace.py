"""Start the local flight library. Weights are supplied at launch, never by HTTP."""
import argparse
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / "src"))
from uav_events.workspace import DEFAULT_MODEL, VEHICLES, Workspace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HOME / ".work/my_flights")
    p.add_argument("--port", type=int, default=8791)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--classes", type=lambda s:tuple(map(int, s.split(","))))
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    if not 0 <= args.port < 65536 or args.threads < 1:
        p.error("Invalid port or CPU thread count")
    if args.model.resolve() == DEFAULT_MODEL and args.classes is None:
        args.classes = VEHICLES
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HOME / ".work/yolo"))
    with Workspace(args.root, args.port, model=args.model, device=args.device,
                   threads=args.threads if args.device=="cpu" else None, classes=args.classes) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            explorer = shutil.which("explorer.exe") if "WSL_DISTRO_NAME" in os.environ else None
            if explorer:
                subprocess.Popen([explorer, url])
            else:
                webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
