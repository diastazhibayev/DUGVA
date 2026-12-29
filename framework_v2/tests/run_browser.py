"""Run the Playwright checks on a throwaway, loopback-only copy of Flight 707."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

from uav_events.server import LocalServer
from uav_events.sessions import DB, INPUTS


def copy_session(source: Path, target: Path) -> None:
    # SQLite backup also captures transactions in an active server's WAL.
    uri = (source / DB).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(target / DB)) as dst:
        src.backup(dst)
    for name in (*INPUTS.values(), "evaluation.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    shutil.copytree(source / "frames", target / "frames")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=ROOT / ".work" / "flight_707")
    parser.add_argument("--preview", type=Path, help="Save a full-page PNG before user interactions")
    args = parser.parse_args()
    if not (args.session / "evaluation.json").is_file():
        parser.error(f"Generate the evaluated Flight 707 recording first: {args.session}")
    node = shutil.which("node")
    if not node:
        parser.error("Install Node.js, Playwright and Chromium for this test.")
    work = ROOT / ".work"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="browser-", dir=work) as tmp:
        copy_session(args.session, Path(tmp))
        with LocalServer(tmp, 0) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                cmd = [node, str(Path(__file__).with_name("browser_smoke.cjs")),
                       f"http://127.0.0.1:{server.server_port}/"]
                if args.preview:
                    cmd.append(str(args.preview))
                return subprocess.run(cmd, timeout=150).returncode
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
