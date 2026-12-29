"""Check the calibration workflow against a disposable workspace and synthetic pan."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent/"src")]

from uav_events.workspace import Workspace
from test_local_area import fixture


def main():
    with TemporaryDirectory() as folder:
        key = uuid4().hex
        fixture(Path(folder)/key)
        with Workspace(folder, 0) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/clips/{key}/"
                script = Path(__file__).with_name("browser_local.cjs")
                subprocess.run(["node",str(script),url,*sys.argv[1:]],check=True,timeout=80)
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
