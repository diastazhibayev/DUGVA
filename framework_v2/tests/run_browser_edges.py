"""Exercise the review app with tiny, isolated fixtures. Requires Pillow, Node and Playwright."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "src")]

from test_store import packet, target
from uav_events.server import LocalServer
from uav_events.sessions import DB, png
from uav_events.store import Store


def fixture(folder: Path, case: str):
    (folder / "frames").mkdir(parents=True)
    meta = dict(run_id=case, source_id="fixture", width=640, height=360, fps=10,
                inputs={}, parameters={}, mode="geographic" if case == "map" else "video")
    with Store.create(folder / DB, meta) as db:
        for fid in range(3):
            stream = BytesIO()
            Image.new("RGB", (640, 360), (35, 55, 75 + fid)).save(stream, format="PNG")
            image = stream.getvalue()
            if case == "map":
                row = packet(fid, target(1, xy=(5, 10)), target(2, xy=(10, 20)))
            else:
                observation = target(None, xy=(None, None), lonlat=(None, None))
                observation.update(east_m=None, north_m=None, geolocation_error="No telemetry")
                row = packet(fid, observation)
                row.update(uav={}, synchronization={"status": "no_telemetry"})
            db.append(dict(row, image_sha256=sha256(image).hexdigest()))
            if case == "missing" and fid == 0:
                continue
            if case == "map" and fid == 1:
                image = png(folder, 0).read_bytes()  # A valid PNG belonging to a different frame.
            png(folder, fid).write_bytes(image)
        db.finish("finished")
        if case == "map":
            db.add_marker(dict(frame_id=2, kind="point", u=99, v=95,
                               map_east_m=25, map_north_m=45, note="manual"))


@contextmanager
def serve(folder):
    fixture(folder, folder.name)
    with LocalServer(folder, 0) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            worker.join()


def main():
    scratch = ROOT / ".work"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp, ExitStack() as stack:
        urls = [stack.enter_context(serve(Path(tmp) / case)) for case in ("missing", "map", "video")]
        subprocess.run(["node", HERE / "browser_edges.cjs", *urls], check=True, timeout=90)


if __name__ == "__main__":
    main()
