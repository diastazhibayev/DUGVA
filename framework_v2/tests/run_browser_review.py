"""Run the review UI on a tiny controlled fixture or real projected AGI clips."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from uav_events.review import DEFAULT_RUN, ReviewServer


def fixture(root, quality=False):
    # One crossing, one interrupted track, one interval after losing camera pose.
    for name in ("cam3_2", "cam4_2"):
        folder = root / "frames" / name
        folder.mkdir(parents=True)
        for size in (960, 1280):
            frames = []
            for i, x in enumerate((-4, 0, 1, 2, 3, 1, None, 1, None, 1)):
                Image.new("RGB", (320, 180), (55, 66, 55+i)).save(folder/f"{i}.jpg")
                point = dict(id=76 if size == 960 else 5, cls="van" if i in (2, 3) else "car",
                             confidence=.9, bbox=[900., 455., 1100., 535.],
                             x=x, y=0 if x is not None else None,
                             upper=[x-.3, .4] if x is not None else None)
                tracks = [] if i == 6 else [point]
                if quality and i == 2:
                    tracks.extend([dict(point, id=87, cls="car", confidence=.91),
                                   dict(point, id=89, confidence=.4, bbox=[40., 120., 100., 170.])])
                frames.append(dict(id=i, source_id=f"{32+i:06d}", tracks=tracks))
            target = root / f"projected_{size}" / (name+".json")
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps(dict(frames=frames)), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Use local AGI-Coop projections")
    parser.add_argument("--quality", action="store_true", help="Exercise offline map layers and review flags")
    parser.add_argument("--preview", type=Path, help="Optional path for a browser screenshot")
    opt = parser.parse_args()
    with TemporaryDirectory() as tmp:
        if not opt.real:
            fixture(Path(tmp), quality=opt.quality)
        with ReviewServer(root=DEFAULT_RUN if opt.real else Path(tmp), quality=opt.quality) as server:
            worker = Thread(target=server.serve_forever, args=(.1,))
            worker.start()
            try:
                test = "browser_quality.cjs" if opt.quality else "browser_review.cjs"
                cmd = ["node", str(Path(__file__).with_name(test)),
                       f"http://127.0.0.1:{server.server_port}/",
                       "real" if opt.real else "fixture"]
                if opt.preview:
                    cmd.append(str(opt.preview))
                if opt.quality:
                    # Give managed Chrome an explicit writable download folder.
                    # All exported test data disappear with this context.
                    with TemporaryDirectory(dir=HERE, prefix=".quality-test-") as downloads:
                        subprocess.run(cmd, timeout=180, check=True,
                                       env={**os.environ, "QUALITY_TEST_DOWNLOADS": downloads})
                else:
                    subprocess.run(cmd, timeout=180, check=True)
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
