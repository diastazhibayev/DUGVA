"""Build unannotated JPEG previews. From the project root run

    python framework_v2/prepare_public_frames.py

Use --dataset berlin, kim or powder to prepare just one source.
Names always use zero-based frame indices in the original recordings.
"""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets" / "public_geolocation"
CACHE = HERE / ".work" / "public_frames"


def save(frame, folder, index, source_width):
    if frame is None or frame.shape != (2160, source_width, 3):
        raise ValueError(f"{folder.name}/{index}: unexpected source dimensions or decode failure")
    size = (1536, 2160 * 1536 // source_width)
    preview = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError(f"Failed to encode {folder.name}/{index}")
    # Do not expose partially written frames to a running viewer.
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        file.write(jpeg.tobytes())
    Path(file.name).replace(folder / f"{index}.jpg")


def video(path, folder, *, length, fps, width, stride=1, first=0):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 1e-5:
            raise ValueError(f"Cannot open {path} at the expected frame rate")
        for i in range(length):
            if not cap.grab():
                raise RuntimeError(f"{path} ended at {i}, expected {length} frames")
            if i % stride:
                continue
            ok, image = cap.retrieve()
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)
            if i == 0:
                start = pts
            if not ok or abs(pts - start - 1000 * i / fps) > 1:
                raise ValueError(f"Failed decode or unexpected video time at {path} frame {i}")
            save(image, folder, first + i, width)
        if cap.grab():
            raise ValueError(f"{path} has more than {length} frames")
    finally:
        cap.release()


def prepare(name):
    folder = CACHE / name
    folder.mkdir(exist_ok=True, parents=True)
    print(f"Preparing {name} in {folder}", flush=True)
    if name == "berlin":
        source = DATA / "tu_berlin" / "marker_localization_3D" / "pose_evaluation.mp4"
        video(source, folder, length=8235, fps=60000 / 1001, width=4096, stride=100)
    elif name == "kim":
        source = DATA / "kim_23249633" / "frame_000000.png"
        save(cv2.imread(str(source)), folder, 0, 3840)
    elif name == "powder":
        sample = DATA / "powder_23717707" / "sample_600_839"
        with (sample / "camera_poses.csv").open(encoding="utf-8-sig", newline="") as stream:
            pairs = [(int(r["clip_frame"]), int(r["k"])) for r in csv.DictReader(stream)]
        if pairs != list(enumerate(range(600, 840))):
            raise ValueError("Unexpected mapping between clip and original POWDER frames")
        source = sample / "DJI_0831_frames_600-839.mp4"
        video(source, folder, length=240, fps=30000 / 1001, width=3840, first=600)
    print(f"Finished {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = ("berlin", "kim", "powder")
    parser.add_argument("--dataset", choices=("all", *datasets), default="all")
    selected = parser.parse_args().dataset
    for dataset in (datasets if selected == "all" else [selected]):
        prepare(dataset)
