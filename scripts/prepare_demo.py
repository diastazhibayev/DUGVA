"""Prepare a local workspace smoke test. No project recordings are required."""

import hashlib
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2


OUTPUT = Path(__file__).resolve().parents[1] / "framework_v2/.work/demo_inputs"
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
FRAMES = FPS = 10


def ensure_weights(path):
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Unexpected SHA-256 for {path}. Move it aside and retry.")
        return
    print(f"Downloading YOLO11n from {URL}", flush=True)
    with urlopen(URL, timeout=90) as response:
        data = response.read(8 * 1024**2)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("YOLO11n SHA-256 mismatch. Download discarded.")
    with path.open("xb") as stream:
        stream.write(data)


def video_bytes():
    photo = distribution("ultralytics").locate_file("ultralytics/assets/bus.jpg")
    image = cv2.imread(str(photo))
    if image is None:
        raise ValueError(f"Cannot read the Ultralytics example image at {photo}")
    frame = cv2.resize(image, (480, 640))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "bus.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (480, 640))
        if not writer.isOpened():
            raise ValueError("OpenCV needs an MP4V encoder to generate the demo.")
        try:
            for _ in range(FRAMES):
                writer.write(frame)
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(path))
        try:
            if not all(capture.read()[0] for _ in range(FRAMES)):
                raise ValueError("OpenCV could not decode all demo frames.")
        finally:
            capture.release()
        return path.read_bytes()


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    telemetry = "timestamp,latitude,longitude,altitude,roll,pitch,yaw\n" + "".join(
        f"{i / FPS},47,8,50,0,0,0\n" for i in range(FRAMES + 1)
    )
    files = {folder / "bus.mp4": video_bytes(), folder / "telemetry.csv": telemetry.encode()}
    for path, data in files.items():
        if path.exists() and (path.stat().st_size != len(data) or path.read_bytes() != data):
            raise ValueError(f"Existing file differs. Move {path} aside and retry.")
    ensure_weights(folder / "yolo11n.pt")
    for path, data in files.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    try:
        prepare(OUTPUT)
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(f"Demo preparation failed. {error}") from error
    print(f"Verified YOLO11n weights and demo inputs in {OUTPUT}")
    print("Use bus.mp4 and telemetry.csv with horizontal FOV 75° and vertical FOV 90°.")
    print("Repeated photo and synthetic poses. Use only for checking the workflow.")
