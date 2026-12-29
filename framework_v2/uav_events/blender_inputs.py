"""Read-only descriptions of the Blender street recordings and the matching PX4 data."""
from dataclasses import dataclass
import json
from pathlib import Path

from .demo import ARCHIVE, PROFILE, ROOT, read
from .sessions import digest

HOME = ROOT / "framework_v2"
STREET = ROOT / "runs/blender_v2"
SWEEP = ROOT / "runs/blender_sweep"
MODEL = ROOT / "runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt"
VARIANTS = ("new_1080", "new_360")
LABELS = {
    "base": "Daylight · 25°", "cloud": "Overcast", "sunset": "Low sun",
    "car3": "Cars · 3 m/s", "car6": "Cars · 6 m/s",
    "tilt10": "Tilt · 10°", "tilt35": "Tilt · 35°",
    "height35": "Altitude · 35 m", "height65": "Altitude · 65 m",
    "uav1": "UAV · 1 m/s", "uav2": "UAV · 2 m/s",
}
CLASS_IDS = {"car": 3, "van": 4, "truck": 5, "bus": 8}


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed study input: {path}")


def lines(path):
    with path.open(encoding="utf8") as fh:
        for line in fh:
            yield json.loads(line)


@dataclass(frozen=True)
class Clip:
    key: str
    title: str
    source: Path
    metrics: Path
    telemetry: Path
    first: int
    count: int
    report_hash: str

    def report(self):
        path = self.metrics / "report.json"
        require_hash(path, self.report_hash)
        data = read(path)
        if data.get("variant", data.get("condition", {}).get("id")) != self.key:
            raise ValueError(f"Wrong recording in {path}")
        require_hash(self.metrics / "targets.jsonl", data["predictions_sha256"])
        require_hash(self.telemetry, data.get("telemetry_sha256") or data["profile"]["telemetry_sha256"])
        return data


def catalog():
    main = read(ROOT / "docs/results/blender_v2.json")
    sweep = read(ROOT / "docs/results/blender_sweep.json")
    clips = {}
    for key in VARIANTS:
        item = main["variants"][key]
        title = f"Blender · 707 · {item['camera']['height']}p"
        clips[key] = Clip(key, title, STREET / key, STREET / "metrics" / key,
                          ARCHIVE / "prepared/telemetry.csv", 0, main["frames"], item["report_sha256"])
    plan = sweep["plan"]
    for name, label in LABELS.items():
        for repetition in (1, 2):
            key = f"{name}_{repetition}"
            item = sweep["runs"][key]
            title = f"{label} · {item['condition']['seed']}"
            folder = SWEEP / key
            clips[key] = Clip(key, title, folder, folder, folder / "telemetry.csv",
                              plan["first_frame"], plan["frames"], item["report_sha256"])
    if set(sweep["runs"]) != set(clips) - set(VARIANTS):
        raise ValueError("Unexpected set of Blender recordings")
    return clips
