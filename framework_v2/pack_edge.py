"""Create a small source distribution for local inference. Never export sessions or model weights."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ("__init__", "edge", "live_preview", "adapters", "vision", "sessions", "store", "engine",
          "server", "workspace", "local_area")
CORE = ("__init__", "vision", "telemetry", "synchronization", "config", "trajectory",
        "uncertainty", "geolocation", "models")


def files():
    yield from ("framework_v2/edge.py", "framework_v2/audit_stream.py", "framework_v2/EDGE_RU.md",
                "framework_v2/edge_requirements.txt", "framework_v2/results/edge_707.json",
                "src/uav_monitoring/configs/botsort_motion.yaml")
    for name in CORE:
        yield f"src/uav_monitoring/{name}.py"
    for name in EVENTS:
        yield f"framework_v2/uav_events/{name}.py"
    for ext in ("html", "js", "css"):
        yield f"framework_v2/uav_events/static/live.{ext}"


def build(path):
    hashes = []
    with ZipFile(path, "x", ZIP_DEFLATED) as z:
        for name in files():
            source = ROOT/name
            if source.resolve() != source:
                raise ValueError(f"Symlink not allowed in distribution: {name}")
            content = source.read_bytes()
            hashes.append(hashlib.sha256(content).hexdigest()+"  "+name)
            z.writestr(name, content)
        z.writestr("SHA256SUMS", "\n".join(hashes)+"\n")
    with ZipFile(path) as z:
        if z.testzip() or set(z.namelist()) != set(files()) | {"SHA256SUMS"}:
            raise ValueError("Invalid archive contents")
    print(path, len(hashes), "files plus checksum list")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
